"""Refiner v2: `LoopRefiner` (cli/submission/refiner.py) plus architecture options for the v2 ablation screen.

Every option defaults to v1 behaviour: `V2Refiner(c)` has the same state-dict keys, shapes, outputs and (for
the same seed) the same initial weights as `LoopRefiner(c)`. Options (`V2Options`):

- state: "carry" (v1) | "none" (step ignores the incoming state's content; x = context + answer tokens,
  plus the learned global tokens as in `initialize`).
- gate: z' = z + sigmoid(Linear(c)) * (c - z), bias init -2; the readout uses the core output c.
- smooth: delta += Conv3x3(delta) after the PixelShuffle, zero-init.
- readout: "linear" (v1) | "icnr" (all 256 rows equal at init) | "convex" (RAFT-style learned 3x3
  upsampling of a per-token coarse value) |
  "twostage" (Linear -> PixelShuffle(4) -> 2 convs -> PixelShuffle(4)).
- ffn: "mlp" (v1) | "mixffn" (depthwise 3x3 on grid tokens between the two Linears).
- local: "none" | "dw7" | "strip": pre-attention depthwise mixing of grid tokens, zero-init output.
- axial: one block (`axial_block`) uses row then column attention over full grid lines instead of windows.
- cap: y <- y + cap * tanh(delta / cap).
- placebo_param: one unused zero parameter; draws one random number first, so the init stream shifts.

The staff contract holds: every per-step layer used inside the loop that is not a readout or gate lives in
`self.core`, which is called exactly once per step; no step index, no K, no randomness. The new layers live
outside cli/submission/, so the staff source hash does not cover them.
"""
from dataclasses import dataclass, fields

import torch
from submission.refiner import Block, Core, LoopRefiner, _attend
from torch import nn
from torch.nn import functional as F

_CHOICES = {"state": ("carry", "none"), "readout": ("linear", "icnr", "convex", "twostage"),
            "ffn": ("mlp", "mixffn"), "local": ("none", "dw7", "strip")}
_BOOLS = ("gate", "smooth", "axial", "placebo_param")


@dataclass(frozen=True)
class V2Options:
    state: str = "carry"
    gate: bool = False
    smooth: bool = False
    readout: str = "linear"
    ffn: str = "mlp"
    local: str = "none"
    axial: bool = False
    cap: float = 4.0
    placebo_param: bool = False

    def __post_init__(self):
        for k, allowed in _CHOICES.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"V2Options.{k}={getattr(self, k)!r}; expected one of {allowed}")
        for k in _BOOLS:
            if not isinstance(getattr(self, k), bool):
                raise ValueError(f"V2Options.{k} must be a bool, got {getattr(self, k)!r}")
        if isinstance(self.cap, bool) or not isinstance(self.cap, (int, float)) or not self.cap > 0:
            raise ValueError(f"V2Options.cap must be a positive number, got {self.cap!r}")
        object.__setattr__(self, "cap", float(self.cap))

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown V2 option(s): {sorted(unknown)}")
        return cls(**d)

    @property
    def block_default(self):
        return self.ffn == "mlp" and self.local == "none" and not self.axial


def _grid(a, n, hw):
    """Grid tokens [B,N,C] -> [B,C,h,w]."""
    return a[:, :n].transpose(1, 2).reshape(a.shape[0], -1, *hw)


def _tokens(a):
    return a.flatten(2).transpose(1, 2)


class _MixFFN(nn.Module):
    """Linear(d,4d) -> depthwise 3x3 on grid tokens (global tokens pass through) -> GELU -> Linear(4d,d)."""

    def __init__(self, d):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.dw = nn.Conv2d(4 * d, 4 * d, 3, padding=1, groups=4 * d)
        self.act = nn.GELU()
        self.grid = None  # (n, (h, w)); set by the owning block before every call (Block calls mlp(x))

    def forward(self, x):
        n, hw = self.grid
        x = self.fc1(x)
        x = torch.cat([_tokens(self.dw(_grid(x, n, hw))), x[:, n:]], 1)
        return self.fc2(self.act(x))


class _LocalMix(nn.Module):
    """t <- t + Linear(DW(LayerNorm(t))) on grid tokens; DW = depthwise 7x7, or 1x15 + 15x1.

    The output Linear is zero-init, so the block starts as the identity."""

    def __init__(self, d, kind):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        if kind == "dw7":
            convs = [nn.Conv2d(d, d, 7, padding=3, groups=d)]
        else:
            convs = [nn.Conv2d(d, d, (1, 15), padding=(0, 7), groups=d),
                     nn.Conv2d(d, d, (15, 1), padding=(7, 0), groups=d)]
        self.dw = nn.ModuleList(convs)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, t, hw):
        a = _grid(self.norm(t), t.shape[1], hw)
        a = sum(conv(a) for conv in self.dw)
        return t + self.out(_tokens(a))


class V2Block(Block):
    """`Block` plus the per-block options. With ffn="mlp", local="none", axial=False it is `Block`."""

    def __init__(self, d, heads, ws, shift, ffn="mlp", local="none", axial=False):
        super().__init__(d, heads, ws, shift)
        self.axial = axial
        self.local = _LocalMix(d, local) if local != "none" else None
        if ffn == "mixffn":
            self.mlp = _MixFFN(d)
        if axial:  # no windows: drop the window bias, add the column-attention sublayer
            del self.bias, self.rel
            self.n1c, self.qkvc, self.projc = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, t, g, hw):
        n = t.shape[1]
        if self.local is not None:
            t = self.local(t, hw)
        if isinstance(self.mlp, _MixFFN):
            self.mlp.grid = (n, hw)
        if not self.axial:
            return super().forward(t, g, hw)
        t, g = self._line_attention(t, g, hw, self.n1, self.qkv, self.proj, rows=True)
        t, g = self._line_attention(t, g, hw, self.n1c, self.qkvc, self.projc, rows=False)
        x = torch.cat([t, g], 1)
        x = x + self.mlp(self.n2(x))
        return x[:, :n], x[:, n:]

    def _line_attention(self, t, g, hw, norm, qkv, proj, rows):
        """Grid tokens attend to their full row (or column) + the global tokens; globals attend to all."""
        b, n, d = t.shape
        h, w = hw
        ng, hd = g.shape[1], d // self.h
        x = torch.cat([t, g], 1)
        q, k, v = qkv(norm(x)).view(b, n + ng, 3, self.h, hd).permute(2, 0, 3, 1, 4)  # [B,H,N,hd]
        all_keys = torch.ones(1, 1, 1, n + ng, dtype=torch.bool, device=t.device)
        g_out = _attend(q[:, :, n:], k, v, None, all_keys)

        def lines(a):  # [B,H,N,hd] -> [B,H,lines,line_len,hd]
            a = a[:, :, :n].reshape(b, self.h, h, w, hd)
            return a if rows else a.transpose(2, 3)
        ql = lines(q)
        gk = k[:, :, n:][:, :, None].expand(-1, -1, ql.shape[2], -1, -1)
        gv = v[:, :, n:][:, :, None].expand(-1, -1, ql.shape[2], -1, -1)
        kk, vv = torch.cat([lines(k), gk], 3), torch.cat([lines(v), gv], 3)
        keep = torch.ones(1, 1, 1, 1, kk.shape[3], dtype=torch.bool, device=t.device)
        o = _attend(ql, kk, vv, None, keep)
        if not rows:
            o = o.transpose(2, 3)
        t_out = o.reshape(b, self.h, n, hd).permute(0, 2, 1, 3).reshape(b, n, d)
        g_out = g_out.permute(0, 2, 1, 3).reshape(b, ng, d)
        x = x + proj(torch.cat([t_out, g_out], 1))
        return x[:, :n], x[:, n:]


class V2Core(Core):
    """`Core` built from `V2Block`s; `Core.forward` is reused unchanged."""

    def __init__(self, d, depth, heads, ws, ffn, local, axial_block):
        nn.Module.__init__(self)
        self.blocks = nn.ModuleList(V2Block(d, heads, ws, (ws // 2) * (i % 2), ffn, local, i == axial_block)
                                    for i in range(depth))
        self.norm = nn.LayerNorm(d)


class _ConvexReadout(nn.Module):
    """RAFT convex upsampling: delta at sub-pixel p of token i = sum_j softmax_j(mask_i)[j, p] * coarse[j],
    j over the 3x3 token neighbourhood of i (zero padding at the border)."""

    def __init__(self, d, stride):
        super().__init__()
        self.s2 = stride * stride
        self.coarse, self.mask = nn.Linear(d, 1), nn.Linear(d, 9 * self.s2)
        nn.init.normal_(self.coarse.weight, std=1e-4)
        nn.init.zeros_(self.coarse.bias)
        self.shuffle = nn.PixelShuffle(stride)

    def forward(self, c, h, w):
        b = c.shape[0]
        coarse = _grid(self.coarse(c), c.shape[1], (h, w))  # [B,1,h,w]
        nb = F.unfold(coarse, 3, padding=1).view(b, 9, 1, h, w)
        mask = _grid(self.mask(c), c.shape[1], (h, w)).view(b, 9, self.s2, h, w).softmax(1)
        return self.shuffle((mask * nb).sum(1))


class _TwoStageReadout(nn.Module):
    """Linear(d,256) -> PixelShuffle(4) -> Conv3x3(16,16), GELU, Conv3x3(16,16) -> PixelShuffle(4)."""

    def __init__(self, d, stride):
        super().__init__()
        if stride != 16:
            raise ValueError("readout='twostage' is defined for stride 16 only")
        self.lin = nn.Linear(d, 256)
        self.ps1, self.ps2 = nn.PixelShuffle(4), nn.PixelShuffle(4)
        self.conv = nn.Sequential(nn.Conv2d(16, 16, 3, padding=1), nn.GELU(), nn.Conv2d(16, 16, 3, padding=1))
        nn.init.normal_(self.conv[2].weight, std=1e-4)
        nn.init.zeros_(self.conv[2].bias)

    def forward(self, c, h, w):
        return self.ps2(self.conv(self.ps1(_grid(self.lin(c), c.shape[1], (h, w)))))


class V2Refiner(LoopRefiner):
    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16,
                 opts=V2Options()):  # noqa: B008  (frozen dataclass: immutable default)
        if opts.placebo_param:
            torch.randn(1)  # the placebo's only effect: every later init draw shifts
        super().__init__(feature_channels, d, depth, heads, window, n_global, stride)
        self.opts = opts
        self.axial_block = (1 if depth >= 3 else 0) if opts.axial else None
        if opts.placebo_param:
            self.placebo = nn.Parameter(torch.zeros(1))  # unused
        if not opts.block_default:
            self.core = V2Core(d, depth, heads, window, opts.ffn, opts.local, self.axial_block)
        if opts.readout == "icnr":
            with torch.no_grad():
                self.readout.weight.copy_((torch.randn(1, d) * 1e-4).expand(stride * stride, d))
        elif opts.readout == "convex":
            self.readout = _ConvexReadout(d, stride)
        elif opts.readout == "twostage":
            self.readout = _TwoStageReadout(d, stride)
        self.gate = None
        if opts.gate:
            self.gate = nn.Linear(d, d)
            nn.init.constant_(self.gate.bias, -2.0)
        self.smooth = None
        if opts.smooth:
            self.smooth = nn.Conv2d(1, 1, 3, padding=1)
            nn.init.zeros_(self.smooth.weight)
            nn.init.zeros_(self.smooth.bias)

    def _decode(self, c, h, w):
        if isinstance(self.readout, nn.Linear):
            return self.shuffle(self.readout(c).transpose(1, 2).reshape(c.shape[0], -1, h, w))
        return self.readout(c, h, w)

    def step(self, features, state, previous_logits):
        self._check(features, previous_logits)
        h, w = features.shape[-2:]
        n, ng = h * w, self.global_tokens.shape[0]
        if state.shape[1] != n + ng:
            raise ValueError("State does not match the feature grid")
        yt = self.ytok(self.unshuffle(torch.tanh(previous_logits / 4)).flatten(2).transpose(1, 2))
        tokens = self._context(features) + yt
        if self.opts.state == "none":
            x = torch.cat([tokens, self.global_tokens[None].expand(tokens.shape[0], -1, -1)], 1)
        else:
            x = state + F.pad(tokens, (0, 0, 0, ng))
        c = self.core(x, n, (h, w))
        z = c if self.gate is None else state + torch.sigmoid(self.gate(c)) * (c - state)
        delta = self._decode(c[:, :n], h, w)
        if self.smooth is not None:
            delta = delta + self.smooth(delta)
        cap = self.opts.cap
        y = previous_logits + cap * torch.tanh(delta / cap)
        return z, y


def build_v2(feature_channels, model: dict, opts: dict) -> V2Refiner:
    """`model`: V2Refiner keyword arguments (d, depth, heads, window, n_global, stride); `opts`: V2Options."""
    return V2Refiner(feature_channels, **model, opts=V2Options.from_dict(opts))
