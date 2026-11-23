"""Refiner v2: `LoopRefiner` (cli/submission/refiner.py) plus architecture options for the v2 ablation screen.

Every option defaults to v1 behaviour: `V2Refiner(c)` has the same state-dict keys, shapes, outputs and (for
the same seed) the same initial weights as `LoopRefiner(c)`. Options (`V2Options`):

- state: "carry" (v1) | "none" (step ignores the incoming state's content; x = context + answer tokens,
  plus the learned global tokens as in `initialize`).
- gate: z' = z + sigmoid(Linear(c)) * (c - z), bias init -2; the readout uses the core output c.
- smooth: delta += Conv3x3(delta) after the PixelShuffle, zero-init.
- smooth_k: 3 (v1 smoother) | 5; kernel size of that smoother (only with smooth=True).
- ytok: "plain" (v1) | "skel" (the answer tokeniser also sees a soft skeleton of sigmoid(previous
  logits), computed on the 2x avg-pooled map and upsampled x2 nearest; Linear(2*stride^2 -> d), adds
  stride^2*d parameters).
- readout: "linear" (v1) | "icnr" (all 256 rows equal at init) | "convex" (RAFT-style learned 3x3
  upsampling of a per-token coarse value) |
  "twostage" (Linear -> PixelShuffle(4) -> 2 convs -> PixelShuffle(4)).
- ffn: "mlp" (v1) | "mixffn" (depthwise 3x3 on grid tokens between the two Linears).
- local: "none" | "dw7" | "strip": pre-attention depthwise mixing of grid tokens, zero-init output.
- axial: one block (`axial_block`) uses row then column attention over full grid lines instead of windows.
- cap: y <- y + cap * tanh(delta / cap).
- damp: gamma in (0, 1], default 1.0 = off. y <- y + gamma^t * cap * tanh(delta / cap), t = steps taken (the
  step counter of `LoopState`; a non-default damp makes z a LoopState, like step_count, and needs no
  step_count embedding). Steps t >= T together move a logit by at most cap * gamma^T / (1 - gamma), so
  extra steps (K > 4) stop adding pinhole lattice; the same factor shrinks the late correcting power.
  gamma^t multiplies the whole bounded update (outside the tanh), not delta inside it.
- placebo_param: one unused zero parameter; draws one random number first, so the init stream shifts.
- rgb_readout: the full-res RGB guides the logit update (`RGBGuide`, cli/submission/v2.py); features must be
  `with_rgb(f, rgb)` (encoder C + 3 stride^2 channels) and z becomes a `LoopState` (tokens, guide, t).
- rgb_detail: None | {"width", "res", "dilations"}: needs rgb_readout and replaces its guide with the
  wider-field, state-conditioned `RGBDetail` (cli/submission/v2.py; validated by its `detail_spec`).
- step_count: z carries t (steps taken) and the global tokens get a learned, zero-init embedding of min(t, 8)
  before the core (`LoopExtras`, cli/submission/v2.py).
- delta_gate: a per-pixel sigmoid(Linear(c)) gate multiplies the bounded logit update itself (not the
  state): delta <- sigmoid(Linear(c)) * delta, applied after smooth/rgb_update, before cap/tanh. Bias +5 at
  init (sigmoid(5) ~ 0.993), so an untrained model starts equal to the ungated update (already near-identity
  via the readout's own near-zero init) rather than confounding a weak initial update with a suppressed one.

The staff contract holds: every per-step layer used inside the loop that is not a readout or gate lives in
`self.core`, which is called exactly once per step; no K, no randomness, a step index only with step_count.
The submission's layers (`LocalMix`, `MixFFN`, the ffn/local block, the smoother, the grid/token reshapes) are
imported from cli/submission/v2.py, where the final submission (recipe k_final) uses them; every other new
layer (axial attention, gate, readouts, skeleton tokeniser, placebo) lives here, outside the staff source
hash.
"""
from dataclasses import dataclass, fields

import torch
from submission.refiner import Core, LoopRefiner, _attend
from submission.v2 import LoopExtras, MixFFN, detail_spec, zero_conv
from submission.v2 import V2Block as _SubmissionBlock
from submission.v2 import grid as _grid
from torch import nn
from torch.nn import functional as F

from roadseg.losses import _soft_skel

_CHOICES = {"state": ("carry", "none"), "readout": ("linear", "icnr", "convex", "twostage"),
            "ffn": ("mlp", "mixffn"), "local": ("none", "dw7", "strip"), "ytok": ("plain", "skel"),
            "smooth_k": (3, 5)}
_SKEL_ITERS = 3  # pooled pixels: skeletonises strokes up to ~7 pooled (14 full-res) px wide
_BOOLS = ("gate", "smooth", "axial", "placebo_param", "rgb_readout", "step_count", "delta_gate")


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
    smooth_k: int = 3
    ytok: str = "plain"
    rgb_readout: bool = False
    step_count: bool = False
    delta_gate: bool = False
    rgb_detail: dict | None = None
    damp: float = 1.0

    def __post_init__(self):
        for k, allowed in _CHOICES.items():
            if getattr(self, k) not in allowed:
                raise ValueError(f"V2Options.{k}={getattr(self, k)!r}; expected one of {allowed}")
        if isinstance(self.smooth_k, bool):  # True == 1 would otherwise reach the membership test as a bool
            raise ValueError(f"V2Options.smooth_k must be 3 or 5, got {self.smooth_k!r}")
        for k in _BOOLS:
            if not isinstance(getattr(self, k), bool):
                raise ValueError(f"V2Options.{k} must be a bool, got {getattr(self, k)!r}")
        if self.smooth_k != 3 and not self.smooth:
            raise ValueError(f"V2Options.smooth_k={self.smooth_k} has no effect unless smooth=True")
        if isinstance(self.cap, bool) or not isinstance(self.cap, (int, float)) or not self.cap > 0:
            raise ValueError(f"V2Options.cap must be a positive number, got {self.cap!r}")
        object.__setattr__(self, "cap", float(self.cap))
        if (isinstance(self.damp, bool) or not isinstance(self.damp, (int, float))
                or not 0 < self.damp <= 1):
            raise ValueError(f"V2Options.damp (step-size ratio gamma per step) must be a number in (0, 1], "
                             f"got {self.damp!r}")
        object.__setattr__(self, "damp", float(self.damp))
        if self.rgb_detail is not None:
            detail_spec(self.rgb_detail)
            if not self.rgb_readout:
                raise ValueError("V2Options.rgb_detail replaces the rgb_readout guide and reads its RGB "
                                 "input: it needs rgb_readout=True")

    @classmethod
    def from_dict(cls, d):
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown V2 option(s): {sorted(unknown)}")
        return cls(**d)

    @property
    def block_default(self):
        return self.ffn == "mlp" and self.local == "none" and not self.axial


def bounded_update(previous_logits, delta, cap, damp, t):
    """y_prev + damp^t * cap * tanh(delta / cap); damp == 1 is exactly y_prev + cap * tanh(delta / cap)."""
    step = cap * torch.tanh(delta / cap)
    if damp != 1.0:
        step = step * damp ** t
    return previous_logits + step


class V2Block(_SubmissionBlock):
    """The submission's block (ffn, local; cli/submission/v2.py) plus the axial option. With ffn="mlp",
    local="none", axial=False it is `Block`."""

    def __init__(self, d, heads, ws, shift, ffn="mlp", local="none", axial=False):
        super().__init__(d, heads, ws, shift, ffn, local)
        self.axial = axial
        if axial:  # no windows: drop the window bias, add the column-attention sublayer
            del self.bias, self.rel
            self.n1c, self.qkvc, self.projc = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, t, g, hw):
        if not self.axial:
            return super().forward(t, g, hw)
        n = t.shape[1]
        if self.local is not None:
            t = self.local(t, hw)
        if isinstance(self.mlp, MixFFN):
            self.mlp.grid = (n, hw)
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


class V2Refiner(LoopExtras, LoopRefiner):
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
        self.edit_gate = None
        if opts.delta_gate:
            self.edit_gate = nn.Linear(d, stride * stride)
            nn.init.zeros_(self.edit_gate.weight)
            nn.init.constant_(self.edit_gate.bias, 5.0)
        if opts.ytok == "skel":
            self.ytok = nn.Linear(2 * stride * stride, d)
        self.smooth = None
        if opts.smooth:
            self.smooth = zero_conv(opts.smooth_k)
        self._init_extras(feature_channels, opts.rgb_readout, opts.step_count, opts.rgb_detail)

    @property
    def structured(self):
        """z is a LoopState (it carries t) with rgb_readout, step_count or a damped step size."""
        return super().structured or self.opts.damp != 1.0

    def _decode(self, c, h, w):
        if isinstance(self.readout, nn.Linear):
            return self.shuffle(self.readout(c).transpose(1, 2).reshape(c.shape[0], -1, h, w))
        return self.readout(c, h, w)

    def _answer_input(self, previous_logits):
        a = self.unshuffle(torch.tanh(previous_logits / 4))
        if self.opts.ytok == "skel":
            # s in [0,1], so tanh(s), not tanh(s/4); 2x pooled map as in soft_cldice (memory), upsampled back
            s = _soft_skel(F.avg_pool2d(torch.sigmoid(previous_logits), 2), _SKEL_ITERS)
            s = F.interpolate(s, scale_factor=2, mode="nearest")
            a = torch.cat([a, self.unshuffle(torch.tanh(s))], 1)
        return a.flatten(2).transpose(1, 2)

    def step(self, features, state, previous_logits):
        self._check(features, previous_logits)
        state, guide, t = self._open(state)
        h, w = features.shape[-2:]
        n, ng = h * w, self.global_tokens.shape[0]
        if state.shape[1] != n + ng:
            raise ValueError("State does not match the feature grid")
        yt = self.ytok(self._answer_input(previous_logits))
        tokens = self._context(features) + yt
        if self.opts.state == "none":
            x = torch.cat([tokens, self.global_tokens[None].expand(tokens.shape[0], -1, -1)], 1)
        else:
            x = state + F.pad(tokens, (0, 0, 0, ng))
        x = self._add_step(x, n, t)
        c = self.core(x, n, (h, w))
        z = c if self.gate is None else state + torch.sigmoid(self.gate(c)) * (c - state)
        delta = self._decode(c[:, :n], h, w)
        if self.smooth is not None:
            delta = delta + self.smooth(delta)
        delta = self._rgb_update(delta, guide, c[:, :n], (h, w))
        if self.edit_gate is not None:
            g = self.shuffle(self.edit_gate(c[:, :n]).transpose(1, 2).reshape(c.shape[0], -1, h, w))
            delta = torch.sigmoid(g) * delta
        y = bounded_update(previous_logits, delta, self.opts.cap, self.opts.damp, t)
        return self._close(z, guide, t), y


def build_v2(feature_channels, model: dict, opts: dict) -> V2Refiner:
    """`model`: V2Refiner keyword arguments (d, depth, heads, window, n_global, stride); `opts`: V2Options."""
    return V2Refiner(feature_channels, **model, opts=V2Options.from_dict(opts))
