"""Control B variant of refiner v1: identical to cli/submission/refiner.py except the per-step
cap is a constructor argument (`cap`, persistent buffer, default 4.0 for bit-exact parity with
the frozen main-run file) instead of the literal `4`. Default-constructed instances are
bit-for-bit identical to the frozen file; `cap=16` is Control B's config
(configs/refiner_v1_capb.json). Because `cap` is a persistent buffer, it is saved in the
checkpoint and restored by `load_state_dict(strict=True)` at eval time, so the real staff
predict.py (run through scripts/run_predict_capb.py's sys.modules redirect) uses whichever cap
the loaded checkpoint was trained with.

Per step: tokenise y (PixelUnshuffle 16 -> linear), add to z and the image context fproj(f)
(recomputed every step, so a change to f changes the output), run the shared core once,
decode a full-resolution correction with PixelShuffle 16, y <- y + cap * tanh(delta / cap).
No step counter, no K input, no randomness.
Attention is written out (matmul + bias + mask + softmax) because the window mask, the
relative bias and the global keys are easier to read and test that way. (Bit-exactness does
not require it: timm's ViT already uses SDPA in E; Task 10 check 1 verifies the GPU path.)
"""
import torch
from torch import nn
from torch.nn import functional as F


def _rel_index(ws):
    coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
    rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0) + (ws - 1)
    return rel[..., 0] * (2 * ws - 1) + rel[..., 1]


def _attend(q, k, v, bias, keep):
    s = (q @ k.transpose(-2, -1)) * q.shape[-1] ** -0.5
    if bias is not None:
        s = s + bias
    s = s.masked_fill(~keep, float("-inf"))
    return torch.softmax(s.float(), dim=-1).to(v.dtype) @ v


def _partition(x, ws, shift):
    """x [B,h,w,C] -> windows [B,nW,ws*ws,C], valid [1,nW,ws*ws], geometry."""
    b, h, w, c = x.shape
    pt, pl = shift, shift
    pb, pr = (-(h + pt)) % ws, (-(w + pl)) % ws
    xp = F.pad(x, (0, 0, pl, pr, pt, pb))
    valid = F.pad(torch.ones(1, h, w, 1, device=x.device), (0, 0, pl, pr, pt, pb)) > 0
    hh, ww = h + pt + pb, w + pl + pr

    def split(a):
        a = a.view(a.shape[0], hh // ws, ws, ww // ws, ws, a.shape[-1]).permute(0, 1, 3, 2, 4, 5)
        return a.reshape(a.shape[0], -1, ws * ws, a.shape[-1])
    return split(xp), split(valid)[..., 0], (pt, pl, hh, ww)


def _merge(xw, h, w, ws, geom):
    pt, pl, hh, ww = geom
    b, c = xw.shape[0], xw.shape[-1]
    x = xw.view(b, hh // ws, ww // ws, ws, ws, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hh, ww, c)
    return x[:, pt:pt + h, pl:pl + w]


class Block(nn.Module):
    def __init__(self, d, heads, ws, shift):
        super().__init__()
        self.h, self.ws, self.shift = heads, ws, shift
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.bias = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, heads))
        self.register_buffer("rel", _rel_index(ws), persistent=False)

    def forward(self, t, g, hw):
        b, n, d = t.shape
        h, w = hw
        hd = d // self.h
        x = self.n1(torch.cat([t, g], 1))
        q, k, v = self.qkv(x).view(b, n + g.shape[1], 3, self.h, hd).permute(2, 0, 3, 1, 4)
        # global tokens attend to everything
        gq = q[:, :, n:]
        all_keys = torch.ones(1, 1, 1, n + g.shape[1], dtype=torch.bool, device=t.device)
        g_out = _attend(gq, k, v, None, all_keys)
        # grid tokens attend within their window + to the global tokens
        def grid(a):
            return a[:, :, :n].permute(0, 2, 1, 3).reshape(b, h, w, self.h * hd)
        qw, valid, geom = _partition(grid(q), self.ws, self.shift)
        kw, _, _ = _partition(grid(k), self.ws, self.shift)
        vw, _, _ = _partition(grid(v), self.ws, self.shift)
        nw, m = qw.shape[1], self.ws * self.ws

        def heads(a):
            return a.view(b, nw, m, self.h, hd).permute(0, 1, 3, 2, 4)  # [B,nW,H,m,hd]
        gk = k[:, :, n:][:, None].expand(b, nw, -1, -1, -1)
        gv = v[:, :, n:][:, None].expand(b, nw, -1, -1, -1)
        kk, vv = torch.cat([heads(kw), gk], 3), torch.cat([heads(vw), gv], 3)
        rb = self.bias[self.rel.view(-1)].view(m, m, self.h).permute(2, 0, 1)
        bias = torch.cat([rb, rb.new_zeros(self.h, m, g.shape[1])], -1)
        keep = torch.cat([valid, valid.new_ones(1, nw, g.shape[1])], -1)[:, :, None, None, :]
        ow = _attend(heads(qw), kk, vv, bias, keep).permute(0, 1, 3, 2, 4).reshape(b, nw, m, d)
        t_out = _merge(ow, h, w, self.ws, geom).reshape(b, n, d)
        g_out = g_out.permute(0, 2, 1, 3).reshape(b, -1, d)
        x = torch.cat([t, g], 1) + self.proj(torch.cat([t_out, g_out], 1))
        x = x + self.mlp(self.n2(x))
        return x[:, :n], x[:, n:]


class Core(nn.Module):
    def __init__(self, d, depth, heads, ws):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, heads, ws, (ws // 2) * (i % 2)) for i in range(depth))
        self.norm = nn.LayerNorm(d)

    def forward(self, x, n, hw):
        t, g = x[:, :n], x[:, n:]
        for blk in self.blocks:
            t, g = blk(t, g, hw)
        return self.norm(torch.cat([t, g], 1))


class LoopRefiner(nn.Module):
    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16,
                 cap=4.0):
        super().__init__()
        self.stride, self.d = stride, d
        self.fproj = nn.Sequential(nn.Conv2d(feature_channels, d, 1), nn.GroupNorm(1, d))
        self.ytok = nn.Linear(stride * stride, d)
        self.global_tokens = nn.Parameter(torch.randn(n_global, d) * 0.02)
        self.core = Core(d, depth, heads, window)
        self.readout = nn.Linear(d, stride * stride)
        nn.init.normal_(self.readout.weight, std=1e-4)
        nn.init.zeros_(self.readout.bias)
        self.unshuffle, self.shuffle = nn.PixelUnshuffle(stride), nn.PixelShuffle(stride)
        self.register_buffer("cap", torch.tensor(float(cap)))  # persistent: saved in the checkpoint

    def _check(self, f, y):
        h, w = f.shape[-2:]
        if y.shape[-2:] != (h * self.stride, w * self.stride):
            raise ValueError(f"y {tuple(y.shape[-2:])} must be features {(h, w)} x stride {self.stride}")

    def _context(self, features):
        return self.fproj(features).flatten(2).transpose(1, 2)

    def initialize(self, features, initial_logits):
        self._check(features, initial_logits)
        b = features.shape[0]
        z = torch.cat([self._context(features), self.global_tokens[None].expand(b, -1, -1)], 1)
        return z

    def step(self, features, state, previous_logits):
        self._check(features, previous_logits)
        h, w = features.shape[-2:]
        n = h * w
        if state.shape[1] != n + self.global_tokens.shape[0]:
            raise ValueError("State does not match the feature grid")
        yt = self.ytok(self.unshuffle(torch.tanh(previous_logits / 4)).flatten(2).transpose(1, 2))
        x = state + F.pad(self._context(features) + yt, (0, 0, 0, self.global_tokens.shape[0]))
        z = self.core(x, n, (h, w))
        delta = self.shuffle(self.readout(z[:, :n]).transpose(1, 2).reshape(z.shape[0], -1, h, w))
        y = previous_logits + self.cap * torch.tanh(delta / self.cap)
        return z, y
