"""Refiner v2 = refiner v1 (refiner.py) plus three options; the final submission is screen recipe `k_final`.

- local: a mixer on the grid tokens before attention in every block (`LocalMix`):
  t <- t + Linear(sum of depthwise convs of LayerNorm(t)); global tokens pass through. "dw7" is one 7x7
  conv (k_final); "strip" is a 1x15 plus a 15x1 conv (the midway submission).
- ffn="mixffn": the block MLP gets a depthwise 3x3 conv on the grid tokens between its two Linears (`MixFFN`).
- smooth: delta <- delta + Conv3x3(delta) after the PixelShuffle, before the bounded update.

Every new output layer is zero-init, so an untrained v2 block / smoother is the v1 block / a no-op. Everything
else (tokeniser, context, global tokens, attention, readout, y <- y + 4 tanh(delta / 4)) is `LoopRefiner`:
the shared `self.core` runs once per step, with no step index, no K and no randomness.

roadseg/v2.py (the ablation screen) imports these classes, so the screen's arms and this file share one copy.
"""
import torch
from torch import nn
from torch.nn import functional as F

from submission.refiner import Block, Core, LoopRefiner

LOCAL_KERNELS = {"strip": ((1, 15), (15, 1)), "dw7": ((7, 7),)}  # depthwise kernel sizes (rows, cols)


def grid(a, n, hw):
    """Grid tokens [B,N,C] -> [B,C,h,w] (the first n tokens; global tokens dropped)."""
    return a[:, :n].transpose(1, 2).reshape(a.shape[0], -1, *hw)


def tokens(a):
    """[B,C,h,w] -> tokens [B,h*w,C]."""
    return a.flatten(2).transpose(1, 2)


def zero_conv(k):
    """Conv2d(1, 1, k) with 'same' padding and zero weight and bias: the smoother starts as a no-op."""
    conv = nn.Conv2d(1, 1, k, padding=k // 2)
    nn.init.zeros_(conv.weight)
    nn.init.zeros_(conv.bias)
    return conv


class LocalMix(nn.Module):
    """t <- t + Linear(sum_k DW_k(LayerNorm(t))) on grid tokens; DW_k depthwise with kernel kernels[k]."""

    def __init__(self, d, kernels):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.dw = nn.ModuleList(nn.Conv2d(d, d, (kh, kw), padding=(kh // 2, kw // 2), groups=d)
                                for kh, kw in kernels)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, t, hw):
        a = grid(self.norm(t), t.shape[1], hw)
        a = sum(conv(a) for conv in self.dw)
        return t + self.out(tokens(a))


class MixFFN(nn.Module):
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
        x = torch.cat([tokens(self.dw(grid(x, n, hw))), x[:, n:]], 1)
        return self.fc2(self.act(x))


class V2Block(Block):
    """`Block` with an optional `LocalMix` before attention and an optional `MixFFN` as its MLP."""

    def __init__(self, d, heads, ws, shift, ffn="mlp", local="none"):
        super().__init__(d, heads, ws, shift)
        self.local = LocalMix(d, LOCAL_KERNELS[local]) if local != "none" else None
        if ffn == "mixffn":
            self.mlp = MixFFN(d)

    def forward(self, t, g, hw):
        if self.local is not None:
            t = self.local(t, hw)
        if isinstance(self.mlp, MixFFN):
            self.mlp.grid = (t.shape[1], hw)
        return super().forward(t, g, hw)


class V2Core(Core):
    """`Core` built from `V2Block`s (same shifts as v1); `Core.forward` is reused unchanged."""

    def __init__(self, d, depth, heads, ws, ffn, local):
        nn.Module.__init__(self)
        self.blocks = nn.ModuleList(V2Block(d, heads, ws, (ws // 2) * (i % 2), ffn, local)
                                    for i in range(depth))
        self.norm = nn.LayerNorm(d)


class V2Refiner(LoopRefiner):
    """`LoopRefiner` with a `V2Core` (if ffn or local is set) and the optional smoother; v1 `initialize`."""

    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16,
                 ffn="mlp", local="none", smooth=False):
        super().__init__(feature_channels, d, depth, heads, window, n_global, stride)
        if ffn != "mlp" or local != "none":
            self.core = V2Core(d, depth, heads, window, ffn, local)
        self.smooth = zero_conv(3) if smooth else None

    def step(self, features, state, previous_logits):
        self._check(features, previous_logits)
        h, w = features.shape[-2:]
        n, ng = h * w, self.global_tokens.shape[0]
        if state.shape[1] != n + ng:
            raise ValueError("State does not match the feature grid")
        yt = self.ytok(self.unshuffle(torch.tanh(previous_logits / 4)).flatten(2).transpose(1, 2))
        x = state + F.pad(self._context(features) + yt, (0, 0, 0, ng))
        z = self.core(x, n, (h, w))
        delta = self.shuffle(self.readout(z[:, :n]).transpose(1, 2).reshape(z.shape[0], -1, h, w))
        if self.smooth is not None:
            delta = delta + self.smooth(delta)
        return z, previous_logits + 4.0 * torch.tanh(delta / 4.0)
