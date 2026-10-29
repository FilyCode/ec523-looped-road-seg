"""Refiner v1 (refiner.py) plus a local mixer on the grid tokens before attention in every block.

The mixer (`LocalMix`) is t <- t + Linear(sum of depthwise convs of LayerNorm(t)), on the grid tokens only
(global tokens pass through). For local="strip" the convs are 1x15 and 15x1, so each token sees its full
row and column neighbourhood out to 7 tokens. The output Linear is zero-init, so an untrained block equals
the v1 block. Everything else (tokeniser, context, global tokens, attention, readout, the update
y <- y + 4 tanh(delta / 4)) is `LoopRefiner` unchanged: the shared `self.core` runs once per step, with no
step index, no K and no randomness.

roadseg/v2.py (the ablation screen) imports these classes, so the screen's arms and this file share one copy.
"""
from torch import nn

from submission.refiner import Block, Core, LoopRefiner

LOCAL_KERNELS = {"strip": ((1, 15), (15, 1))}  # depthwise kernel sizes (rows, cols) per local mixer


def grid(a, n, hw):
    """Grid tokens [B,N,C] -> [B,C,h,w] (the first n tokens; global tokens dropped)."""
    return a[:, :n].transpose(1, 2).reshape(a.shape[0], -1, *hw)


def tokens(a):
    """[B,C,h,w] -> tokens [B,h*w,C]."""
    return a.flatten(2).transpose(1, 2)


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


class LocalBlock(Block):
    """`Block` with `LocalMix` applied to the grid tokens before attention."""

    def __init__(self, d, heads, ws, shift, kernels):
        super().__init__(d, heads, ws, shift)
        self.local = LocalMix(d, kernels)

    def forward(self, t, g, hw):
        return super().forward(self.local(t, hw), g, hw)


class LocalCore(Core):
    """`Core` built from `LocalBlock`s (same shifts as v1); `Core.forward` is reused unchanged."""

    def __init__(self, d, depth, heads, ws, kernels):
        nn.Module.__init__(self)
        self.blocks = nn.ModuleList(LocalBlock(d, heads, ws, (ws // 2) * (i % 2), kernels)
                                    for i in range(depth))
        self.norm = nn.LayerNorm(d)


class LocalRefiner(LoopRefiner):
    """`LoopRefiner` whose shared core is a `LocalCore`; `initialize` and `step` are v1's."""

    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16,
                 local="strip"):
        super().__init__(feature_channels, d, depth, heads, window, n_global, stride)
        self.core = LocalCore(d, depth, heads, window, LOCAL_KERNELS[local])
