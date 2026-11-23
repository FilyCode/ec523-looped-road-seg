"""Refiner v2 = refiner v1 (refiner.py) plus three options; the final submission is screen recipe `k_final`.

- local: a mixer on the grid tokens before attention in every block (`LocalMix`):
  t <- t + Linear(sum of depthwise convs of LayerNorm(t)); global tokens pass through. "dw7" is one 7x7
  conv (k_final); "strip" is a 1x15 plus a 15x1 conv (the midway submission).
- ffn="mixffn": the block MLP gets a depthwise 3x3 conv on the grid tokens between its two Linears (`MixFFN`).
- smooth: delta <- delta + Conv3x3(delta) after the PixelShuffle, before the bounded update.

Every new output layer is zero-init, so an untrained v2 block / smoother is the v1 block / a no-op. Everything
else (tokeniser, context, global tokens, attention, readout, y <- y + 4 tanh(delta / 4)) is `LoopRefiner`:
the shared `self.core` runs once per step, with no K, no randomness and no step index unless step_count.

RGB readout (option rgb_readout, wave 4 T5; RGB as a feature is allowed, docs/STAFF_ANSWERS.md 2026-11-01):
the adapter `RGBFeatures` appends PixelUnshuffle(stride)(rgb) to the encoder features, so the runner's
`features` stays one tensor [B, C + 3 stride^2, h, w] (it calls features.clone()) and the RGB is exact (a
permutation). `feature_channels` keeps meaning the encoder channels C. `initialize` runs `RGBGuide.stem`
once on the full-res RGB and carries the guide g [B,16,H,W] in z (`LoopState`), so its activations are
stored once per unroll, not once per step; each step adds Conv3x3(g * delta) (no bias, zero-init) to the
update delta: a learned RGB-guided, spatially varying 3x3 filter of delta (Deep Guided Filter: guidance
learned). It is zero wherever delta is zero, so the RGB never writes logits on its own (no segmentation
bypass), and an untrained option returns today's logits. RGB never becomes a token: the core does not see
it. Plain encoder features (no RGBFeatures, e.g. the staff demo runner) are accepted only while the RGB term
is identically zero (its last conv all zero, as untrained), where the logits equal those with any RGB; a
trained model raises on them.

RGB detail (option rgb_detail = {"width", "res", "dilations"}, wave 5 w5r; needs rgb_readout, whose RGB input
and LoopState carry it reuses, and replaces its `RGBGuide` with `RGBDetail`): a wider-field, state-conditioned
detail module. The stem runs once per image at 1/res resolution (stride-res 3x3 conv, then one dilated 3x3 per
entry of dilations; receptive field 3 + 2 res sum(dilations) full-res px before the per-step convs). Each step
it reads the update delta (avg-pooled to 1/res) and the core output c (Linear(d, 8, no bias) per token,
bilinearly upsampled to 1/res), maps them to `width` channels with a bias-free 1x1 conv, multiplies them into
the guide, then two bias-free 3x3 convs (the last zero-init) and a bilinear x res upsample give the term added
to delta. Every layer on the state path is bias-free and GELU(0) = 0, so the term is exactly zero wherever
delta and c are both zero: the RGB is a multiplicative gain on the core's own output and cannot write a mask
alone (handout: "convolutions for ... state-conditioned detail recovery are allowed"). Untrained, it returns
today's logits (zero-init last conv).

Step counter (option step_count, wave 4 T4; a step count in z is allowed, docs/STAFF_ANSWERS.md 2026-11-01):
z carries t, the number of steps taken (0 after initialize; the runner still never passes K), and each step
adds step_embed[min(t, STEP_CAP)] (zero-init, so untrained = today) to the global tokens before the core.
t depends only on the steps taken, so prefix consistency holds.

roadseg/v2.py (the ablation screen) imports these classes, so the screen's arms and this file share one copy.
"""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from submission.refiner import Block, Core, LoopRefiner

LOCAL_KERNELS = {"strip": ((1, 15), (15, 1)), "dw7": ((7, 7),)}  # depthwise kernel sizes (rows, cols)
STEP_CAP = 8  # step_count: steps t >= STEP_CAP share one embedding (the staff runner allows K <= 8)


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


def with_rgb(features, rgb):
    """features [B,C,h,w], rgb [B,3,s*h,s*w] -> [B, C + 3 s^2, h, w]: rgb PixelUnshuffled onto the grid."""
    s = rgb.shape[-1] // features.shape[-1]
    if s < 1 or tuple(rgb.shape[-2:]) != (s * features.shape[-2], s * features.shape[-1]):
        raise ValueError(f"rgb {tuple(rgb.shape[-2:])} is not an integer multiple of the feature grid "
                         f"{tuple(features.shape[-2:])}")
    return torch.cat([features, F.pixel_unshuffle(rgb.to(features.dtype), s)], 1)


class RGBFeatures(nn.Module):
    """Baseline adapter wrapper for rgb_readout: forward(rgb) -> (with_rgb(features, rgb), logits).
    feature_channels stays the wrapped encoder's C (what fproj reads); the 3 stride^2 RGB channels follow."""

    def __init__(self, base):
        super().__init__()
        self.base, self.feature_channels = base, base.feature_channels

    def forward(self, rgb):
        features, logits = self.base(rgb)
        return with_rgb(features, rgb), logits


class RGBGuide(nn.Module):
    """stem: Conv3x3(3,16), GELU, Conv3x3(16,16) on the full-res RGB (once per image, in initialize).
    forward(delta, guide) = Conv3x3(16,1, no bias, zero-init)(guide * delta)."""

    def __init__(self, ch=16):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1))
        self.mix = nn.Conv2d(ch, 1, 3, padding=1, bias=False)
        nn.init.zeros_(self.mix.weight)

    def forward(self, delta, guide):
        return self.mix(guide * delta)


DETAIL_RES = (1, 2, 4)  # rgb_detail res: the guide's resolution divisor
DETAIL_C = 8  # rgb_detail: channels of the per-token projection of the core output c


def detail_spec(spec):
    """Validate an rgb_detail option {"width": int >= 1, "res": 1 | 2 | 4, "dilations": non-empty list of ints
    >= 1}; return (width, res, dilations tuple). ValueError names the key that fails."""
    if not isinstance(spec, dict) or set(spec) != {"width", "res", "dilations"}:
        raise ValueError(f"rgb_detail must be a dict with exactly the keys width, res, dilations, "
                         f"got {spec!r}")
    width, res, dil = spec["width"], spec["res"], spec["dilations"]
    if isinstance(width, bool) or not isinstance(width, int) or width < 1:
        raise ValueError(f"rgb_detail width (guide channels) must be an int >= 1, got {width!r}")
    if isinstance(res, bool) or res not in DETAIL_RES:
        raise ValueError(f"rgb_detail res (guide resolution divisor) must be one of {DETAIL_RES}, "
                         f"got {res!r}")
    if (not isinstance(dil, (list, tuple)) or not dil
            or any(isinstance(r, bool) or not isinstance(r, int) or r < 1 for r in dil)):
        raise ValueError(f"rgb_detail dilations must be a non-empty list of ints >= 1, got {dil!r}")
    return width, res, tuple(dil)


class RGBDetail(nn.Module):
    """rgb_detail (see the module docstring). stem(rgb) -> guide [B, width, H/res, W/res], once per image;
    forward(delta [B,1,H,W], guide, c [B,d,h,w]) -> the detail term [B,1,H,W], zero when delta and c are
    both zero."""

    def __init__(self, d, width, res, dilations):
        super().__init__()
        self.res = res
        layers = [nn.Conv2d(3, width, 3, stride=res, padding=1), nn.GELU()]
        for r in dilations:
            layers += [nn.Conv2d(width, width, 3, padding=r, dilation=r), nn.GELU()]
        self.stem = nn.Sequential(*layers[:-1])  # no GELU after the last conv (as RGBGuide.stem)
        self.cproj = nn.Linear(d, DETAIL_C, bias=False)
        self.inp = nn.Conv2d(1 + DETAIL_C, width, 1, bias=False)
        self.mid = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.out = nn.Conv2d(width, 1, 3, padding=1, bias=False)
        nn.init.zeros_(self.out.weight)
        self.act = nn.GELU()

    def forward(self, delta, guide, c):
        size = guide.shape[-2:]
        d = F.avg_pool2d(delta, self.res) if self.res > 1 else delta
        c8 = self.cproj(c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        c8 = F.interpolate(c8, size=size, mode="bilinear", align_corners=False)
        m = self.out(self.act(self.mid(guide * self.inp(torch.cat([d, c8], 1)))))
        if self.res == 1:
            return m
        return F.interpolate(m, scale_factor=self.res, mode="bilinear", align_corners=False)


class LoopState(NamedTuple):
    """z when rgb_readout or step_count is on: grid + global tokens [B,N+G,d], the RGB guide [B,16,H,W] (with
    rgb_detail [B,width,H/res,W/res]; None without rgb_readout) and t, the number of steps taken."""
    tokens: torch.Tensor
    guide: torch.Tensor | None
    t: int


def tokens_of(state):
    """The token tensor of z: z itself, or LoopState.tokens."""
    return state.tokens if isinstance(state, LoopState) else state


class LoopExtras:
    """Mixin (before `LoopRefiner`) for the options that need more than tokens in z: rgb_readout, step_count.
    With both off it adds no parameter and z stays the token tensor: the model is bit-identical to today."""

    def _init_extras(self, feature_channels, rgb_readout, step_count=False, rgb_detail=None):
        self.enc_channels = feature_channels
        self.rgb = RGBGuide() if rgb_readout else None
        if rgb_detail is not None:
            spec = detail_spec(rgb_detail)
            if not rgb_readout:
                raise ValueError("rgb_detail replaces the rgb_readout guide and reads its RGB input: it "
                                 "needs rgb_readout=True")
            if self.stride % spec[1]:  # H = h * stride must divide by res for the x res upsample to give H
                raise ValueError(f"rgb_detail res {spec[1]} must divide the token stride {self.stride}")
            self.rgb = RGBDetail(self.d, *spec)
        self.step_embed = None
        if step_count:
            if self.global_tokens.shape[0] == 0:
                raise ValueError("step_count adds its embedding to the global tokens: it needs n_global > 0")
            self.step_embed = nn.Parameter(torch.zeros(STEP_CAP + 1, self.d))

    @property
    def structured(self):
        return self.rgb is not None or self.step_embed is not None

    def _rgb_in(self, features):
        """True if features carry the RGB tile (RGBFeatures). False for plain encoder features, accepted only
        while the RGB term is identically zero (its bias-free last conv is all zero, as untrained: the staff
        demo runner), where the logits equal those with any RGB. ValueError otherwise."""
        want = self.enc_channels + 3 * self.stride * self.stride
        if features.shape[1] == want:
            return True
        last = self.rgb.mix if isinstance(self.rgb, RGBGuide) else self.rgb.out
        if features.shape[1] == self.enc_channels and not last.weight.any():
            return False
        raise ValueError(f"rgb_readout needs features with {self.enc_channels} encoder + "
                         f"{want - self.enc_channels} RGB channels (RGBFeatures), got {features.shape[1]} "
                         "(plain encoder features only while the RGB term is zero, i.e. untrained)")

    def _context(self, features):
        if self.rgb is not None and self._rgb_in(features):
            features = features[:, :self.enc_channels]
        return super()._context(features)

    def initialize(self, features, initial_logits):
        z = super().initialize(features, initial_logits)
        if not self.structured:
            return z
        guide = None
        if self.rgb is not None and self._rgb_in(features):
            guide = self.rgb.stem(self.shuffle(features[:, self.enc_channels:]))
        return LoopState(z, guide, 0)

    def _open(self, state):
        """state -> (tokens, guide, t)."""
        if not self.structured:
            return state, None, 0
        if not isinstance(state, LoopState):
            raise TypeError("rgb_readout / step_count carry a LoopState in z (from initialize), "
                            f"got {type(state)}")
        return state

    def _close(self, z, guide, t):
        return LoopState(z, guide, t + 1) if self.structured else z

    def _add_step(self, x, n, t):
        """step_count: x's global tokens (rows n:) + step_embed[min(t, STEP_CAP)]."""
        if self.step_embed is None:
            return x
        return torch.cat([x[:, :n], x[:, n:] + self.step_embed[min(t, STEP_CAP)]], 1)

    def _rgb_update(self, delta, guide, c, hw):
        """delta + the RGB term; c = the core output's grid tokens [B,N,d] (read by rgb_detail only). No guide
        (plain features, see _rgb_in): the term is zero, so delta."""
        if self.rgb is None or guide is None:
            return delta
        if isinstance(self.rgb, RGBDetail):
            return delta + self.rgb(delta, guide, grid(c, c.shape[1], hw))
        return delta + self.rgb(delta, guide)


class V2Refiner(LoopExtras, LoopRefiner):
    """`LoopRefiner` with a `V2Core` (if ffn or local is set), the optional smoother and the `LoopExtras`."""

    def __init__(self, feature_channels, d=192, depth=3, heads=6, window=8, n_global=4, stride=16,
                 ffn="mlp", local="none", smooth=False, rgb_readout=False, step_count=False, rgb_detail=None):
        super().__init__(feature_channels, d, depth, heads, window, n_global, stride)
        if ffn != "mlp" or local != "none":
            self.core = V2Core(d, depth, heads, window, ffn, local)
        self.smooth = zero_conv(3) if smooth else None
        self._init_extras(feature_channels, rgb_readout, step_count, rgb_detail)

    def step(self, features, state, previous_logits):
        self._check(features, previous_logits)
        state, guide, t = self._open(state)
        h, w = features.shape[-2:]
        n, ng = h * w, self.global_tokens.shape[0]
        if state.shape[1] != n + ng:
            raise ValueError("State does not match the feature grid")
        yt = self.ytok(self.unshuffle(torch.tanh(previous_logits / 4)).flatten(2).transpose(1, 2))
        x = self._add_step(state + F.pad(self._context(features) + yt, (0, 0, 0, ng)), n, t)
        z = self.core(x, n, (h, w))
        delta = self.shuffle(self.readout(z[:, :n]).transpose(1, 2).reshape(z.shape[0], -1, h, w))
        if self.smooth is not None:
            delta = delta + self.smooth(delta)
        delta = self._rgb_update(delta, guide, z[:, :n], (h, w))
        return self._close(z, guide, t), previous_logits + 4.0 * torch.tanh(delta / 4.0)
