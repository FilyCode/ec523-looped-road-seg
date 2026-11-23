"""On-the-fly input enrichment (wave 4, T6; D023: augment in the training code, never store the results).

config["enrich"] = {"brightness", "contrast", "saturation", "hue", "noise", "blur"[, "d4"]}: every training
sample, every time it is drawn, gets the whole chain below, each step with its own random magnitude
drawn uniformly from a range that contains the identity (all six keys are required, so run.json records
every range):

  d4         element t ~ U{0..7} of signals.DIHEDRAL on image and labels. Optional key "d4" (True, False
             or "mirrors"; default True when absent); False gives t = 0 (colour-only enrichment, which
             may then be combined with grid_flip). The draw for t is consumed either way, so the
             photometric draws of one seed are identical with d4 True or False. "mirrors" draws t
             uniformly from MIRRORS = (0, 1, 2, 6, 7): identity, horizontal, vertical, main-diagonal and
             anti-diagonal mirror (no 90/180/270 degree rotations); it consumes a draw over 5 values
             instead of 8, so its photometric draws differ from those of d4 True. It may be combined
             with grid_flip.
  brightness rgb * b,                     b ~ U(1 - m, 1 + m)
  contrast   blend with the mean luma,    c ~ U(1 - m, 1 + m)
  saturation blend with the pixel luma,   s ~ U(1 - m, 1 + m)
  hue        rotation of the YIQ chroma plane by h turns, h ~ U(-m, m)
  blur       separable Gaussian, sigma ~ U(0, m) pixels (reflect padding)
  noise      + sigma * N(0, 1) per pixel and channel, sigma ~ U(0, m)

applied in that order, clamped to [0, 1] after each photometric step. A step whose drawn value is its identity
is skipped, so zero ranges with t = 0 return the input unchanged. The draws come from a per-sample
random.Random seeded by (run seed, epoch, index) in TileSet, so they are reproducible and independent of the
DataLoader worker count; the training generators (gen, sig_gen) are not touched.

config["copies"] = {"n", "geometry", "colour"} (needs enrich with d4 False; train.check_signals) makes TileSet
yield n items per tile per epoch instead of one; draw_copy gives each copy's parameters. Copy 0 is the
plain tile (NO_CHANGE). Geometry and colour are one value for every copy c >= 1, or a list of n - 1
values with entry c - 1 for copy c, so one run can mix kinds. Copy c >= 1 gets t uniform from
COPY_GEOMETRY[geometry] and, with colour True, the photometric chain drawn from the enrich ranges (else
none). "grid_mirror" draws its t the same way, but TileSet moves only the labels and fit moves the encoded
features of that sample (not the pixels).
"""
import math
import random

import torch
from torch.nn import functional as F

from roadseg import signals

KEYS = ("brightness", "contrast", "saturation", "hue", "noise", "blur")
# Largest allowed range per key: factors 1 +- m must stay positive; a hue turn beyond 0.5 repeats.
LIMITS = {"brightness": 1.0, "contrast": 1.0, "saturation": 1.0, "hue": 0.5,
          "noise": math.inf, "blur": math.inf}
MIRRORS = (0, 1, 2, 6, 7)  # signals.DIHEDRAL indices: identity and the four mirror axes
# config copies geometry -> the signals.DIHEDRAL ids a copy c >= 1 draws t from (uniformly)
COPY_GEOMETRY = {"none": (0,), "mirror": (1, 2, 6, 7), "rotate": (3, 4, 5), "grid_mirror": (1, 2, 6, 7)}
# H2 (docs/H0_ENCODER_TASKS.md): cache-build-time colour variant -> blue_red_shift delta. 0.03 is the
# measured Train-rural-road-to-dev-rural-road mean (blue - red) gap (scripts/measure_bluered_shift.py,
# job 8672942: train mean 0.0106, dev mean 0.0436, gap 0.033), not the external report's unverified
# "+0.17" figure -- push Train toward dev's mean, not an unexplained tail statistic.
COLOUR_VARIANTS = {"aug_bluered": 0.03}
NO_CHANGE = {"t": 0, "brightness": 1.0, "contrast": 1.0, "saturation": 1.0, "hue": 0.0, "blur": 0.0,
             "noise": 0.0, "noise_seed": 0}  # apply() returns its input unchanged
LUMA = (0.299, 0.587, 0.114)
_YIQ = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]],
                    dtype=torch.float64)


def check(cfg):
    """ValueError unless every key in KEYS is a number with 0 <= m < LIMITS[key] (0 <= m for noise/blur)
    and the optional "d4" is a bool or the string "mirrors"."""
    for k in KEYS:
        m = cfg[k]
        if isinstance(m, bool) or not isinstance(m, (int, float)) or not 0 <= m < LIMITS[k]:
            bound = f"< {LIMITS[k]}" if math.isfinite(LIMITS[k]) else "finite"
            raise ValueError(f"config enrich {k} must be a number with 0 <= {k} and {k} {bound}, got {m!r}")
    if "d4" in cfg and not isinstance(cfg["d4"], bool) and cfg["d4"] != "mirrors":
        raise ValueError(f"config enrich d4 must be a bool or 'mirrors' (True = random d4 element per "
                         f"sample, False = none, 'mirrors' = identity or one of the 4 mirror axes), "
                         f"got {cfg['d4']!r}")


def draw(rng, cfg):
    """One sample's parameters from random.Random `rng` and the ranges in `cfg` (see module docstring)."""
    d4 = cfg.get("d4", True)
    if d4 == "mirrors":
        t = MIRRORS[rng.randrange(len(MIRRORS))]
    else:
        t = rng.randrange(len(signals.DIHEDRAL))  # drawn even with d4 off, so the other draws do not shift
    return {"t": t if d4 else 0,
            "brightness": 1 + rng.uniform(-cfg["brightness"], cfg["brightness"]),
            "contrast": 1 + rng.uniform(-cfg["contrast"], cfg["contrast"]),
            "saturation": 1 + rng.uniform(-cfg["saturation"], cfg["saturation"]),
            "hue": rng.uniform(-cfg["hue"], cfg["hue"]),
            "blur": rng.uniform(0, cfg["blur"]),
            "noise": rng.uniform(0, cfg["noise"]),
            "noise_seed": rng.getrandbits(63)}


def draw_copy(c, key, cfg, copies):
    """Parameters of copy `c` of one tile under config copies `copies`, with `cfg` the enrich ranges and
    `key` the (seed, epoch, tile) string. Copy 0: NO_CHANGE, no draw. Copy c >= 1: t from
    random.Random(key:c:geometry), the colour chain from random.Random(key:c:colour) (draw with d4 False) when
    copies colour is True. Separate streams: arms with the same geometry share t, arms with colour share the
    photometric draws."""
    if c == 0:
        return dict(NO_CHANGE)
    ids = COPY_GEOMETRY[copy_value(copies["geometry"], c)]
    t = ids[random.Random(f"{key}:{c}:geometry").randrange(len(ids))]
    coloured = copy_value(copies["colour"], c)
    p = draw(random.Random(f"{key}:{c}:colour"), {**cfg, "d4": False}) if coloured else NO_CHANGE
    return {**p, "t": t}


def copy_value(setting, c):
    """Copy c >= 1's entry of a copies `geometry` or `colour` setting: the setting itself when it is a single
    value (a str or bool, the same for every copy), else element c - 1 of the list of n - 1 values."""
    return setting[c - 1] if isinstance(setting, list) else setting


def has_grid_mirror(copies):
    """True when any copy c >= 1 of config copies has geometry "grid_mirror" (items then carry t)."""
    return any(copy_value(copies["geometry"], c) == "grid_mirror" for c in range(1, copies["n"]))


def _luma(rgb):
    return (rgb * rgb.new_tensor(LUMA).view(3, 1, 1)).sum(0, keepdim=True)


def _hue_matrix(h):
    a = 2 * math.pi * h
    rot = torch.tensor([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]],
                       dtype=torch.float64)
    return torch.linalg.inv(_YIQ) @ rot @ _YIQ


def _blur(rgb, sigma):
    r = max(1, math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, dtype=torch.float64)
    k = torch.exp(-x * x / (2 * sigma * sigma))
    k = (k / k.sum()).to(rgb.dtype)
    out = F.pad(rgb[None], (r, r, r, r), mode="reflect")
    out = F.conv2d(out, k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    return F.conv2d(out, k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)[0]


def blue_red_shift(rgb, delta):
    """H2 (docs/H0_ENCODER_TASKS.md): shifts blue (+delta/2) and red (-delta/2), clamped to [0, 1], so
    the net per-pixel (blue - red) delta is `delta` while total luma is approximately preserved (a
    symmetric split rather than blue-only, to avoid confounding the shift with a brightness change).
    Channel dim -3 (not 0): works on unbatched [3, H, W] or a batched [..., 3, H, W], matching
    signals.dihedral's "last two dims" convention one dim further in. A cache-build-time, deterministic
    transform (like signals.dihedral for AUG_VARIANTS) -- not part of the per-epoch random `apply` chain
    above, and not threaded through `check`/`draw`/`draw_copy`."""
    out = rgb.clone()
    out.select(-3, 2).add_(delta / 2)
    out.select(-3, 0).sub_(delta / 2)
    return out.clamp(0, 1)


def apply(rgb, labels, p):
    """(rgb, labels) after the chain with parameters `p` (from draw). rgb: float [3, H, W] in [0, 1];
    labels: [H, W]. The geometric step moves both the same way; the photometric steps touch rgb only."""
    rgb, labels = signals.dihedral(rgb, p["t"]), signals.dihedral(labels, p["t"])
    if p["brightness"] != 1:
        rgb = (rgb * p["brightness"]).clamp(0, 1)
    if p["contrast"] != 1:
        m = _luma(rgb).mean()
        rgb = ((rgb - m) * p["contrast"] + m).clamp(0, 1)
    if p["saturation"] != 1:
        g = _luma(rgb)
        rgb = ((rgb - g) * p["saturation"] + g).clamp(0, 1)
    if p["hue"] != 0:
        rgb = torch.einsum("ij,jhw->ihw", _hue_matrix(p["hue"]).to(rgb.dtype), rgb).clamp(0, 1)
    if p["blur"] > 0:
        rgb = _blur(rgb, p["blur"]).clamp(0, 1)
    if p["noise"] > 0:
        gen = torch.Generator().manual_seed(p["noise_seed"])
        rgb = (rgb + p["noise"] * torch.randn(rgb.shape, generator=gen, dtype=rgb.dtype)).clamp(0, 1)
    return rgb.contiguous(), labels.contiguous()
