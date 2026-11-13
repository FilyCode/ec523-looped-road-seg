"""Training-only signals for the v2 screen (spec docs/history/specs/2026-10-25-v2-screen-design.md).

Every random function takes an explicit `torch.Generator` (train.fit passes `sig_gen`, never the main
generator, so the data order of every arm equals v1's). Draws are made on the CPU generator; masks are
built on the input's device.
"""
import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import skeletonize
from torch.nn import functional as F

from roadseg.losses import _soft_skel

FLIPS = (0, 1, 2)  # 0: none, 1: hflip (last dim), 2: vflip (second-to-last dim)


def _randint(gen, lo, hi):
    """Uniform integer in [lo, hi] inclusive."""
    return int(torch.randint(int(lo), int(hi) + 1, (1,), generator=gen))


def _rand(gen):
    return float(torch.rand(1, generator=gen))


def _median_or(x, fallback):
    return float(x.median()) if x.numel() else float(fallback)


def _square(mask, cy, cx, side):
    h, w = mask.shape
    y0, x0 = max(0, cy - side // 2), max(0, cx - side // 2)
    mask[y0:min(h, y0 + side), x0:min(w, x0 + side)] = True


def _segment(h, w, gen, length, width, device):
    """Boolean [h, w] mask of a straight segment of `length` px and `width` px, random position/angle."""
    cy, cx = _rand(gen) * (h - 1), _rand(gen) * (w - 1)
    ang = _rand(gen) * torch.pi
    dy, dx = torch.sin(torch.tensor(ang)).item(), torch.cos(torch.tensor(ang)).item()
    ay, ax = cy - dy * length / 2, cx - dx * length / 2
    yy = torch.arange(h, device=device, dtype=torch.float32)[:, None]
    xx = torch.arange(w, device=device, dtype=torch.float32)[None, :]
    t = ((yy - ay) * dy + (xx - ax) * dx).clamp(0, length)  # projection onto the segment
    dist2 = (yy - (ay + t * dy)) ** 2 + (xx - (ax + t * dx)) ** 2
    return dist2 <= (width / 2) ** 2


def corrupt_y0(y0, gt, gen, p=0.5, erase=(0, 4), erase_px=(32, 128), blobs=(0, 3), blob_px=(16, 64),
               width=(4, 12), gap_px=(4, 16), p_wipe=0.1, p_wipe_road=None):
    """Per sample with prob p, corrupt the starting logits y0 [B,1,H,W] (amendment D4).

    Values come from the tile's own y0: erased road takes the median of {y0 < 0} (fallback -12), added
    segments the median of {y0 > 0} (fallback +4). With prob `p_wipe` the whole tile is wiped to background
    (`p_wipe_road` instead for a tile with a GT road pixel, when set; None = p_wipe for every tile, the same
    draws either way);
    otherwise 0-4 erasures, each with prob 1/2 a short gap (side `gap_px`, centred on a GT-road pixel; a
    square if the tile has no road) or a square (side `erase_px`), then 0-3 false road segments
    (length `blob_px`, width `width`). Erasure: y0 = min(y0, neg); addition: y0 = max(y0, pos).
    """
    out = y0.clone()
    _, _, h, w = y0.shape
    for b in range(y0.shape[0]):
        if _rand(gen) >= p:
            continue
        yb = y0[b, 0]
        neg = _median_or(yb[yb < 0], -12.0)
        pos = _median_or(yb[yb > 0], 4.0)
        has_road = p_wipe_road is not None and bool((gt[b, 0] > 0.5).any())
        if _rand(gen) < (p_wipe_road if has_road else p_wipe):
            out[b, 0] = torch.minimum(yb, yb.new_tensor(neg))
            continue
        erase_mask = torch.zeros(h, w, dtype=torch.bool, device=y0.device)
        road = torch.nonzero(gt[b, 0] > 0.5)
        for _ in range(_randint(gen, *erase)):
            if _rand(gen) < 0.5 and len(road):
                cy, cx = road[_randint(gen, 0, len(road) - 1)].tolist()
                _square(erase_mask, cy, cx, _randint(gen, *gap_px))
            else:
                cy, cx = _randint(gen, 0, h - 1), _randint(gen, 0, w - 1)
                _square(erase_mask, cy, cx, _randint(gen, *erase_px))
        add_mask = torch.zeros(h, w, dtype=torch.bool, device=y0.device)
        for _ in range(_randint(gen, *blobs)):
            add_mask |= _segment(h, w, gen, _randint(gen, *blob_px), _randint(gen, *width), y0.device)
        o = torch.where(erase_mask, torch.minimum(yb, yb.new_tensor(neg)), yb)
        out[b, 0] = torch.where(add_mask, torch.maximum(o, o.new_tensor(pos)), o)
    return out


def answer_subset(y, y0, gen, pmax=0.5, block=16, mode="block", gt=None):
    """Per sample, reset part of the answer y to y0, a fraction p ~ U(0, pmax) of it.

    mode "block" (default): p of the block x block tiles of y, chosen at random.
    mode "road" (needs gt [B,1,H,W], road = gt > 0.5): p of the GT road, in whole pieces. The road skeleton
    (at 1/4 resolution, 4x4 max-pooled road) is cut at its junction pixels (>= 3 skeleton neighbours) into
    pieces; pieces are taken in random order, skipping any that would push the taken skeleton length over
    p * total, and every pooled road pixel whose nearest skeleton pixel is in a taken piece is reset (so a
    piece comes with its road width). Only pixels in 4x4 blocks containing road are touched; a tile without
    road is left alone. Draws: one rand(B) for p, then one randperm per sample with a skeleton."""
    if mode not in ANSWER_MODES:
        raise ValueError(f"answer_subset mode must be one of {ANSWER_MODES}, got {mode!r}")
    b, _, h, w = y.shape
    if mode == "road":
        if gt is None:
            raise ValueError("answer_subset mode 'road' needs gt")
        p = torch.rand(b, generator=gen) * pmax
        pick = torch.stack([_road_pieces(gt[i, 0] > 0.5, float(p[i]), gen) for i in range(b)])[:, None]
        return torch.where(pick.to(y.device), y0, y)
    nh, nw = -(-h // block), -(-w // block)
    p = torch.rand(b, 1, 1, 1, generator=gen) * pmax
    pick = torch.rand(b, 1, nh, nw, generator=gen) < p
    pick = pick.repeat_interleave(block, -2).repeat_interleave(block, -1)[..., :h, :w].to(y.device)
    return torch.where(pick, y0, y)


ANSWER_MODES = ("block", "road")
ROAD_SCALE = 4


def _road_pieces(road, frac, gen):
    """road [H, W] bool tensor -> CPU bool [H, W]: the road pieces chosen by answer_subset mode "road"."""
    h, w = road.shape
    out = np.zeros((h, w), bool)
    pooled = road.cpu().numpy().reshape(h // ROAD_SCALE, ROAD_SCALE, w // ROAD_SCALE, ROAD_SCALE).any((1, 3))
    skel = skeletonize(pooled)
    if not skel.any():
        return torch.from_numpy(out)
    nbrs = ndimage.convolve(skel.astype(np.int8), np.ones((3, 3), np.int8), mode="constant") - 1
    pieces, n = ndimage.label(skel & (nbrs < 3), np.ones((3, 3), int))
    sizes = np.bincount(pieces.ravel(), minlength=n + 1)
    budget, taken, used = frac * skel.sum(), [], 0
    for k in torch.randperm(n, generator=gen).tolist():
        if used + sizes[k + 1] <= budget:
            used += sizes[k + 1]
            taken.append(k + 1)
    if not taken:
        return torch.from_numpy(out)
    _, (iy, ix) = ndimage.distance_transform_edt(~skel, return_indices=True)
    sel = pooled & np.isin(pieces[iy, ix], taken)
    return torch.from_numpy(sel.repeat(ROAD_SCALE, 0).repeat(ROAD_SCALE, 1))


def noise_state(state, gen, p, sigma):
    """Recurrent-state noise (Anil et al. 2022): per sample with prob p, state + sigma * std(state) * N(0, 1),
    std over that sample's whole [n, d] state (detached). Draws rand(B) then randn(state.shape) from `gen`
    whatever p is, so the stream position does not depend on which samples were chosen."""
    pick = torch.rand(state.shape[0], generator=gen) < p
    eps = torch.randn(state.shape, generator=gen)
    scale = sigma * state.detach().flatten(1).std(1)
    noise = eps.to(state.device, state.dtype) * scale.view(-1, 1, 1)
    return torch.where(pick.to(state.device).view(-1, 1, 1), state + noise, state)


_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])


def _sobel_mag(x):
    kx = _SOBEL_X.to(x.device, x.dtype).view(1, 1, 3, 3)
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    gx, gy = F.conv2d(xp, kx), F.conv2d(xp, kx.transpose(-1, -2))
    return torch.sqrt(gx * gx + gy * gy + 1e-6)  # eps: finite gradient where both are 0


def edge_loss(logits, gt, valid):
    """Masked mean L1 between Sobel magnitudes of 3x3 avg-pooled sigmoid(logits) and gt."""
    v = valid.float()
    p = F.avg_pool2d(torch.sigmoid(logits.float()) * v, 3, 1, 1)
    g = F.avg_pool2d(gt * v, 3, 1, 1)
    diff = (_sobel_mag(p) - _sobel_mag(g)).abs()
    return (diff * v).sum() / v.sum().clamp(min=1)


def skel_recall_loss(logits, gt, valid, iters):
    """1 - sum(p * S) / max(sum S, 1), S = soft skeleton of the 2x avg-pooled GT (skeleton recall)."""
    v = valid.float()
    p = F.avg_pool2d(torch.sigmoid(logits.float()) * v, 2)
    s = _soft_skel(F.avg_pool2d(gt * v, 2), iters)
    return 1 - (p * s).sum() / s.sum().clamp(min=1)


# Dihedral group D4 of the square, on the last two dims (H, W). Ids 0-2 are exactly FLIPS, so
# dihedral(x, t) == flip(x, t) for t in FLIPS. Rotations are counter-clockwise as the image is displayed
# (row 0 on top), i.e. torch.rot90(x, k, (-2, -1)); the other elements are the matrix transforms below.
#   0 identity   1 hflip   2 vflip   3 rot90 ccw   4 rot180   5 rot270 ccw (= 90 cw)
#   6 transpose (x[..., i, j] -> out[..., j, i])   7 anti-transpose (reflection in the anti-diagonal)
DIHEDRAL = tuple(range(8))
_INVERSE = {3: 5, 5: 3}  # every other element (identity, flips, rot180, both transposes) is an involution


def dihedral_inverse(t):
    """The id u with dihedral(dihedral(x, t), u) == x."""
    if t not in DIHEDRAL:
        raise ValueError(f"dihedral t must be one of {DIHEDRAL}, got {t!r}")
    return _INVERSE.get(t, t)


def dihedral(x, t):
    """Apply element t in DIHEDRAL to the last two dims of x (rotations/transposes swap H and W)."""
    if t not in DIHEDRAL:
        raise ValueError(f"dihedral t must be one of {DIHEDRAL}, got {t!r}")
    if t in FLIPS:
        return flip(x, t)
    if t in (3, 4, 5):
        return torch.rot90(x, t - 2, (-2, -1))
    if t == 6:
        return x.transpose(-1, -2)
    return x.flip(-1, -2).transpose(-1, -2)  # 7: out[i, j] = x[H-1-j, W-1-i]


def flip(x, t):
    """t in FLIPS: 0 none, 1 hflip, 2 vflip, on the last two dims. Its own inverse."""
    if t not in FLIPS:
        raise ValueError(f"flip t must be one of {FLIPS}, got {t!r}")
    return x if t == 0 else x.flip(-1 if t == 1 else -2)


def mask_tokens(f, gen, p=0.5, frac=(0.0, 0.3), block=(1, 8)):
    """Per sample with prob p, zero square blocks (side `block` tokens) of the feature grid f [B,C,h,w]
    until they cover a fraction r ~ U(frac) of it (never more than r)."""
    b, _, h, w = f.shape
    keep = torch.ones(b, 1, h, w, dtype=f.dtype)
    for i in range(b):
        if _rand(gen) >= p:
            continue
        target = (frac[0] + _rand(gen) * (frac[1] - frac[0])) * h * w
        m = torch.zeros(h, w, dtype=torch.bool)
        for _ in range(64):
            side = _randint(gen, block[0], min(block[1], h, w))
            cy, cx = _randint(gen, 0, h - side), _randint(gen, 0, w - side)
            cand = m.clone()
            cand[cy:cy + side, cx:cx + side] = True
            if cand.sum() > target:
                continue
            m = cand
        keep[i, 0][m] = 0
    return f * keep.to(f.device)
