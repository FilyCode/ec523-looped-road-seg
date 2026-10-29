"""Training-only auxiliary heads for the v2 screen: road orientation and 8-neighbour connectivity.

Targets are computed on the CPU from the full-resolution label mask at 1/4 resolution (1024 -> 256), the
resolution of the heads: each head maps the grid tokens of the step-t state [B, n, d] through
Linear(d, C * 16) + PixelShuffle(4) to [B, C, 4h, 4w] (h, w: the token grid; stride-16 tokens give 1/4).

- orientation: max-pool 4, skeletonize, then the local tangent of the skeleton from the 5x5 second-moment
  (structure) tensor of the skeleton pixels around each skeleton pixel. The angle is measured
  counter-clockwise from the +x axis with y pointing up (a road running up-right is 45 deg), in [0, 180),
  binned into `bins` bins of 180 / bins deg (bin 0 = [0, 10) for 18 bins). Pixels on a 1-px (3x3) dilation
  of the skeleton take the bin of their nearest skeleton pixel; every other pixel is -1 (ignored). An
  isolated skeleton pixel has no tangent and is -1.
- connectivity (CoANet): plane k is 1 where the pixel and its neighbour in direction DIRS[k] are both road
  (max-pooled 4). `conn_valid` masks pairs where either pixel lies off the tile or in an ignore region.

- direction (optional, `dir_w`): the 2-channel field (cos 2t, sin 2t), t the tangent angle of the orientation
  target, regressed with a masked L1 on the orientation target's valid pixels (direction_target).

The heads are not part of the model: train.fit optimises them as a second AdamW param group and keeps them in
resume.pt only.
"""
import numpy as np
import torch
from scipy import ndimage
from skimage.morphology import skeletonize
from torch import nn
from torch.nn import functional as F

from roadseg.losses import masked_bce

SCALE = 4
ROAD, IGNORE = 3, 0  # label values (roadseg.losses.targets)
# (dy, dx) with y pointing down: E, SE, S, SW, W, NW, N, NE
DIRS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))


def _pool(mask, how):
    h, w = mask.shape
    if h % SCALE or w % SCALE:
        raise ValueError(f"mask shape {mask.shape} is not a multiple of {SCALE}")
    blocks = np.asarray(mask, bool).reshape(h // SCALE, SCALE, w // SCALE, SCALE)
    return blocks.any((1, 3)) if how == "any" else blocks.all((1, 3))


_R = np.arange(-2, 3, dtype=np.float64)
_DY, _DX = np.meshgrid(_R, _R, indexing="ij")


def _tangent_deg(skel):
    """Angle in [0, 180) of the principal axis of the skeleton pixels in each 5x5 window; NaN if none."""
    s = skel.astype(np.float64)

    def win(k):
        return ndimage.correlate(s, k, mode="constant", cval=0.0)

    n = win(np.ones((5, 5)))
    with np.errstate(invalid="ignore", divide="ignore"):
        mx, my = win(_DX) / n, win(_DY) / n
        cxx, cyy = win(_DX * _DX) / n - mx * mx, win(_DY * _DY) / n - my * my
        cxy = win(_DX * _DY) / n - mx * my
    deg = np.degrees(0.5 * np.arctan2(-2 * cxy, cxx - cyy)) % 180.0  # -cxy: y up
    deg[deg >= 180.0 - 1e-6] = 0.0
    deg[~(cxx + cyy > 1e-9)] = np.nan  # a lone pixel has no tangent
    return deg


def _tangent_field(mask):
    """mask [H, W] bool (road) -> (deg float [H/4, W/4], near bool [H/4, W/4]): on `near` (the 3x3 dilation of
    the skeleton pixels that have a tangent) deg is the tangent angle of the nearest such skeleton pixel."""
    skel = skeletonize(_pool(mask, "any"))
    deg = _tangent_deg(skel)
    known = skel & ~np.isnan(deg)
    if not known.any():
        return np.zeros(skel.shape), known
    near = ndimage.binary_dilation(known, np.ones((3, 3), bool))
    _, (iy, ix) = ndimage.distance_transform_edt(~known, return_indices=True)
    return np.nan_to_num(deg)[iy, ix], near


def orientation_target(mask, bins=18):
    """mask [H, W] bool (road) -> int16 [H/4, W/4]: orientation bin, -1 off the dilated skeleton."""
    deg, near = _tangent_field(mask)
    out = np.full(near.shape, -1, np.int16)
    out[near] = np.minimum((deg[near] / (180.0 / bins)).astype(np.int64), bins - 1)
    return out


def direction_target(mask):
    """mask [H, W] bool (road) -> (vec float32 [2, H/4, W/4], valid bool [H/4, W/4]). On the valid pixels (the
    same set as the orientation target) vec = (cos 2t, sin 2t) for the tangent angle t of the orientation
    target (counter-clockwise from +x, y up). Doubling the angle makes t and t + 180 deg (a road traced in
    the opposite direction) the same vector; vec is 0 off the valid pixels."""
    deg, near = _tangent_field(mask)
    ang = np.radians(2.0 * deg)
    vec = np.stack([np.cos(ang), np.sin(ang)]) * near
    return torch.from_numpy(vec.astype(np.float32)), torch.from_numpy(near)


def _pairs(m):
    """[8, h, w] bool: m at the pixel and at its neighbour in each direction (off-tile counts as False)."""
    h, w = m.shape
    p = np.pad(m, 1)
    return np.stack([m & p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy, dx in DIRS])


def connectivity_target(mask):
    """mask [H, W] bool (road) -> uint8 [8, H/4, W/4] (planes in DIRS order)."""
    return _pairs(_pool(mask, "any")).astype(np.uint8)


def targets_from_labels(labels, bins=18, direction=False):
    """One label map [H, W] (uint8, ROAD = 3, IGNORE = 0) -> dict of CPU tensors at 1/4 resolution:
    orient int16 [h, w], conn uint8 [8, h, w], conn_valid bool [8, h, w]; with `direction` also
    dir float32 [2, h, w] and dir_valid bool [h, w] (direction_target)."""
    lab = np.asarray(labels)
    road = lab == ROAD
    out = {"orient": torch.from_numpy(orientation_target(road, bins)),
           "conn": torch.from_numpy(connectivity_target(road)),
           "conn_valid": torch.from_numpy(_pairs(_pool(lab != IGNORE, "all")))}
    if direction:
        out["dir"], out["dir_valid"] = direction_target(road)
    return out


def batch_targets(labels, bins=18, direction=False):
    """labels [B, H, W] (tensor or array) -> targets_from_labels per sample, stacked (CPU)."""
    lab = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    per = [targets_from_labels(x, bins, direction) for x in lab]
    return {k: torch.stack([p[k] for p in per]) for k in per[0]}


class AuxHeads(nn.Module):
    def __init__(self, d, bins=18, conn=True, direction=False):
        super().__init__()
        self.bins = bins
        self.orient = nn.Linear(d, bins * SCALE * SCALE)
        self.conn = nn.Linear(d, len(DIRS) * SCALE * SCALE) if conn else None
        self.direction = nn.Linear(d, 2 * SCALE * SCALE) if direction else None  # built last: v1 init draws
        self.shuffle = nn.PixelShuffle(SCALE)

    def _decode(self, lin, z_grid, hw):
        x = lin(z_grid)  # [B, n, C * 16]
        return self.shuffle(x.transpose(1, 2).reshape(x.shape[0], -1, *hw))

    def orient_logits(self, z_grid, hw):
        return self._decode(self.orient, z_grid, hw)

    def conn_logits(self, z_grid, hw):
        if self.conn is None:
            raise ValueError("AuxHeads built with conn=False")
        return self._decode(self.conn, z_grid, hw)

    def dir_logits(self, z_grid, hw):
        """Direction field [B, 2, 4h, 4w] (regressed to (cos 2t, sin 2t), see direction_target)."""
        if self.direction is None:
            raise ValueError("AuxHeads built with direction=False")
        return self._decode(self.direction, z_grid, hw)

    def forward(self, z_grid, hw):
        """z_grid [B, n = h*w, d] -> (orientation logits [B, bins, 4h, 4w], connectivity logits
        [B, 8, 4h, 4w], or None with conn=False)."""
        conn = self.conn_logits(z_grid, hw) if self.conn is not None else None
        return self.orient_logits(z_grid, hw), conn


def aux_loss(heads, z_grid, hw, targets, orient_w, conn_w, dir_w=0):
    """orient_w * CE(orientation, ignore -1) + conn_w * masked BCE(connectivity) + dir_w * L1(direction
    field, valid pixels only, mean over valid pixels and the 2 channels). A head with weight 0 is not
    evaluated. Every term is 0 (finite, zero gradient) when the batch has no labelled pixel (a tile
    without road has no orientation label)."""
    total = z_grid.new_zeros(())
    if orient_w:
        t = targets["orient"].long()
        logits = heads.orient_logits(z_grid, hw).float()
        ce = F.cross_entropy(logits, t, ignore_index=-1, reduction="sum") / (t >= 0).sum().clamp(min=1)
        total = total + float(orient_w) * ce
    if conn_w:
        logits = heads.conn_logits(z_grid, hw)
        total = total + float(conn_w) * masked_bce(logits, targets["conn"].float(), targets["conn_valid"])
    if dir_w:
        v = targets["dir_valid"][:, None].float()
        err = (heads.dir_logits(z_grid, hw).float() - targets["dir"]).abs()
        total = total + float(dir_w) * (err * v).sum() / (2 * v.sum().clamp(min=1))
    return total
