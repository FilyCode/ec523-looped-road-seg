"""Road blanking (wave 5b, owner 2026-11-11): show the refiner more training items without road.

Both options are read by train.fit and are absent by default (absent = training bit for bit as before).

config["empty_sampler"] = {"share": s}: EmptySampler replaces the shuffled order. Each epoch draws
len(dataset) indices with replacement, a GT-empty tile (no label-3 pixel, losses.targets / staff metrics)
with total probability s, a tile with road with 1 - s, uniformly within each group. Steps per epoch are
unchanged. The draws come from a generator seeded by (seed, epoch), not from fit's `gen`, and `gen` makes
exactly the draws it makes under shuffle=True (EmptySampler iterates a RandomSampler on it alongside).

config["blank"] = {"mode": "mosaic", "p", "types", "cell"} (needs enrich; TileSet): with probability p a
training item is a 2 x 2 mosaic of cell-px windows (2 * cell = tile side; window offsets multiples of 16 px,
the encoder's token stride) cut from training tiles of the item's own fold, so the fold head that gives y0
never saw a donor. Built from RGB and labels before the enrich chain, so colour/d4 enrich, the encoder
features, the rgb_readout channels, the aux targets and y0 (oof_y0 on the encoded composite) all follow it.
types = [E, F, M] probabilities of the mosaic kind:
  E  four road-free windows (a GT-empty item);
  F  three road-free windows and one faint-road window (FAINT[0]..FAINT[1] road px) in a random cell;
  M  four windows at random offsets of random tiles (seams on road tiles too, so a seam is no tell).
A road-free / faint cell picks its donor uniformly among the fold's tiles having such a window, then the
window uniformly among that donor's. Draws come from random.Random(seed:epoch:i:blank), not gen or sig_gen.
"""
import random

import numpy as np
import torch
from PIL import Image

ROAD = 3  # label of road pixels (losses.targets; staff metrics: valid = label != 0, road = label == 3)
BLOCK = 16  # px per token of the active encoder (pixel offsets of mosaic windows are multiples of it)
FAINT = (200, 3000)  # road px of a faint-road window (mosaic kind F), both ends included
KINDS = ("plain", "E", "F", "M")  # the item kind code TileSet returns with config blank: index in KINDS
MODES = ("mosaic",)


def check(config):
    """ValueError on a bad config empty_sampler or blank value (sub-key names are checked by
    train.check_signals) or on a combination these options cannot honour."""
    es, bl = config.get("empty_sampler"), config.get("blank")
    if config.get("copies") is not None and (es is not None or bl is not None):
        raise ValueError("config empty_sampler / blank cannot be combined with copies: copies makes n items "
                         "per tile, the sampler weights and the mosaic item kind are per tile")
    if es is not None:
        s = es["share"]
        if isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 < s < 1:
            raise ValueError(f"config empty_sampler share (target share of GT-empty items) must be a number "
                             f"with 0 < share < 1, got {s!r}")
    if bl is None:
        return
    if config.get("enrich") is None:
        raise ValueError("config blank needs config enrich: the mosaic is built from RGB tiles before "
                         "encoding, the cached-feature path has no RGB to compose")
    if bl["mode"] not in MODES:
        raise ValueError(f"config blank mode must be one of {MODES}, got {bl['mode']!r}")
    p = bl["p"]
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ValueError(f"config blank p (probability an item is a mosaic) must be in [0, 1], got {p!r}")
    ty = bl["types"]
    if (not isinstance(ty, list) or len(ty) != 3
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 for v in ty)
            or abs(sum(ty) - 1) > 1e-9):
        raise ValueError(f"config blank types must be a list of 3 probabilities >= 0 (kinds E, F, M) summing "
                         f"to 1, got {ty!r}")
    c = bl["cell"]
    if isinstance(c, bool) or not isinstance(c, int) or c <= 0 or c % BLOCK:
        raise ValueError(f"config blank cell must be a positive int multiple of {BLOCK} px (token-aligned "
                         f"windows), got {c!r}")


def road_blocks(tiles):
    """uint16 [N, H / BLOCK, W / BLOCK]: road px (label ROAD) per BLOCK x BLOCK block of each tile's mask,
    one mask decode per tile. ValueError if a side is not a multiple of BLOCK or the tiles differ in size."""
    out = []
    for t in tiles:
        with Image.open(t.mask) as im:
            lab = np.asarray(im)
        h, w = lab.shape
        if h % BLOCK or w % BLOCK or (out and out[0].shape != (h // BLOCK, w // BLOCK)):
            raise ValueError(f"mask {t.mask} is {h}x{w}: road_blocks needs every mask the same size, each "
                             f"side a multiple of {BLOCK}")
        out.append((lab == ROAD).reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).sum((1, 3)).astype(np.uint16))
    return np.stack(out)


def gt_empty(blocks):
    """bool [N]: tile n has no road pixel (from road_blocks)."""
    return blocks.reshape(len(blocks), -1).sum(1) == 0


def window_road(blocks, cell):
    """int64 [N, P, P], P = G - cell / BLOCK + 1: road px in the cell x cell window at pixel offset
    (BLOCK * y, BLOCK * x) of each tile, from road_blocks [N, G, G]."""
    c = cell // BLOCK
    s = np.zeros((blocks.shape[0], blocks.shape[1] + 1, blocks.shape[2] + 1), np.int64)
    s[:, 1:, 1:] = blocks.astype(np.int64).cumsum(1).cumsum(2)
    return s[:, c:, c:] - s[:, :-c, c:] - s[:, c:, :-c] + s[:, :-c, :-c]


class EmptySampler(torch.utils.data.Sampler):
    """config empty_sampler (module docstring). `empty` bool [len(dataset)] (gt_empty); `dataset.epoch` is
    read at each __iter__ (TileSet; fit advances it), so a resumed run redraws the same epochs."""

    def __init__(self, dataset, empty, share, seed, gen):
        empty = torch.as_tensor(np.asarray(empty), dtype=torch.bool)
        n_empty = int(empty.sum())
        if len(empty) != len(dataset) or n_empty in (0, len(empty)):
            raise ValueError(f"empty_sampler needs one flag per item ({len(empty)} flags, {len(dataset)} "
                             f"items) and both GT-empty and road tiles ({n_empty} GT-empty)")
        self.dataset, self.seed = dataset, seed
        self.inner = torch.utils.data.RandomSampler(dataset, generator=gen)  # gen's draws as shuffle=True
        self.weights = torch.where(empty, share / n_empty, (1 - share) / (len(empty) - n_empty)).double()

    def __len__(self):
        return len(self.inner)

    def __iter__(self):
        g = torch.Generator().manual_seed(
            random.Random(f"{self.seed}:{self.dataset.epoch}:empty_sampler").getrandbits(63))
        idx = torch.multinomial(self.weights, len(self.inner), replacement=True, generator=g).tolist()
        for k, _ in enumerate(self.inner):  # runs the inner sampler to exhaustion, as the loader would
            yield idx[k]


class Mosaic:
    """config blank mode "mosaic" over the training tiles (module docstring). `blocks` from road_blocks of
    the TileSet's tiles, `folds` their folds (data.fold_of). Donors are only these tiles, of the item's fold.
    ValueError if 2 * cell is not the tile side or a fold lacks the donors a kind with nonzero probability
    needs."""

    def __init__(self, cfg, blocks, folds):
        self.p, self.types, self.cell = float(cfg["p"]), list(cfg["types"]), int(cfg["cell"])
        side = blocks.shape[1] * BLOCK
        if blocks.shape[1] != blocks.shape[2] or 2 * self.cell != side:
            raise ValueError(f"config blank cell {self.cell}: a 2 x 2 mosaic needs 2 * cell = the tile side, "
                             f"tiles are {side}x{blocks.shape[2] * BLOCK} px")
        win = window_road(blocks, self.cell)
        self.free, self.faint = win == 0, (win >= FAINT[0]) & (win <= FAINT[1])
        folds = np.asarray(folds)
        self.pool = {}  # (fold, kind) -> donor tile indices
        for k in np.unique(folds):
            in_k = folds == k
            self.pool[int(k), "E"] = np.flatnonzero(in_k & self.free.any((1, 2)))
            self.pool[int(k), "F"] = np.flatnonzero(in_k & self.faint.any((1, 2)))
            self.pool[int(k), "M"] = np.flatnonzero(in_k)
            need = {"E": self.types[0] + self.types[1], "F": self.types[1]}
            for kind, prob in need.items():
                if self.p > 0 and prob > 0 and len(self.pool[int(k), kind]) == 0:
                    raise ValueError(f"config blank: fold {int(k)} has no training tile with a "
                                     f"{'road-free' if kind == 'E' else 'faint-road'} {self.cell}-px window, "
                                     f"which mosaic kind {kind} draws its donors from")

    def kind(self, rng):
        """Item kind code (index in KINDS): 0 (plain tile) with prob 1 - p, else E/F/M by types."""
        if rng.random() >= self.p:
            return 0
        return rng.choices((1, 2, 3), weights=self.types)[0]

    def _window(self, rng, fold, sel):
        """(donor index, y px, x px) of a window: sel "E" road-free, "F" faint-road, "M" any."""
        j = int(rng.choice(self.pool[fold, sel]))
        ok = {"E": self.free, "F": self.faint}.get(sel)
        n = self.free.shape[1]
        w = rng.randrange(n * n) if ok is None else int(rng.choice(np.flatnonzero(ok[j])))
        y, x = divmod(w, n)
        return j, y * BLOCK, x * BLOCK

    def windows(self, kind, rng, fold):
        """The four (donor, y, x) windows of a kind-`kind` mosaic of fold `fold`, cells in row-major order."""
        if kind == 3:
            return [self._window(rng, fold, "M") for _ in range(4)]
        faint = rng.randrange(4) if kind == 2 else -1
        return [self._window(rng, fold, "F" if q == faint else "E") for q in range(4)]

    def compose(self, kind, rng, fold, load):
        """(rgb float32 [3, 2c, 2c], labels uint8 [2c, 2c]) of a kind-`kind` mosaic, `load(j)` giving donor
        j's (rgb [3, H, W], labels [H, W]) as data.load_tile does."""
        c, side = self.cell, 2 * self.cell
        rgb, labels = np.zeros((3, side, side), np.float32), np.zeros((side, side), np.uint8)
        for q, (j, y, x) in enumerate(self.windows(kind, rng, fold)):
            r, lab = load(j)
            oy, ox = q // 2 * c, q % 2 * c
            rgb[:, oy:oy + c, ox:ox + c] = r[:, y:y + c, x:x + c]
            labels[oy:oy + c, ox:ox + c] = lab[y:y + c, x:x + c]
        return rgb, labels
