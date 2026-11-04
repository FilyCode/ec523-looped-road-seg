"""Tile listing, the committed split file, staff-format manifests, tile loading."""
import csv
import functools
import hashlib
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PIL import Image

FIELDS = ("split", "domain", "name", "image", "mask", "image_sha256", "mask_sha256")


@dataclass(frozen=True)
class Tile:
    split: str
    domain: str
    name: str
    image: Path
    mask: Path
    image_sha256: str
    mask_sha256: str


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tile_id(tile):
    return f"{tile.domain}/{Path(tile.name).stem}"


REPO = Path(__file__).resolve().parents[1]
# Fold schemes of Train for out-of-fold y0. "id64": blocks of 64 consecutive ids (not spatial: abutting tiles
# straddle the folds, KL-005). "region_v1": whole connected components of the abutment graph per fold,
# written by scripts/abutment.py.
FOLD_SCHEMES = ("id64", "region_v1")
FOLD_FILES = {"region_v1": REPO / "splits" / "folds_region_v1.json"}
FOLD_HEADS = {"id64": "fold", "region_v1": "region_v1_fold"}  # default fold-head file: ae.h0_file(prefix + k)


@functools.lru_cache(maxsize=None)
def region_fold_table(scheme):
    rec = json.loads(Path(FOLD_FILES[scheme]).read_text())
    if rec["scheme"] != scheme:
        raise ValueError(f"fold file {FOLD_FILES[scheme]} records scheme {rec['scheme']!r}, "
                         f"expected {scheme!r}")
    return rec["folds"]


def fold_of(tile, scheme="id64"):
    """Fold (0/1) of a Train tile under `scheme` (FOLD_SCHEMES); default: the id blocks of all runs so far."""
    if scheme == "id64":
        return int(Path(tile.name).stem) // 64 % 2
    if scheme not in FOLD_SCHEMES:
        raise ValueError(f"fold scheme {scheme!r} unknown; known {FOLD_SCHEMES}")
    folds = region_fold_table(scheme)
    if tile_id(tile) not in folds:
        raise ValueError(f"tile {tile_id(tile)} is not in fold file {FOLD_FILES[scheme]} (scheme {scheme})")
    return folds[tile_id(tile)]


def scan(root):
    tiles = []
    for split_dir, split in (("Train", "train"), ("Val", "val")):
        for dom_dir in ("Urban", "Rural"):
            img_dir = Path(root) / split_dir / dom_dir / "images_png"
            for img in sorted(img_dir.glob("*.png")):
                mask = img.parent.parent / "masks_png" / img.name
                if not mask.is_file():
                    raise ValueError(f"Missing mask for {img}")
                tiles.append(Tile(split, dom_dir.lower(), img.name, img, mask, sha256(img), sha256(mask)))
    return tiles


def probe_val_names(root):
    """Re-create the encoder probe's Val subset (scratch/probe/probe.py: subset("Val", 150, seed=1))."""
    rng = random.Random(1)
    out = set()
    for dom in ("Urban", "Rural"):
        names = sorted(p.name for p in (Path(root) / "Val" / dom / "images_png").iterdir())
        out |= {(dom.lower(), n) for n in rng.sample(names, 150)}
    return out


def assign_split(tiles, seed, forced_dev=frozenset()):
    out = []
    for dom in ("urban", "rural"):
        val = sorted((t for t in tiles if t.split == "val" and t.domain == dom), key=lambda t: t.name)
        random.Random(f"{seed}:{dom}").shuffle(val)
        val.sort(key=lambda t: (t.domain, t.name) not in forced_dev)   # stable: forced first, rest shuffled
        n_dev = round(2 * len(val) / 3)
        out += [replace(t, split="dev" if i < n_dev else "holdout") for i, t in enumerate(val)]
    out += [t for t in tiles if t.split == "train"]
    return sorted(out, key=lambda t: (t.split, t.domain, t.name))


def write_split(tiles, path):
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(FIELDS)
        for t in tiles:
            w.writerow([getattr(t, k) for k in FIELDS])


def read_split(path):
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [Tile(r["split"], r["domain"], r["name"], Path(r["image"]), Path(r["mask"]),
                 r["image_sha256"], r["mask_sha256"]) for r in rows]


def verify_split(tiles):
    for t in tiles:
        if sha256(t.image) != t.image_sha256 or sha256(t.mask) != t.mask_sha256:
            raise ValueError(f"sha256 mismatch for {t.image}")


def staff_manifest(tiles, split):
    return [{"id": tile_id(t), "domain": t.domain, "condition": "ordinary",
             "image": str(t.image), "label": str(t.mask)}
            for t in tiles if t.split == split]


def load_tile(tile):
    with Image.open(tile.image) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(tile.mask) as im:
        labels = np.asarray(im)
    return rgb.transpose(2, 0, 1).copy(), labels.astype(np.uint8)
