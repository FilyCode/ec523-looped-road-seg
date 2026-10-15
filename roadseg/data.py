"""Tile listing, the committed split file, staff-format manifests, tile loading."""
import csv
import hashlib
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


def fold_of(tile):
    """Two folds of Train for out-of-fold y0. Blocks of 64 consecutive ids (adjacency unverified)."""
    return int(Path(tile.name).stem) // 64 % 2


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
