"""Tile listing, the committed split file, staff-format manifests, tile loading."""
import csv
import functools
import hashlib
import itertools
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
# Fold schemes for out-of-fold y0. "id64": Train in blocks of 64 consecutive ids (not spatial: abutting tiles
# straddle the folds, KL-005). "region_v1": Train, whole connected components of the abutment graph per fold,
# written by scripts/abutment.py. "cv5_v1": all labelled tiles (train, dev, holdout) in 5 folds of whole
# components, written by scripts/cv_folds.py; its heads leave one or two folds out (cv_head_sets).
FOLD_SCHEMES = ("id64", "region_v1", "cv5_v1")
FOLD_FILES = {"region_v1": REPO / "splits" / "folds_region_v1.json",
              "cv5_v1": REPO / "splits" / "cv5_v1.json"}
FOLD_HEADS = {"id64": "fold", "region_v1": "region_v1_fold"}  # default fold-head file: ae.h0_file(prefix + k)
CV_FOLDS = {"cv5_v1": 5}  # cross-validation schemes: number of folds; heads tagged by cv_head_tag
# Inputs a fold file was built from: the sha256 it records under each key must match the file today.
FOLD_INPUTS = {"cv5_v1": {"split_sha256": REPO / "splits" / "roadseg_v1.csv",
                          "pairs_sha256": REPO / "splits" / "abutment_v1.json"}}


@functools.lru_cache(maxsize=None)
def region_fold_table(scheme):
    rec = json.loads(Path(FOLD_FILES[scheme]).read_text())
    if rec["scheme"] != scheme:
        raise ValueError(f"fold file {FOLD_FILES[scheme]} records scheme {rec['scheme']!r}, "
                         f"expected {scheme!r}")
    for field, path in FOLD_INPUTS.get(scheme, {}).items():
        if rec[field] != sha256(path):
            raise ValueError(f"fold file {FOLD_FILES[scheme]} records {field} {rec[field][:12]} but {path} "
                             f"has {sha256(path)[:12]}: the folds were built from other inputs; rebuild them")
    if scheme in CV_FOLDS:
        n = CV_FOLDS[scheme]
        bad = {t: k for t, k in rec["folds"].items() if k not in range(n)}
        if rec["k"] != n or bad:
            raise ValueError(f"fold file {FOLD_FILES[scheme]} (k {rec['k']}) has folds outside 0..{n - 1}: "
                             f"{dict(list(bad.items())[:3])}")
    return rec["folds"]


def fold_of(tile, scheme="id64"):
    """Fold of a tile under `scheme` (FOLD_SCHEMES): 0/1 for Train tiles under id64 (default: the id blocks of
    all runs before CV) and region_v1; 0..CV_FOLDS[scheme] - 1 for any labelled tile under a CV scheme."""
    if scheme == "id64":
        return int(Path(tile.name).stem) // 64 % 2
    if scheme not in FOLD_SCHEMES:
        raise ValueError(f"fold scheme {scheme!r} unknown; known {FOLD_SCHEMES}")
    folds = region_fold_table(scheme)
    if tile_id(tile) not in folds:
        raise ValueError(f"tile {tile_id(tile)} is not in fold file {FOLD_FILES[scheme]} (scheme {scheme})")
    return folds[tile_id(tile)]


def cv_head_sets(scheme):
    """Excluded-fold sets of the H0 heads of a CV scheme: one head per fold k trained without k, then one per
    fold pair {j, k} trained without both (5 + 10 for cv5_v1)."""
    n = CV_FOLDS[scheme]
    return [(k,) for k in range(n)] + list(itertools.combinations(range(n), 2))


def cv_head_tag(scheme, excluded):
    """Head file tag (ae.h0_file(tag)) of the head trained without the folds `excluded`: cv5_v1_x03."""
    return f"{scheme}_x{''.join(str(k) for k in sorted(excluded))}"


def y0_head_folds(scheme, cv_round):
    """Which head gives y0 to a training tile, by the tile's fold: fold -> excluded set (cv_head_sets).

    cv_round k (fold k scored): fold j != k -> (j, k), so the head saw neither the tile's fold nor the scored
    fold; fold k has no entry (its tiles must not be trained on; they are scored with head (k,)).
    cv_round "final" (all-data model): fold j -> (j,)."""
    n = CV_FOLDS[scheme]
    if cv_round == "final":
        return {j: (j,) for j in range(n)}
    if cv_round not in range(n) or isinstance(cv_round, bool):
        raise ValueError(f"cv_round {cv_round!r} is neither a fold 0..{n - 1} of {scheme} nor 'final'")
    return {j: tuple(sorted((j, cv_round))) for j in range(n) if j != cv_round}


def check_cv_head(meta, scheme, must_exclude, path):
    """ValueError unless a CV head file's safetensors metadata `meta` records fold_scheme `scheme` and
    excluded_folds covering `must_exclude` (the folds whose tiles it gives y0 to, plus the scored fold)."""
    if meta.get("fold_scheme") != scheme:
        raise ValueError(f"fold head {path} was trained on fold scheme {meta.get('fold_scheme')!r}, "
                         f"not {scheme!r}")
    if "excluded_folds" not in meta:
        raise ValueError(f"fold head {path} records no excluded_folds: nothing shows it never saw the folds "
                         f"{sorted(must_exclude)} it is used for")
    excluded = sorted(int(k) for k in meta["excluded_folds"].split(","))
    if not set(must_exclude) <= set(excluded):
        raise ValueError(f"fold head {path} records excluded folds {excluded} but must exclude "
                         f"{sorted(must_exclude)} (the tiles' fold and the scored fold): it trained on one")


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
