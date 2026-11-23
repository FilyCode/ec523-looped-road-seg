#!/usr/bin/env python3
"""H1 step B, the D038-lesson-clean refiner retrain's prerequisites (docs/H0_ENCODER_TASKS.md §2,
D038 lesson): two out-of-fold H0 heads on Train + the 86 dev-component-free holdout tiles
(scripts/count_val_components_without_dev.py), so a refiner trained on them gets an honest OOF first
guess at train time -- and a bundled (encoder + head) baseline file usable as the test-time K0 first
guess, built from the already-trained full head (scripts/train_h0_val_like.py), so train and eval y0
come from the same distribution this time (unlike D038/KL-132's mismatch).

Tags follow scripts/train_h0_mixfold.py's precedent: saved under NEW tags (`val_like_fold0/1`) via
ae.h0_file, never overwriting the production `fold0`/`fold1`/`mix` files other running jobs depend on
(D036). The bundled baseline goes to its own path, never ae.BASELINE_FILE.

Usage: train_h0_val_like_fold.py --full-head $TEAM/runs/h0_val_like_rrquiroz/head_val_like.safetensors
                                 --out-baseline $TEAM/runs/h0_val_like_rrquiroz/baseline_val_like.safetensors
"""
import argparse

import torch
from safetensors.torch import load_file, save_file

try:
    from scripts import _bootstrap
    from scripts.count_val_components_without_dev import run as count_val_components
except ImportError:
    import _bootstrap
    from count_val_components_without_dev import run as count_val_components

from roadseg import cache, data, paths, train_h0  # noqa: E402
from roadseg.encoder_select import active_encoder as ae  # noqa: E402
from roadseg.encoders import dinov2  # noqa: E402

_ = _bootstrap
TAG_PREFIX = "val_like_fold"


def load(tiles, key):
    """Duplicated from scripts/train_h0_val_like.py, same reason as every other train_h0_*.py script:
    these modules are qsub-only CLI entry points, not meant to be imported from each other."""
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def save_head(tag, h, metadata):
    tensors = {f"head.{n}": v.contiguous().cpu() for n, v in h.state_dict().items()}
    save_file(tensors, str(ae.h0_file(tag)), metadata=metadata)


def overall_a(s):
    return round(s["overall"]["quality"], 4)


def combined_tiles(csv_path, abutment_path):
    val_components = count_val_components(csv_path, abutment_path)
    extra_ids = set(val_components["holdout_only_tile_ids"])
    tiles = data.read_split(csv_path)
    train_tiles = [t for t in tiles if t.split == "train"]
    extra_tiles = [t for t in tiles if data.tile_id(t) in extra_ids]
    return train_tiles + extra_tiles


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--full-head", required=True, help="head_val_like.safetensors from train_h0_val_like.py")
    p.add_argument("--out-baseline", required=True)
    a = p.parse_args()
    csv_path, abutment_path = _bootstrap.REPO / "splits" / "roadseg_v1.csv", \
        _bootstrap.REPO / "splits" / "abutment_v1.json"

    key = ae.cache_key()
    combined = combined_tiles(csv_path, abutment_path)
    ftr, ltr, dtr = load(combined, key)
    folds = torch.tensor([data.fold_of(t) for t in combined])  # id64 scheme, any tile, not just Train
    print("FOLD_SIZES", [int((folds == k).sum()) for k in (0, 1)])

    heads = []
    for k in (0, 1):
        tag = f"{TAG_PREFIX}{k}"
        heads.append(train_h0.fit(ftr[folds == k], ltr[folds == k], seed=102 + k, tag=tag))
        save_head(tag, heads[k], {"fold_scheme": "id64"})
    doms = {k: [d for d, f in zip(dtr, folds.tolist(), strict=True) if f == k] for k in (0, 1)}
    oof = {k: train_h0.score(heads[1 - k], ftr[folds == k], ltr[folds == k], doms[k]) for k in (0, 1)}

    vit = ae.load_encoder("cpu")
    sd = load_file(a.full_head)
    full_head = dinov2.H0Head(ae.CHANNELS)
    full_head.load_state_dict({n[5:]: v for n, v in sd.items() if n.startswith("head.")}, strict=True)
    # Not dinov2.save_baseline: that hardcodes dinov2's own PREPROCESS string regardless of what's
    # passed in, wrong for a redirected encoder (e.g. side_v3l, patch 16 not 14). Built generically from
    # whichever module ae resolves to, mirroring active_encoder.save_baseline/side_v3l.save_baseline's
    # own tensor layout but with a caller-supplied path (D036: never ae.BASELINE_FILE).
    tensors = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in full_head.cpu().state_dict().items()})
    meta = {"vit_name": ae.VIT_NAME, "img_size": str(ae.IMG_SIZE), "patch": str(getattr(ae, "PATCH", 14)),
            "encoder_sha256": data.sha256(ae.ENCODER_FILE), "preprocess": ae.PREPROCESS,
            "source": "train_h0_val_like.py"}
    save_file(tensors, str(a.out_baseline), metadata=meta)

    files = {TAG_PREFIX + str(k): str(ae.h0_file(TAG_PREFIX + str(k))) for k in (0, 1)}
    print(f"H0_VAL_LIKE_FOLD_DONE oof_A={[overall_a(oof[k]) for k in (0, 1)]} files={files} "
          f"baseline={a.out_baseline}")


if __name__ == "__main__":
    main()
