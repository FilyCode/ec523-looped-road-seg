#!/usr/bin/env python3
"""Materialise the out-of-fold first guess y0 for a split, as a pred_k0/masks tree (KL-018, KL-005).

The Train first guess is never written to disk: `roadseg/train.py` computes it on the fly from the fold
heads while training. So the Train-rural "empty first guess" rate in KL-018 came from a review seat doing
that by hand, while the dev rate comes from `scripts/empty_first_guess.py`. The two sides are therefore
not from the same code, which is why the row calls their ratio an upper estimate. This script writes the
missing side in the layout `empty_first_guess.py` already reads, so one committed script scores both.

Per tile: read the cached features (the same cache training reads, checked by cache key and image hash),
pick the head of the fold the tile is NOT in -- `data.fold_of(tile, scheme)` -- run H0, threshold at 0.5.

Masks are the RAW `prob >= 0.5`, matching what the staff runner writes: it does not mask by valid, and
`strata.empty_first_guess` reads that raw mask, so masking here would make the two sides disagree by
convention rather than by content (found via scripts/encoder_probe.py on rural/3479).

`--scheme` picks the fold definition. `id64` is what every run so far trained on and what the KL-018
number must be recounted under; `region_v1` is the spatial replacement (KL-005), whose heads exist as
`h0_region_v1_fold{0,1}`. Running both says how much of the Train/dev gap is the non-spatial fold rule.

Usage: oof_first_guess.py --manifest splits/manifests/train.json --out DIR [--scheme id64] [--limit N]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, write_json  # staff

from roadseg import active_encoder as ae  # noqa: E402
from roadseg import cache, data, paths  # noqa: E402
from roadseg.encoders import dinov2  # noqa: E402
from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
TILE = 1024


def load_fold_heads(scheme, device):
    """The two out-of-fold H0 heads for `scheme` (data.FOLD_HEADS gives the file prefix)."""
    prefix = data.FOLD_HEADS[scheme]
    heads = []
    for k in (0, 1):
        sd = load_file(str(ae.h0_file(f"{prefix}{k}")))
        head = dinov2.H0Head(ae.CHANNELS)
        head.load_state_dict({n[5:] if n.startswith("head.") else n: v for n, v in sd.items()}, strict=True)
        heads.append(head.to(device).eval().requires_grad_(False))
    return heads


def tile_for(row, split):
    """A data.Tile good enough for fold_of and the cache path: domain, name, and the split directory.

    `split` is the cache's split folder, which is the manifest stem ("train"/"dev"/"holdout"), not the
    dataset's capitalised folder; the manifest rows do not carry it.
    """
    return data.Tile(split=split, domain=row["domain"], name=Path(row["image"]).name,
                     image=Path(row["image"]), mask=Path(row["label"]), image_sha256="", mask_sha256="")


def run(manifest, out_dir, scheme, device, limit=None):
    t0 = time.time()
    manifest = Path(manifest)
    split = manifest.stem                       # the cache's split folder: train / dev / holdout
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    heads = load_fold_heads(scheme, device)
    key = ae.cache_key()
    out_dir = Path(out_dir)
    masks = out_dir / "pred_k0" / "masks"

    per_fold = [0, 0]
    empty = 0
    for row in rows:
        tile = tile_for(row, split)
        fold = data.fold_of(tile, scheme)
        # out-of-fold: the head that did NOT see this tile
        head = heads[1 - fold]
        per_fold[fold] += 1
        f = cache.read(cache.path_for(paths.TEAM / "features", key, tile),
                       key, data.sha256(row["image"]))
        with torch.no_grad():
            logits = dinov2.h0_logits(head, f[None].float().to(device), (TILE, TILE))
            prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
        pred = prob >= 0.5                      # raw threshold, like the staff runner
        empty += int(not pred.any())
        p = masks / f"{row['id']}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pred.astype(np.uint8) * 255).save(p)

    res = {**git_state(), "manifest": str(manifest), "split": split,
           "out_dir": str(out_dir), "scheme": scheme,
           "fold_heads": [str(ae.h0_file(f"{data.FOLD_HEADS[scheme]}{k}")) for k in (0, 1)],
           "encoder": ae.NAME, "cache_key": {"encoder": key.encoder, "preprocess": key.preprocess,
                                             "weights_sha256": key.weights_sha256},
           "n_tiles": len(rows), "tiles_per_fold": per_fold, "empty_first_guess": empty,
           "device": device, "seconds": round(time.time() - t0, 1),
           "limitation": "out-of-fold y0 under this fold scheme only; id64 is not spatial (KL-005), so "
                         "its first guess sees abutting tiles and is optimistic."}
    write_json(out_dir / "oof_first_guess.json", res)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="gets pred_k0/masks/<id>.png + a run record")
    p.add_argument("--scheme", default="id64", choices=data.FOLD_SCHEMES)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)
    res = run(a.manifest, a.out, a.scheme, a.device, a.limit)
    print(f"scheme {res['scheme']}  tiles {res['n_tiles']} (fold0 {res['tiles_per_fold'][0]}, "
          f"fold1 {res['tiles_per_fold'][1]})  empty first guess {res['empty_first_guess']}"
          f"  -> {res['out_dir']}")
    return res


if __name__ == "__main__":
    main()
