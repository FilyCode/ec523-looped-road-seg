#!/usr/bin/env python3
"""W2: a better first-guess head H0 (spec W2, rule pinned in D036). One variant, one seed, on the real
cached Train/dev split for whichever encoder ROADSEG_ENCODER_MODULE selects (default DINOv2, D035/D046).

Variants: `base` (today's shipped recipe, measured first to fix the decision threshold), `mix` (clDice-mix
loss, already on record as a one-seed number with no spread -- KL-003), `bighead` (roadseg.encoders.dinov2.
H0HeadBig), `std` (roadseg.encoders.dinov2.H0HeadStd, H4: per-tile feature standardisation,
docs/H0_ENCODER_TASKS.md), `gridflip` (d4 feature-grid augmentation, the refiner's proven wave-3 lever,
never tried on H0), `oversample` (weight each Train tile by its KL-018 road-pixel band's empirical miss
rate, so the head sees low-road tiles -- the ones it misses most -- more often;
`$TEAM/runs/analysis_2026-10-29_rrquiroz_kl018/empty_first_guess.json` and the 2026-11-03 meeting notes
section 7).

Every head here is experiment-only: it is never passed to active_encoder.save_baseline / h0_file, which are
the shared production files scripts/train_h0.py writes and scripts/train_refiner.py reads.

Usage: train_h0_w2.py --variant {base,mix,bighead,std,gridflip,oversample} --seed 11 --out OUT.json
       [--device cuda]
"""
import argparse
import json
import time
from pathlib import Path

import torch

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import write_json  # staff

from roadseg import cache, data, paths, runlog, train_h0
from roadseg.encoder_select import active_encoder as ae
from roadseg.encoders.dinov2 import H0HeadBig, H0HeadStd

VARIANTS = ("base", "mix", "bighead", "std", "gridflip", "oversample")

# KL-018 road-pixel bands and their empirical miss rate (meeting notes 2026-11-03 section 7, same bands as
# `$TEAM/runs/analysis_2026-10-29_rrquiroz_kl018/empty_first_guess.json`'s road_px_per_tile percentiles).
# Oversampling weight = that band's miss rate, normalized to sum to n so the expected batch size is unchanged.
ROAD_PX_BANDS = ((0, 2_000, 0.696), (2_000, 8_000, 0.594), (8_000, 20_000, 0.442),
                (20_000, 50_000, 0.248), (50_000, 120_000, 0.033), (120_000, None, 0.013))


def load(tiles, key):
    """Same as scripts/train_h0.py:load -- duplicated, not imported: that module's bare `import _bootstrap`
    only resolves when it is run as a script (its own directory on sys.path), not when imported as a module
    (as this file is, under pytest)."""
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def overall_a(s):
    return round(s["overall"]["quality"], 4)


def band_weight(road_px):
    for lo, hi, w in ROAD_PX_BANDS:
        if road_px >= lo and (hi is None or road_px < hi):
            return w
    raise AssertionError("unreachable: ROAD_PX_BANDS covers [0, inf)")


def oversample_weights(labels):
    """Per-tile weight for the "oversample" variant: `labels` [N, H, W] -> [N] weights summing to N."""
    road_px = (labels == 3).reshape(labels.shape[0], -1).sum(1)
    w = torch.tensor([band_weight(int(p)) for p in road_px], dtype=torch.float32)
    return w * (len(w) / w.sum())


def fit_kwargs(variant, channels, cldice_iters):
    """train_h0.fit kwargs for `variant`, except `weights` (oversample): that depends on the loaded Train
    labels, so the caller adds it after loading."""
    if variant == "base":
        return {}
    if variant == "mix":
        return {"loss": "mix", "iters": cldice_iters}
    if variant == "bighead":
        return {"head": H0HeadBig(channels)}
    if variant == "std":
        return {"head": H0HeadStd(channels)}
    if variant == "gridflip":
        return {"grid_flip": {"p": 0.5, "group": "d4"}}
    if variant == "oversample":
        return {}
    raise ValueError(f"unknown variant {variant!r}; known {VARIANTS}")


def run(variant, seed, device, epochs=40, bs=8):
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; known {VARIANTS}")
    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    key = ae.cache_key()
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    train = [t for t in tiles if t.split == "train"]
    dev = [t for t in tiles if t.split == "dev"]
    ftr, ltr, _ = load(train, key)
    fdev, ldev, ddev = load(dev, key)
    iters = json.loads((_bootstrap.REPO / "configs" / "refiner_v1.json").read_text())["cldice_iters"]
    kwargs = fit_kwargs(variant, ae.CHANNELS, iters)
    if variant == "oversample":
        kwargs["weights"] = oversample_weights(ltr)
    head = train_h0.fit(ftr, ltr, seed=seed, epochs=epochs, bs=bs, device=device,
                        tag=f"{variant}_s{seed}", **kwargs)
    score = train_h0.score(head, fdev, ldev, ddev)
    peak_mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    return {**runlog.git_state(), "variant": variant, "seed": seed, "device": device, "epochs": epochs,
            "bs": bs, "n_train": len(train), "n_dev": len(dev), "dev_k0": score,
            "dev_k0_overall_A": overall_a(score), "peak_cuda_mem_gib": peak_mem,
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    res = run(a.variant, a.seed, a.device)
    write_json(a.out, res)
    print(f"W2_H0_DONE variant={a.variant} seed={a.seed} dev_A={res['dev_k0_overall_A']} "
          f"peak_mem_gib={res['peak_cuda_mem_gib']} seconds={res['seconds']}")
    return res


if __name__ == "__main__":
    main()
