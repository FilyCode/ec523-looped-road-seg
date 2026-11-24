#!/usr/bin/env python3
"""Input-resolution pilot (W9): does encoding tiles at a higher input resolution improve frozen-encoder
features enough for H0 to notice?

Stand-in for DINOv3-L at 2048 px (its weights are not readable by us): DINOv2-B/14 at 896 px (64x64 grid,
the current setting) vs 1792 px (128x128 grid, an upsampled 1024 px tile, area-pooled back to 64x64 so the
shipped feature contract -- grid == tile side // 16, DinoAdapter -- is unchanged). Optional third arm
(--unpooled): the raw 128x128 grid, which H0Head (all convs) and h0_logits (upsample to label size) accept
as is; it needs roughly 4x the host RAM of the other arms.

Both arms: the same seeded subset of Train tiles (default 600) and of dev tiles (default 300), the same seed,
the H0 recipe of scripts/train_h0.py (roadseg.train_h0.fit: H0Head, masked BCE, AdamW 1e-3, cosine, 40
epochs, bs 8), scored with the staff metrics (roadseg.train_h0.score, overall and per domain). Per-tile
staff counts and quality are written too, and the paired difference (1792-pooled minus 896) gets a seeded
tile bootstrap (plain tiles: spatial correlation between neighbouring tiles is not modelled).

Weights: the ViT tensors of $TEAM/weights/dinov2_b14_896/baseline_h0_v1.safetensors (vit.* keys, the frozen
E saved by save_baseline); active_encoder.ENCODER_FILE is not present in that dir. The 1792 arm bicubically
resamples the 64x64 position embedding to 128x128 (timm resample_abs_pos_embed, as timm does when it builds
DINOv2 at a non-native size). Features stay in RAM; nothing is written to $TEAM/features.

Writes <out-dir>/result.json, <out-dir>/per_tile.json and <out-dir>/run.json (runlog: refuses a finished
run dir). Usage: res_pilot.py [--n-train 600] [--n-dev 300] [--seed 1] [--unpooled] [--out-dir DIR]
"""
import argparse
import json
import math
import random
import time
from dataclasses import astuple, fields
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from metrics import Counts, image_counts, summarize  # staff, unchanged

from roadseg import active_encoder as ae
from roadseg import data, paths, runlog, train_h0
from roadseg.encoders import dinov2
from roadseg.encoders.dinov2 import h0_logits

PATCH = 14
TILE = 1024
OUT_GRID = TILE // 16                 # DinoAdapter contract: feature grid == tile side // 16
ARMS = {"896": (896, True), "1792_pooled": (1792, True)}   # name -> (img_size, pool to OUT_GRID)
REF, ALT = "896", "1792_pooled"
N_BOOT = 1000
COUNT_FIELDS = [f.name for f in fields(Counts)]


def grid_of(img_size, patch=PATCH):
    if img_size % patch:
        raise ValueError(f"img_size {img_size} is not a multiple of patch {patch}")
    return img_size // patch


def pool_to_grid(f, grid):
    """Area-pool a [B, C, g, g] feature map to [B, C, grid, grid]; g must be a multiple of grid."""
    g = f.shape[-1]
    if f.shape[-2] != g or g % grid:
        raise ValueError(f"cannot area-pool a {tuple(f.shape[-2:])} grid to {grid}x{grid}")
    k = g // grid
    return f if k == 1 else F.avg_pool2d(f, kernel_size=k, stride=k)


def resize_pos_embed(sd, img_size, patch=PATCH, num_prefix_tokens=1):
    """Return state dict `sd` with pos_embed resampled to the (img_size // patch)^2 token grid."""
    from timm.layers import resample_abs_pos_embed

    pe = sd["pos_embed"]
    old = math.isqrt(pe.shape[1] - num_prefix_tokens)
    if old * old != pe.shape[1] - num_prefix_tokens:
        raise ValueError(f"pos_embed with {pe.shape[1]} tokens is not prefix + square grid")
    new = grid_of(img_size, patch)
    if new == old:
        return sd
    pe = resample_abs_pos_embed(pe, new_size=[new, new], old_size=[old, old],
                                num_prefix_tokens=num_prefix_tokens)
    return {**sd, "pos_embed": pe}


def select_subset(tiles, n, seed):
    """`n` tiles drawn with a seeded RNG from `tiles` sorted by tile id (input order does not matter)."""
    ordered = sorted(tiles, key=data.tile_id)
    if n > len(ordered):
        raise ValueError(f"asked for {n} tiles, only {len(ordered)} available")
    return sorted(random.Random(seed).sample(ordered, n), key=data.tile_id)


def paired_bootstrap(ref, alt, counts_ref, counts_alt, n_boot=N_BOOT, seed=0):
    """Tile bootstrap of alt - ref: mean per-tile quality difference and pooled staff quality difference,
    both on the same resampled tiles. ref/alt: per-tile quality [n]; counts_*: per-tile Counts fields
    [n, 9]."""
    ref, alt = np.asarray(ref, float), np.asarray(alt, float)
    cr, ca = np.asarray(counts_ref, np.int64), np.asarray(counts_alt, np.int64)
    d = alt - ref
    n = len(d)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    mean_boot = d[idx].mean(axis=1)

    def pooled_q(c, rows):
        return summarize(Counts(*(int(v) for v in c[rows].sum(axis=0))))["quality"]

    pooled_boot = np.array([pooled_q(ca, r) - pooled_q(cr, r) for r in idx])
    everything = np.arange(n)
    return {"n_tiles": n, "n_boot": n_boot, "seed": seed,
            "mean_tile_quality_diff": float(d.mean()),
            "mean_tile_quality_diff_ci95": [float(np.percentile(mean_boot, 2.5)),
                                            float(np.percentile(mean_boot, 97.5))],
            "pooled_quality_diff": float(pooled_q(ca, everything) - pooled_q(cr, everything)),
            "pooled_quality_diff_ci95": [float(np.percentile(pooled_boot, 2.5)),
                                         float(np.percentile(pooled_boot, 97.5))],
            "sign": {"alt_better": int((d > 0).sum()), "ref_better": int((d < 0).sum()),
                     "tie": int((d == 0).sum())},
            "limitation": "plain tile bootstrap; spatial correlation between tiles not modelled"}


def build_encoder(img_size, device):
    from safetensors.torch import load_file

    sd = {k[4:]: v for k, v in load_file(str(ae.BASELINE_FILE)).items() if k.startswith("vit.")}
    vit = dinov2.build_vit(ae.VIT_NAME, img_size)
    vit.load_state_dict(resize_pos_embed(sd, img_size), strict=True)
    return vit.to(device).eval().requires_grad_(False)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def encode_tiles(vit, tiles, img_size, pool, keep_raw=False, device="cuda"):
    """Encode `tiles`; returns (feats fp16 [n,C,64,64] or raw grid if not pool, raw fp16 or None, labels,
    domains, timing). Encode time excludes PNG decode and the host copy."""
    g = grid_of(img_size)
    out_g = OUT_GRID if pool else g
    n = len(tiles)
    feats = torch.empty(n, ae.CHANNELS, out_g, out_g, dtype=torch.float16)
    raw = torch.empty(n, ae.CHANNELS, g, g, dtype=torch.float16) if keep_raw else None
    labels = torch.empty(n, TILE, TILE, dtype=torch.uint8)
    enc_sec, t_all = 0.0, time.time()
    for i, t in enumerate(tiles):
        rgb, lab = data.load_tile(t)
        if rgb.shape[-2:] != (TILE, TILE):
            raise ValueError(f"{data.tile_id(t)}: tile shape {rgb.shape} != {TILE}x{TILE}")
        x = torch.from_numpy(rgb)[None].to(device)
        _sync()
        t0 = time.time()
        f = dinov2.encode(vit, x, img_size)
        _sync()
        enc_sec += time.time() - t0
        if raw is not None:
            raw[i] = f[0].half().cpu()
        feats[i] = (pool_to_grid(f, OUT_GRID) if pool else f)[0].half().cpu()
        labels[i] = torch.from_numpy(lab)
        if (i + 1) % 100 == 0:
            print(f"ENCODE img={img_size} {i + 1}/{n} enc_s_per_tile={enc_sec / (i + 1):.3f}", flush=True)
    timing = {"encode_sec_per_tile": enc_sec / n, "wall_sec_per_tile_incl_io": (time.time() - t_all) / n}
    return feats, raw, labels, [t.domain for t in tiles], timing


@torch.no_grad()
def per_tile(head, feats, labels):
    """Per-tile staff Counts fields and quality (same prediction path as roadseg.train_h0.score)."""
    device = next(head.parameters()).device
    counts, quality = [], []
    for i in range(feats.shape[0]):
        y = h0_logits(head, feats[i:i + 1].to(device).float(), labels.shape[-2:])
        p = torch.sigmoid(y)[0, 0].cpu().numpy().astype(np.float32)
        c = image_counts(p, labels[i].numpy())
        counts.append(list(astuple(c)))
        quality.append(summarize(c)["quality"])
    return counts, quality


def peak_gib():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def run_arm(name, img_size, pool, train, dev, seed, device, keep_raw=False):
    """Encode, fit, score one arm. Returns (summary dict, per-tile dict, raw (train, dev) or None)."""
    print(f"ARM_START {name} img_size={img_size} pool={pool}", flush=True)
    reset_peak()
    vit = build_encoder(img_size, device)
    ftr, rtr, ltr, _, t_tr = encode_tiles(vit, train, img_size, pool, keep_raw, device)
    fdev, rdev, ldev, ddev, t_dev = encode_tiles(vit, dev, img_size, pool, keep_raw, device)
    encode_peak = peak_gib()
    del vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raw = (rtr, ltr, rdev, ldev, ddev) if keep_raw else None
    summary, tiles = fit_and_score(name, ftr, ltr, fdev, ldev, ddev, seed, device)
    g = ftr.shape[-1]
    summary.update({"img_size": img_size, "pooled": pool, "feature_grid": g,
                    "encode": {"train": t_tr, "dev": t_dev, "peak_cuda_gib": encode_peak},
                    "feature_mb_per_tile_stored": ae.CHANNELS * g * g * 2 / 1e6,
                    "feature_mb_per_tile_raw": ae.CHANNELS * grid_of(img_size) ** 2 * 2 / 1e6})
    return summary, tiles, raw


def fit_and_score(name, ftr, ltr, fdev, ldev, ddev, seed, device):
    reset_peak()
    t0 = time.time()
    head = train_h0.fit(ftr, ltr, seed=seed, device=device, tag=f"res_{name}")   # production recipe
    fit_sec, fit_peak = time.time() - t0, peak_gib()
    s = train_h0.score(head, fdev, ldev, ddev)
    counts, quality = per_tile(head, fdev, ldev)
    pooled = summarize(Counts(*np.asarray(counts, np.int64).sum(axis=0).tolist()))["quality"]
    if not math.isclose(pooled, s["overall"]["quality"], rel_tol=0, abs_tol=1e-12):
        raise RuntimeError(f"{name}: per-tile counts pool to {pooled}, "
                           f"score() says {s['overall']['quality']}")
    print(f"ARM_DONE {name} grid={ftr.shape[-1]} dev_A={s['overall']['quality']:.4f} "
          f"fit_sec={fit_sec:.0f}", flush=True)
    return ({"dev": s, "fit_sec": fit_sec, "fit_peak_cuda_gib": fit_peak},
            {"counts": counts, "quality": quality})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-dev", type=int, default=300)
    p.add_argument("--seed", type=int, default=1, help="subset draw, H0 fit and bootstrap seed (never 523)")
    p.add_argument("--unpooled", action="store_true", help="also fit H0 on the raw 128x128 grid")
    p.add_argument("--out-dir", default=str(paths.TEAM / "runs" / "res_pilot"))
    a = p.parse_args()
    paths.assert_not_staff_seed(a.seed)
    if ae.VIT_NAME != "vit_base_patch14_dinov2.lvd142m":
        raise ValueError(f"pilot is defined for DINOv2-B/14, active encoder is {ae.VIT_NAME}")
    device = "cuda"
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    train = select_subset([t for t in tiles if t.split == "train"], a.n_train, a.seed)
    dev = select_subset([t for t in tiles if t.split == "dev"], a.n_dev, a.seed)
    config = {"seed": a.seed, "n_train": a.n_train, "n_dev": a.n_dev, "arms": ARMS, "unpooled": a.unpooled,
              "h0_recipe": "roadseg.train_h0.fit defaults: H0Head, masked BCE, AdamW 1e-3 wd 1e-4, cosine, "
                           "40 epochs, bs 8", "vit_name": ae.VIT_NAME, "weights": str(ae.BASELINE_FILE),
              "n_boot": N_BOOT}
    rec = runlog.start(a.out_dir, config)
    print("SUBSETS train", dict(sorted(_domains(train).items())), "dev", dict(sorted(_domains(dev).items())),
          flush=True)
    summaries, tiles_out = {}, {}
    for name, (img_size, pool) in ARMS.items():
        keep_raw = a.unpooled and img_size == 1792
        summaries[name], tiles_out[name], raw = run_arm(name, img_size, pool, train, dev, a.seed, device,
                                                        keep_raw)
        if raw is not None:
            rtr, ltr, rdev, ldev, ddev = raw
            del raw
            s, tiles_out["1792_unpooled"] = fit_and_score("1792_unpooled", rtr, ltr, rdev, ldev, ddev,
                                                          a.seed, device)
            s.update({"img_size": img_size, "pooled": False, "feature_grid": rtr.shape[-1],
                      "encode": "shared with 1792_pooled",
                      "feature_mb_per_tile_stored": ae.CHANNELS * rtr.shape[-1] ** 2 * 2 / 1e6})
            summaries["1792_unpooled"] = s
            del rtr, ltr, rdev, ldev
    boot = {f"{alt}_minus_{REF}": paired_bootstrap(tiles_out[REF]["quality"], tiles_out[alt]["quality"],
                                                   tiles_out[REF]["counts"], tiles_out[alt]["counts"],
                                                   seed=a.seed)
            for alt in tiles_out if alt != REF}
    per_tile_out = {"ids": [data.tile_id(t) for t in dev], "domains": [t.domain for t in dev],
                    "count_fields": COUNT_FIELDS, "arms": tiles_out}
    result = {"config": config, "git": runlog.git_state(),
              "train_ids": [data.tile_id(t) for t in train], "dev_ids": per_tile_out["ids"],
              "arms": summaries, "paired": boot}
    out = Path(a.out_dir)
    (out / "per_tile.json").write_text(json.dumps(per_tile_out) + "\n")
    (out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    runlog.finish(a.out_dir, rec, {"arms": {k: v["dev"]["overall"] for k, v in summaries.items()},
                                   "paired": boot})
    for k, b in boot.items():
        lo, hi = b["mean_tile_quality_diff_ci95"]
        plo, phi = b["pooled_quality_diff_ci95"]
        print(f"RES_PILOT {k} mean_tile_dQ={b['mean_tile_quality_diff']:+.4f} CI95=[{lo:+.4f},{hi:+.4f}] "
              f"pooled_dQ={b['pooled_quality_diff']:+.4f} CI95=[{plo:+.4f},{phi:+.4f}] sign={b['sign']} "
              f"n={b['n_tiles']}", flush=True)
    print(f"RES_PILOT_DONE {out / 'result.json'}")


def _domains(tiles):
    out = {}
    for t in tiles:
        out[t.domain] = out.get(t.domain, 0) + 1
    return out


if __name__ == "__main__":
    main()
