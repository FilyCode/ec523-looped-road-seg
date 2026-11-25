#!/usr/bin/env python3
"""Input-resolution pilot (W9): does encoding tiles at a higher input resolution improve frozen-encoder
features enough for H0 to notice?

--encoder dinov2 (default; W9, run while the DINOv3-L weights were not readable by us): DINOv2-B/14 at
896 px (64x64 grid, the current setting) vs 1792 px (128x128 grid, an upsampled 1024 px tile, area-pooled
back to 64x64 so the shipped feature contract -- grid == tile side // 16, DinoAdapter -- is unchanged).
Optional third arm (--unpooled): the raw 128x128 grid, which H0Head (all convs) and h0_logits (upsample to
label size) accept as is; it needs roughly 4x the host RAM of the other arms.

Both arms: the same seeded subset of Train tiles (default 600) and of dev tiles (default 300), the same seed,
the H0 recipe of scripts/train_h0.py (roadseg.train_h0.fit: H0Head, masked BCE, AdamW 1e-3, cosine, 40
epochs, bs 8), scored with the staff metrics (roadseg.train_h0.score, overall and per domain). Per-tile
staff counts and quality are written too, and the paired difference (1792-pooled minus 896) gets a seeded
tile bootstrap (plain tiles: spatial correlation between neighbouring tiles is not modelled).

Weights: the ViT tensors of $TEAM/weights/<active_encoder.NAME>/baseline_h0_v1.safetensors (vit.* keys, the frozen
E saved by save_baseline); active_encoder.ENCODER_FILE is not present in that dir. The 1792 arm bicubically
resamples the 64x64 position embedding to 128x128 (timm resample_abs_pos_embed, as timm does when it builds
DINOv2 at a non-native size). Features stay in RAM; nothing is written to $TEAM/features.

--encoder dinov3l (W9b): the same check on the final encoder, DINOv3-L/16 (roadseg.encoders.side_v3l), at
1024 px (native, 64x64 grid) vs 2048 px (128x128 grid, area-pooled to 64x64; --unpooled adds the raw 128x128
grid as "2048_unpooled"). Weights: side_v3l.ENCODER_FILE, built with common.build exactly as
side_v3l.load_encoder does but at the arm's img_size. No position-embedding resampling is needed: timm's
vit_large_patch16_dinov3 has no absolute pos_embed (use_abs_pos_emb=False), builds with dynamic_img_size=True
and uses RoPE (rope_type='dinov3') whose coordinates are normalised to [-1, 1] per axis and hold no state
dict entry, so the 1024 and 2048 models have the same 318 tensors and the 2048 arm sees the same coordinate
range at twice the token density. H0 input channels 1024. Host RAM for --unpooled: the raw 128x128 grid is
1024*128*128*2 B = 33.6 MB/tile, ~30 GB for 600 + 300 tiles (feature_host_gb); run it with >= 64 GB.

Writes <out-dir>/result.json, <out-dir>/per_tile.json and <out-dir>/run.json (runlog: refuses a finished
run dir). Usage: res_pilot.py [--encoder dinov2|dinov3l] [--n-train 600] [--n-dev 300] [--seed 1]
[--unpooled] [--out-dir DIR]
"""
import argparse
import json
import math
import random
import time
from dataclasses import astuple, dataclass, fields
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
from roadseg.encoders import common, dinov2, side_v3l
from roadseg.encoders.dinov2 import h0_logits

PATCH = 14
TILE = 1024
OUT_GRID = TILE // 16                 # DinoAdapter contract: feature grid == tile side // 16
ARMS = {"896": (896, True), "1792_pooled": (1792, True)}   # name -> (img_size, pool to OUT_GRID)
REF, ALT = "896", "1792_pooled"
N_BOOT = 1000
COUNT_FIELDS = [f.name for f in fields(Counts)]


@dataclass(frozen=True)
class EncoderSpec:
    """One encoder's arm table: arms maps name -> (img_size, pool to OUT_GRID); `alt` is the high-resolution
    pooled arm whose raw grid --unpooled reuses as arm `unpooled`."""
    key: str
    vit_name: str
    patch: int
    channels: int
    arms: dict
    ref: str
    alt: str
    unpooled: str
    weights: Path


ENCODERS = {
    "dinov2": EncoderSpec("dinov2", ae.VIT_NAME, PATCH, ae.CHANNELS, ARMS, REF, ALT, "1792_unpooled",
                          ae.BASELINE_FILE),
    "dinov3l": EncoderSpec("dinov3l", side_v3l.VIT_NAME, side_v3l.PATCH, side_v3l.CHANNELS,
                           {"1024": (side_v3l.IMG_SIZE, True), "2048_pooled": (2 * side_v3l.IMG_SIZE, True)},
                           "1024", "2048_pooled", "2048_unpooled", side_v3l.ENCODER_FILE),
}


def arm_plan(spec, unpooled):
    """[(name, img_size, pool, keep_raw)] in run order; keep_raw marks the arm whose raw grid feeds
    spec.unpooled."""
    return [(name, img_size, pool, unpooled and name == spec.alt)
            for name, (img_size, pool) in spec.arms.items()]


def feature_host_gb(spec, n_tiles, unpooled):
    """Host RAM (GB, 1e9 B) of the high-resolution arm's fp16 features + uint8 labels held at once: pooled
    grid, plus the raw grid when --unpooled. The earlier arm's tensors are freed before this arm starts."""
    img_size = spec.arms[spec.alt][0]
    per_tile = spec.channels * OUT_GRID ** 2 * 2 + TILE * TILE
    if unpooled:
        per_tile += spec.channels * grid_of(img_size, spec.patch) ** 2 * 2
    return n_tiles * per_tile / 1e9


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


def build_encoder(img_size, device, spec=ENCODERS["dinov2"]):
    if spec.key == "dinov3l":
        # side_v3l.load_encoder at the arm's img_size; RoPE + dynamic_img_size, no pos_embed to resample.
        return common.build(side_v3l.VIT_NAME, img_size, side_v3l.ENCODER_FILE, device)
    from safetensors.torch import load_file

    sd = {k[4:]: v for k, v in load_file(str(ae.BASELINE_FILE)).items() if k.startswith("vit.")}
    vit = dinov2.build_vit(ae.VIT_NAME, img_size)
    vit.load_state_dict(resize_pos_embed(sd, img_size), strict=True)
    return vit.to(device).eval().requires_grad_(False)


def encode(vit, x, img_size, spec=ENCODERS["dinov2"]):
    if spec.key == "dinov2":
        return dinov2.encode(vit, x, img_size)
    return common.encode_any(vit, x, img_size, patch=spec.patch)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@torch.no_grad()
def encode_tiles(vit, tiles, img_size, pool, keep_raw=False, device="cuda", spec=ENCODERS["dinov2"]):
    """Encode `tiles` one at a time (batch 1); returns (feats fp16 [n,C,64,64] or raw grid if not pool, raw
    fp16 or None, labels, domains, timing). Encode time excludes PNG decode and the host copy."""
    g = grid_of(img_size, spec.patch)
    out_g = OUT_GRID if pool else g
    n = len(tiles)
    feats = torch.empty(n, spec.channels, out_g, out_g, dtype=torch.float16)
    raw = torch.empty(n, spec.channels, g, g, dtype=torch.float16) if keep_raw else None
    labels = torch.empty(n, TILE, TILE, dtype=torch.uint8)
    enc_sec, t_all = 0.0, time.time()
    for i, t in enumerate(tiles):
        rgb, lab = data.load_tile(t)
        if rgb.shape[-2:] != (TILE, TILE):
            raise ValueError(f"{data.tile_id(t)}: tile shape {rgb.shape} != {TILE}x{TILE}")
        x = torch.from_numpy(rgb)[None].to(device)
        _sync()
        t0 = time.time()
        f = encode(vit, x, img_size, spec)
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


def run_arm(name, img_size, pool, train, dev, seed, device, keep_raw=False, spec=ENCODERS["dinov2"]):
    """Encode, fit, score one arm. Returns (summary dict, per-tile dict, raw (train, dev) or None)."""
    print(f"ARM_START {name} img_size={img_size} pool={pool}", flush=True)
    reset_peak()
    vit = build_encoder(img_size, device, spec)
    ftr, rtr, ltr, _, t_tr = encode_tiles(vit, train, img_size, pool, keep_raw, device, spec)
    fdev, rdev, ldev, ddev, t_dev = encode_tiles(vit, dev, img_size, pool, keep_raw, device, spec)
    encode_peak = peak_gib()
    del vit
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    raw = (rtr, ltr, rdev, ldev, ddev) if keep_raw else None
    summary, tiles = fit_and_score(name, ftr, ltr, fdev, ldev, ddev, seed, device)
    g = ftr.shape[-1]
    summary.update({"img_size": img_size, "pooled": pool, "feature_grid": g,
                    "encode": {"train": t_tr, "dev": t_dev, "peak_cuda_gib": encode_peak},
                    "feature_mb_per_tile_stored": spec.channels * g * g * 2 / 1e6,
                    "feature_mb_per_tile_raw": spec.channels * grid_of(img_size, spec.patch) ** 2 * 2 / 1e6})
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
    p.add_argument("--encoder", choices=sorted(ENCODERS), default="dinov2",
                   help="dinov2: 896 vs 1792 (W9); dinov3l: DINOv3-L/16 1024 vs 2048 (W9b)")
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-dev", type=int, default=300)
    p.add_argument("--seed", type=int, default=1, help="subset draw, H0 fit and bootstrap seed (never 523)")
    p.add_argument("--unpooled", action="store_true", help="also fit H0 on the raw 128x128 grid")
    p.add_argument("--out-dir", default=None, help="default $TEAM/runs/res_pilot (dinov2), "
                                                   "$TEAM/runs/res_pilot_v3l (dinov3l)")
    a = p.parse_args()
    paths.assert_not_staff_seed(a.seed)
    spec = ENCODERS[a.encoder]
    if a.out_dir is None:
        a.out_dir = str(paths.TEAM / "runs" / ("res_pilot" if spec.key == "dinov2" else "res_pilot_v3l"))
    if spec.key == "dinov2" and ae.VIT_NAME != "vit_base_patch14_dinov2.lvd142m":
        raise ValueError(f"pilot is defined for DINOv2-B/14, active encoder is {ae.VIT_NAME}")
    print(f"HOST_RAM_EST_GB {feature_host_gb(spec, a.n_train + a.n_dev, a.unpooled):.1f} "
          f"(high-resolution arm features + labels, encoder={spec.key})", flush=True)
    device = "cuda"
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    train = select_subset([t for t in tiles if t.split == "train"], a.n_train, a.seed)
    dev = select_subset([t for t in tiles if t.split == "dev"], a.n_dev, a.seed)
    config = {"seed": a.seed, "n_train": a.n_train, "n_dev": a.n_dev, "arms": spec.arms,
              "unpooled": a.unpooled,
              "h0_recipe": "roadseg.train_h0.fit defaults: H0Head, masked BCE, AdamW 1e-3 wd 1e-4, cosine, "
                           "40 epochs, bs 8", "vit_name": spec.vit_name, "weights": str(spec.weights),
              "n_boot": N_BOOT}
    if spec.key != "dinov2":      # dinov2 config kept byte-identical to the W9 runs
        config.update({"encoder": side_v3l.NAME, "patch": spec.patch, "channels": spec.channels,
                       "weights_sha256": data.sha256(spec.weights)})
    rec = runlog.start(a.out_dir, config)
    print("SUBSETS train", dict(sorted(_domains(train).items())), "dev", dict(sorted(_domains(dev).items())),
          flush=True)
    summaries, tiles_out = {}, {}
    for name, img_size, pool, keep_raw in arm_plan(spec, a.unpooled):
        summaries[name], tiles_out[name], raw = run_arm(name, img_size, pool, train, dev, a.seed, device,
                                                        keep_raw, spec)
        if raw is not None:
            rtr, ltr, rdev, ldev, ddev = raw
            del raw
            s, tiles_out[spec.unpooled] = fit_and_score(spec.unpooled, rtr, ltr, rdev, ldev, ddev,
                                                        a.seed, device)
            s.update({"img_size": img_size, "pooled": False, "feature_grid": rtr.shape[-1],
                      "encode": f"shared with {name}",
                      "feature_mb_per_tile_stored": spec.channels * rtr.shape[-1] ** 2 * 2 / 1e6})
            summaries[spec.unpooled] = s
            del rtr, ltr, rdev, ldev
    ref = spec.ref
    boot = {f"{alt}_minus_{ref}": paired_bootstrap(tiles_out[ref]["quality"], tiles_out[alt]["quality"],
                                                   tiles_out[ref]["counts"], tiles_out[alt]["counts"],
                                                   seed=a.seed)
            for alt in tiles_out if alt != ref}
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
