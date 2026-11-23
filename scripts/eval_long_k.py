#!/usr/bin/env python3
"""Evaluate ONE v2 checkpoint at K = 0..16 (the staff predict.py CLI stops at K = 8): A, IoU, clDice, BIoU per
K, pooled over the dev manifest, plus the pinhole count (holes <= 16 px) per K.

Model, baseline, checkpoint, train-run config and manifest are read from <run>/eval_dev/report.json (what
scripts/run_eval.py --variant v2 wrote), so this scores the same model through the same feature path: the
baseline loader is wrapped in RGBFeatures when the config has rgb_readout, the model is
roadseg.v2.build_v2(train-run config), the checkpoint is checked with run_eval.check_checkpoint, every tile
goes through the staff predict_tensor once up to max K (steps 0..K of one run equal separate K runs: prefix
consistency). A mask is prob >= 0.5 and is scored with the staff image_counts / summarize exactly as
run_eval's evaluate does (float32 mask 0/1 gives the same counts as the probability map).

Guard: before anything is written, A at K in GUARD_KS (0,1,2,4,8, those present in --ks and in the report)
must equal eval_dev/report.json ordinary[K].overall.quality to 1e-6, else LongKGuardError and no output.
Output: <run>/eval_dev_longk/report.json (fresh directory), and tiles.npz beside it: counts int64
[n_tiles, n_ks, len(pinholes.FIELDS)] (tile order = sorted ids, K order = report "ks"), ids, ks, fields (input
of scripts/k_curve_ci.py). report.json K[k] also carries the fixed-point diagnostics for k > 0, from the full
trace 0..max(ks): flip_frac (mean over tiles of the fraction of pixels whose mask differs from step k-1) and
mean_abs_dp (mean over tiles of mean |p_k - p_(k-1)|, probabilities).

Usage: eval_long_k.py --run RUN_DIR [--ks 0,1,...,16] [--out DIR] [--device cuda] [--workers 4]
"""
import argparse
import time
from collections import deque
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image

try:
    from scripts import _bootstrap, pinholes, run_eval
except ImportError:
    import _bootstrap
    import pinholes
    import run_eval
from common import fresh_directory, load_manifest, read_json, sha256, write_json  # staff
from metrics import Counts, summarize  # staff
from predict import predict_tensor  # staff
from safetensors.torch import load_file
from submission.v2 import RGBFeatures

from roadseg.encoder_select import active_encoder
from roadseg.runlog import git_state
from roadseg.v2 import build_v2

_ = _bootstrap
DEFAULT_KS = tuple(range(17))
GUARD_KS = (0, 1, 2, 4, 8)
GUARD_TOL = 1e-6


class LongKGuardError(ValueError):
    pass


def check_guard(quality_by_k, report_ordinary, guard_ks=GUARD_KS, tol=GUARD_TOL):
    """A per K from this script vs report.json ordinary[K].overall.quality, for the K in guard_ks present in
    both. LongKGuardError if any differs by more than tol or if no K could be compared; returns the record."""
    ks = [k for k in guard_ks if k in quality_by_k and str(k) in report_ordinary]
    if not ks:
        raise LongKGuardError(f"guard compared no K: none of {tuple(guard_ks)} is in both the evaluated Ks "
                              f"{sorted(quality_by_k)} and the report's {sorted(report_ordinary)}")
    rows = {str(k): {"A": quality_by_k[k], "report_A": report_ordinary[str(k)]["overall"]["quality"]}
            for k in ks}
    for r in rows.values():
        r["abs_diff"] = abs(r["A"] - r["report_A"])
    bad = {k: r for k, r in rows.items() if r["abs_diff"] > tol}
    if bad:
        raise LongKGuardError(f"A of this evaluation differs from eval_dev/report.json by more than {tol} at "
                              f"K {sorted(bad)}: {bad}; nothing written")
    return rows


def _score_tile(args):
    """(per-K bool masks, label path) -> (per-K staff counts, per-K hole counts <= 16 px)."""
    masks, label_path = args
    with Image.open(label_path) as im:
        labels = np.asarray(im)
    return [pinholes._counts(m, labels) for m in masks], [pinholes.hole_stats(m)[0] for m in masks]


def build_loader_and_model(report, device):
    """The run_eval --variant v2 feature path: baseline (wrapped in RGBFeatures if rgb_readout) + v2 model."""
    cfg = read_json(Path(report["train_run"]))["config"]
    opts = cfg.get("v2", {})
    if opts != report["v2_options"]:
        raise ValueError(f"train-run config v2 options {opts} differ from report.json v2_options "
                         f"{report['v2_options']}")
    base = active_encoder.load_baseline(Path(report["baseline"]), device)
    if opts.get("rgb_readout"):
        base = RGBFeatures(base)

    def build(fc):
        return build_v2(fc, cfg["model"], opts)
    run_eval.check_checkpoint(report["checkpoint"], "v2", build)
    model = build(base.feature_channels).to(device)
    model.load_state_dict(load_file(report["checkpoint"], device=str(device)), strict=True)
    return base, model.eval()


def evaluate_long_k(run, ks=DEFAULT_KS, out=None, device="cuda", workers=4, limit=None, build=None):
    """Score every K in ks on the manifest of <run>/eval_dev/report.json. `limit` (tests only) scores the
    first N tiles and then cannot be compared with the report: the guard is skipped and the result says so.
    `build` replaces build_loader_and_model (tests)."""
    run = Path(run)
    ks = tuple(sorted(set(ks)))
    report = read_json(run / "eval_dev" / "report.json")
    if report.get("variant") != "v2":
        raise ValueError(f"{run}/eval_dev/report.json is variant {report.get('variant')!r}, not 'v2'")
    out = Path(out) if out else run / "eval_dev_longk"
    rows = sorted(load_manifest(report["manifest"]), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    t0 = time.time()
    pool = Pool(workers)  # forked before CUDA is initialised
    try:
        base, model = (build or build_loader_and_model)(report, torch.device(device))
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)  # as the staff runner
        counts = {k: Counts() for k in ks}
        holes = dict.fromkeys(ks, 0)
        pending = deque()
        tile_counts = []
        flip = np.zeros(max(ks) + 1)  # sum over tiles, index k = step k vs k-1 (index 0 unused)
        dp = np.zeros(max(ks) + 1)

        def take():
            cs, hs = pending.popleft().get()
            tile_counts.append(cs)
            for k, c, h in zip(ks, cs, hs, strict=True):
                counts[k] = counts[k] + Counts(**dict(zip(pinholes.FIELDS, c, strict=True)))
                holes[k] += h
        for row in rows:
            with Image.open(row["image"]) as im:
                array = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            image = torch.from_numpy(array.copy()).permute(2, 0, 1)[None].to(device)
            trace, _ = predict_tensor(base, model, image, max(ks))
            probs = [t[0, 0].astype(np.float32) for t in trace]
            for k in range(1, len(probs)):
                flip[k] += float(((probs[k] >= 0.5) != (probs[k - 1] >= 0.5)).mean())
                dp[k] += float(np.abs(probs[k] - probs[k - 1]).mean())
            masks = [probs[k] >= 0.5 for k in ks]
            pending.append(pool.apply_async(_score_tile, ((masks, row["label"]),)))
            while len(pending) > 2 * workers:  # bound the masks held in flight
                take()
        while pending:
            take()
    finally:
        pool.terminate()
    tiles = np.asarray(tile_counts, dtype=np.int64)  # [n_tiles, n_ks, n_fields]
    summary = {k: summarize(counts[k]) for k in ks}
    guard = ({"status": "skipped_limit"} if limit else
             check_guard({k: s["quality"] for k, s in summary.items()}, report["ordinary"]))
    result = {**git_state(), "checkpoint": report["checkpoint"],
              "checkpoint_sha256": sha256(report["checkpoint"]),
              "manifest": report["manifest"], "n_tiles": len(rows), "ks": list(ks), "limit": limit,
              "v2_options": report["v2_options"], "guard": guard, "seconds": round(time.time() - t0, 1),
              "hole_def": "background 4-connected component not touching the border; holes_le16: <= 16 px",
              "K": {str(k): {"A": s["quality"], "iou": s["road_iou"], "cldice": s["cldice"],
                             "biou": s["boundary_iou"], "holes_le16": holes[k], "counts": s["counts"],
                             **({"flip_frac": float(flip[k] / len(rows)),
                                 "mean_abs_dp": float(dp[k] / len(rows))} if k > 0 else {})}
                    for k, s in summary.items()}}
    out = fresh_directory(out)
    write_json(out / "report.json", result)
    np.savez(out / "tiles.npz", counts=tiles, ids=np.array([r["id"] for r in rows]), ks=np.array(ks),
             fields=np.array(pinholes.FIELDS))
    return result


def parse_ks(text):
    return tuple(int(x) for x in text.split(",") if x.strip())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True, help="run dir with eval_dev/report.json (v2)")
    p.add_argument("--ks", type=parse_ks, default=DEFAULT_KS)
    p.add_argument("--out", type=Path, default=None, help="default <run>/eval_dev_longk")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    res = evaluate_long_k(a.run, a.ks, a.out, a.device, a.workers)
    for k, v in res["K"].items():
        print(f"K={k} A={v['A']:.4f} IoU={v['iou']:.4f} clDice={v['cldice']:.4f} BIoU={v['biou']:.4f} "
              f"holes<=16={v['holes_le16']}")
    return res


if __name__ == "__main__":
    main()
