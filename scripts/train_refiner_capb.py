#!/usr/bin/env python3
"""Control B training (persistent per-step cap, D006/KL-017). Copy of scripts/train_refiner.py
that imports submission_rrquiroz instead of submission (cli/submission/ stays untouched, D004)
and threads the config's "cap" field through to build_refiner. Writes $TEAM/runs/<name>/
(run.json, EMA checkpoint) same as the main run; --name must not collide with refiner_v1_s11 or
refiner_v1_k1."""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from safetensors.torch import load_file
from submission_rrquiroz.model import build_refiner

from roadseg import active_encoder as ae
from roadseg import data, paths, runlog, train
from roadseg.encoders import dinov2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=None, help="override the config seed (KL-003: 11,12,13)")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.seed is not None:
        cfg = {**cfg, "seed": a.seed}  # before the staff-seed check; reaches TileSet, fit and run.json
    paths.assert_not_staff_seed(cfg["seed"])
    if a.overfit:
        cfg = {**cfg, "stress_fraction": 0.0}
    key = ae.cache_key()
    tiles = [t for t in data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv") if t.split == "train"]
    if a.overfit:
        tiles = tiles[: a.overfit]
    fold_heads = []
    for k in (0, 1):
        sd = load_file(str(ae.h0_file(f"fold{k}")))
        h = dinov2.H0Head(ae.CHANNELS)
        h.load_state_dict({n[5:]: v for n, v in sd.items()}, strict=True)
        fold_heads.append(h.cuda().eval().requires_grad_(False))
    ts = train.TileSet(tiles, key, paths.TEAM / "features",
                       None if a.overfit else paths.TEAM / "stress" / "train_seed1001",
                       cfg["stress_fraction"], cfg["seed"])
    run_dir = paths.TEAM / "runs" / a.name
    if a.resume and (run_dir / "run.json").exists():
        rec = runlog.resume(run_dir)  # appends a segment; gpu_hours sums the segments
    else:
        rec = runlog.start(run_dir, {**cfg, "overfit": a.overfit, "max_steps": a.max_steps,
                                     "encoder": ae.NAME, "baseline_sha256": data.sha256(ae.BASELINE_FILE)})
    cap = cfg.get("cap", 4.0)
    train.fit(cfg, ts, fold_heads, "cuda", run_dir, build=lambda: build_refiner(ae.CHANNELS, cap=cap),
              max_steps=a.max_steps or None, resume=a.resume)
    log = json.loads((run_dir / "loss_log.json").read_text())
    runlog.finish(run_dir, rec, {"first_loss": log[0]["loss"], "last_loss": log[-1]["loss"]})
    print("TRAIN_DONE", run_dir, "first", round(log[0]["loss"], 4), "last", round(log[-1]["loss"], 4))


if __name__ == "__main__":
    main()
