#!/usr/bin/env python3
"""Train the refiner on cached features. Writes $TEAM/runs/<name>/ (run.json, EMA checkpoint)."""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from safetensors import safe_open
from safetensors.torch import load_file

from roadseg import active_encoder as ae
from roadseg import data, paths, runlog, train, unrolled
from roadseg.encoders import dinov2


def head_scheme(path):
    """Fold scheme a fold-head file was trained on. Files saved before 2026-11-02 carry no metadata; the only
    scheme then was "id64"."""
    with safe_open(str(path), "pt") as f:
        return (f.metadata() or {}).get("fold_scheme", "id64")


def load_fold_heads(cfg):
    """The two frozen fold heads of the config's head set (config fold_heads, default data.FOLD_HEADS of
    fold_scheme). ValueError if a head was trained on another fold scheme than the one TileSet folds by."""
    scheme = cfg.get("fold_scheme", "id64")
    if scheme not in data.FOLD_SCHEMES:
        raise ValueError(f"config fold_scheme {scheme!r} unknown; known {data.FOLD_SCHEMES}")
    prefix = cfg.get("fold_heads", data.FOLD_HEADS[scheme])
    heads = []
    for k in (0, 1):
        path = ae.h0_file(f"{prefix}{k}")
        if head_scheme(path) != scheme:
            raise ValueError(f"fold head {path} was trained on fold scheme {head_scheme(path)!r} but config "
                             f"fold_scheme is {scheme!r}: oof_y0 would give tiles a head that saw their fold")
        sd = load_file(str(path))
        h = dinov2.H0Head(ae.CHANNELS)
        h.load_state_dict({n[5:]: v for n, v in sd.items()}, strict=True)
        heads.append(h.cuda().eval().requires_grad_(False))
    return heads


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--overfit", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=None, help="override the config seed (E1: 11,12,13)")
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.seed is not None:
        cfg = {**cfg, "seed": a.seed}  # before the staff-seed check; reaches TileSet, fit and run.json
    paths.assert_not_staff_seed(cfg["seed"])
    build = unrolled.builder(cfg, ae.CHANNELS)  # config "variant": looped | untied | avgpool
    if a.overfit:
        cfg = {**cfg, "stress_fraction": 0.0}
    key = ae.cache_key()
    tiles = [t for t in data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv") if t.split == "train"]
    if a.overfit:
        tiles = tiles[: a.overfit]
    fold_heads = load_fold_heads(cfg)
    ts = train.TileSet(tiles, key, paths.TEAM / "features",
                       None if a.overfit else paths.TEAM / "stress" / "train_seed1001",
                       cfg["stress_fraction"], cfg["seed"], fold_scheme=cfg.get("fold_scheme", "id64"))
    run_dir = paths.TEAM / "runs" / a.name
    if a.resume and (run_dir / "run.json").exists():
        old_cfg = json.loads((run_dir / "run.json").read_text())["config"]
        if old_cfg["seed"] != cfg["seed"]:  # run.json is not rewritten on resume: refuse a mislabelled seed
            raise ValueError(f"cannot resume {run_dir}: run.json records seed {old_cfg['seed']}, "
                             f"this invocation uses seed {cfg['seed']}")
        if old_cfg.get("fold_scheme", "id64") != cfg.get("fold_scheme", "id64"):
            raise ValueError(f"cannot resume {run_dir}: run.json records fold_scheme "
                             f"{old_cfg.get('fold_scheme', 'id64')!r}, the config has "
                             f"{cfg.get('fold_scheme', 'id64')!r}")
        rec = runlog.resume(run_dir)  # appends a segment; gpu_hours sums the segments
    else:
        rec = runlog.start(run_dir, {**cfg, "overfit": a.overfit, "max_steps": a.max_steps,
                                     "encoder": ae.NAME, "baseline_sha256": data.sha256(ae.BASELINE_FILE)})
    train.fit(cfg, ts, fold_heads, "cuda", run_dir, build=build,
              max_steps=a.max_steps or None, resume=a.resume)
    log = json.loads((run_dir / "loss_log.json").read_text())
    runlog.finish(run_dir, rec, {"first_loss": log[0]["loss"], "last_loss": log[-1]["loss"]})
    print("TRAIN_DONE", run_dir, "first", round(log[0]["loss"], 4), "last", round(log[-1]["loss"], 4))


if __name__ == "__main__":
    main()
