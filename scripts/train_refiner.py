#!/usr/bin/env python3
"""Train the refiner on cached features. Writes $TEAM/runs/<name>/ (run.json, EMA checkpoint)."""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
from safetensors import safe_open
from safetensors.torch import load_file

from roadseg import cache, data, devval, paths, runlog, train, unrolled
from roadseg.encoder_select import active_encoder as ae
from roadseg.encoders import dinov2


def head_metadata(path):
    with safe_open(str(path), "pt") as f:
        return f.metadata() or {}


def head_scheme(path):
    """Fold scheme a fold-head file was trained on. Files saved before 2026-11-02 carry no metadata; the only
    scheme then was "id64"."""
    return head_metadata(path).get("fold_scheme", "id64")


def _head_class(path):
    """Which head architecture a fold-head/baseline file was trained with (metadata head_class, D058) --
    its tensors alone cannot distinguish H0HeadStd from H0Head (same keys/shapes by design, dinov2.py),
    so a file missing this key (every file saved before D058) defaults to the original H0Head."""
    cls = head_metadata(path).get("head_class", "plain")
    return {"plain": dinov2.H0Head, "std": dinov2.H0HeadStd}[cls]


def _frozen_head(path):
    sd = load_file(str(path))
    h = _head_class(path)(ae.CHANNELS)
    h.load_state_dict({n[5:]: v for n, v in sd.items()}, strict=True)
    return h.cuda().eval().requires_grad_(False)


def load_fold_heads(cfg):
    """The frozen fold heads of the config's head set (config fold_heads, default data.FOLD_HEADS of
    fold_scheme): two-fold schemes, the list [fold-0 head, fold-1 head]; CV schemes, load_cv_heads.
    ValueError if a head was trained on another fold scheme than the one TileSet folds by."""
    scheme = cfg.get("fold_scheme", "id64")
    if scheme not in data.FOLD_SCHEMES:
        raise ValueError(f"config fold_scheme {scheme!r} unknown; known {data.FOLD_SCHEMES}")
    if scheme in data.CV_FOLDS:
        return load_cv_heads(scheme, cfg)
    prefix = cfg.get("fold_heads", data.FOLD_HEADS[scheme])
    heads = []
    for k in (0, 1):
        path = ae.h0_file(f"{prefix}{k}")
        if head_scheme(path) != scheme:
            raise ValueError(f"fold head {path} was trained on fold scheme {head_scheme(path)!r} but config "
                             f"fold_scheme is {scheme!r}: oof_y0 would give tiles a head that saw their fold")
        heads.append(_frozen_head(path))
    return heads


def load_cv_heads(scheme, cfg):
    """{fold: frozen head} for config cv_round (data.y0_head_folds; files ae.h0_file(data.cv_head_tag(prefix,
    excluded)), prefix = config fold_heads, default the scheme name). ValueError if cv_round is absent or a
    head's metadata does not show it was trained without the tile's fold and the scored fold."""
    if "cv_round" not in cfg:
        raise ValueError(f"config fold_scheme {scheme!r} needs cv_round: the scored fold "
                         f"0..{data.CV_FOLDS[scheme] - 1}, or 'final' for the all-data model")
    cv_round = cfg["cv_round"]
    scored = set() if cv_round == "final" else {cv_round}
    heads = {}
    for fold, excluded in data.y0_head_folds(scheme, cv_round).items():
        path = ae.h0_file(data.cv_head_tag(cfg.get("fold_heads", scheme), excluded))
        data.check_cv_head(head_metadata(path), scheme, {fold} | scored, path)
        heads[fold] = _frozen_head(path)
    return heads


def training_tiles(cfg, tiles):
    """The tiles a config trains on: CV schemes, every labelled tile outside the scored fold cv_round (all of
    them for "final"); otherwise the Train split."""
    scheme = cfg.get("fold_scheme", "id64")
    if scheme in data.CV_FOLDS:
        train_folds = data.y0_head_folds(scheme, cfg.get("cv_round"))
        return [t for t in tiles if data.fold_of(t, scheme) in train_folds]
    return [t for t in tiles if t.split == "train"]


def missing_stress(tiles, key, stress_root):
    """Tiles without a training-stress image under stress_root/images or without its stress1001 feature
    file (TileSet reads both when its stress draw picks the tile)."""
    return [t for t in tiles if not (Path(stress_root) / "images" / f"{data.tile_id(t)}.png").is_file()
            or not cache.path_for(paths.TEAM / "features", key, t, "stress1001").is_file()]


def run_baseline_file(cfg):
    """The E+H0 baseline this run ships with, recorded as run.json baseline_sha256 (build_final_package.py
    packages the file with that sha256). The all-data model (CV scheme, cv_round "final") ships the all-data
    head (D045): WEIGHTS_DIR/baseline_h0_<scheme>_all.safetensors, FileNotFoundError if it is missing (an
    all-data refiner must never be paired with the Train-only head). Every other run: ae.BASELINE_FILE."""
    scheme = cfg.get("fold_scheme", "id64")
    if scheme in data.CV_FOLDS and cfg.get("cv_round") == "final":
        path = Path(ae.WEIGHTS_DIR) / f"baseline_h0_{scheme}_all.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"cv_round 'final' ships the all-data baseline {path}, which is missing "
                                    "(scripts/train_h0.py --fold-scheme <scheme> --all-data, D045)")
        return path
    return Path(ae.BASELINE_FILE)


def dev_validator(cfg, build, tiles, key, device="cuda"):
    """The DevValidator of config val_every (None without it), scoring what the run's evaluation scores.
    Two-fold schemes: every dev tile, y0 from the baseline file's head (the dev evaluation's). CV round k:
    every labelled tile of fold k, all splits (screen.py cv_fold_rows, the eval_cv manifest), y0 from head
    x{k} (the head of the eval_cv baseline, screen.py build_cv_baseline; not config fold_heads, as there).
    ValueError for CV round "final": it trains on every labelled tile, none is held out."""
    if cfg.get("val_every") is None:
        return None
    scheme = cfg.get("fold_scheme", "id64")
    if scheme in data.CV_FOLDS:
        k = cfg.get("cv_round")
        if k == "final":
            raise ValueError("config val_every is set but cv_round is 'final': the all-data model trains on "
                             "every labelled tile, so no tile is held out to validate on (drop val_every; "
                             "stop_epoch ends training at the epoch the CV rounds chose)")
        data.y0_head_folds(scheme, k)  # ValueError unless k is a fold of the scheme
        path = ae.h0_file(data.cv_head_tag(scheme, (k,)))
        data.check_cv_head(head_metadata(path), scheme, {k}, path)
        sd, splits = load_file(str(path)), {"train", "dev", "holdout"}
        held = [t for t in tiles if data.fold_of(t, scheme) == k]
        head = _head_class(path)(ae.CHANNELS)
    else:
        sd, splits = load_file(str(ae.BASELINE_FILE)), {"dev"}
        held = [t for t in tiles if t.split == "dev"]
        head = _head_class(ae.BASELINE_FILE)(ae.CHANNELS)
    head.load_state_dict({n[5:]: v for n, v in sd.items() if n.startswith("head.")}, strict=True)
    head = head.to(device).eval().requires_grad_(False)
    return devval.DevValidator(cfg, build, held, key, paths.TEAM / "features", head, device, splits=splits)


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
    scheme = cfg.get("fold_scheme", "id64")
    tiles = training_tiles(cfg, data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv"))
    if a.overfit:
        tiles = tiles[: a.overfit]
    fold_heads = load_fold_heads(cfg)
    # CV: the Train stress set plus the dev/holdout one, merged by scripts/qsub/cv_stress.qsub
    stress_root = paths.TEAM / "stress" / ("cv_train_seed1001" if scheme in data.CV_FOLDS
                                           else "train_seed1001")
    if scheme in data.CV_FOLDS and not a.overfit and cfg["stress_fraction"] > 0:
        missing = missing_stress(tiles, key, stress_root)
        if missing:
            raise FileNotFoundError(f"{len(missing)} of {len(tiles)} training tiles lack a training-stress "
                                    f"image in {stress_root} or its stress1001 features (first "
                                    f"{data.tile_id(missing[0])}); stress_fraction {cfg['stress_fraction']} "
                                    "would draw them")
    ts = train.TileSet(tiles, key, paths.TEAM / "features",
                       None if a.overfit else stress_root,
                       cfg["stress_fraction"], cfg["seed"], fold_scheme=scheme)
    all_tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    val = dev_validator(cfg, build, all_tiles, key)  # before run.json: a refused validator leaves no run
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
        for k in ("cv_round", "epochs", "stop_epoch"):  # the scored fold, the LR schedule, where it stops
            if old_cfg.get(k) != cfg.get(k):
                raise ValueError(f"cannot resume {run_dir}: run.json records {k} {old_cfg.get(k)!r}, the "
                                 f"config has {cfg.get(k)!r}")
        rec = runlog.resume(run_dir)  # appends a segment; gpu_hours sums the segments
    else:
        base_sha = data.sha256(run_baseline_file(cfg))
        rec = runlog.start(run_dir, {**cfg, "overfit": a.overfit, "max_steps": a.max_steps,
                                     "encoder": ae.NAME, "baseline_sha256": base_sha})
    train.fit(cfg, ts, fold_heads, "cuda", run_dir, build=build,
              max_steps=a.max_steps or None, resume=a.resume, val=val)
    log = json.loads((run_dir / "loss_log.json").read_text())
    metrics = {"first_loss": log[0]["loss"], "last_loss": log[-1]["loss"]}
    if cfg.get("val_every") is not None:  # the selected epoch (optimistic there; see roadseg/devval.py)
        best = train.best_entry(json.loads((run_dir / train.EPOCH_LOG).read_text()))
        metrics.update({"best_epoch": best["epoch"], "best_a_k4": best["a_k4"]})
    runlog.finish(run_dir, rec, metrics)
    print("TRAIN_DONE", run_dir, "first", round(log[0]["loss"], 4), "last", round(log[-1]["loss"], 4))


if __name__ == "__main__":
    main()
