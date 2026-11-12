#!/usr/bin/env python3
"""What does each refinement step do? Two diagnostics for choosing wave-3 arms (DECISIONS D019).

transitions (CPU): per run, from the saved masks R/<run>/eval_dev/pred_k{K}/masks/<id>.png (K in
0,1,2,4,8) and
the manifest labels (label 3 = road, 0 = ignore), for each pair of consecutive AVAILABLE K, pooled over
tiles
and over valid (label != 0) pixels, overall and per domain:
  correct_to_wrong / wrong_to_correct: pixels whose (mask == road) agreement with the label flips, as
    counts and as
    shares of all valid pixels;
  skeleton recovery: of the Zhang skeleton pixels of the label road mask NOT covered by the earlier
    mask, the share
    covered by the later mask (the clDice-recall notion: staff skeleton_recall_hits); also the reverse,
      skeleton
    pixels covered earlier and lost later;
  tiles_A_lower: share of tiles whose staff quality A (cli/metrics.py image_counts + summarize, per
    tile) is lower
    at the later K than at the earlier K (tiles with no valid pixel are not scored);
  per K: pooled staff metrics, holes <= 16 px (scripts/pinholes.hole_stats), predicted/true skeleton
    length.
Pooled counts and A per K must equal report.json ordinary.<K>.overall (pinholes.report_check; counts
exact, A within
1e-9); a mismatch is recorded in the JSON as report_check MISMATCH and the exit status is 1. A K whose
mask directory
is absent or incomplete is recorded under missing_ks, never skipped silently. --limit (first N id-sorted
tiles)
skips the report check.

perturb (GPU): builds the refiner from R/<run>/run.json["config"] exactly as scripts/run_eval.py does
for a v2 arm
(roadseg.unrolled.builder), loads refiner_ema.safetensors, gets features and y0 from the frozen baseline
adapter
(the staff runner's path: baseline(image)), then state0 = model.initialize(f, y0); for sigma > 0 the
state is replaced
by state + sigma * std(state, per sample) * randn from a torch.Generator seeded 10000 + draw index; K
steps are run as
predict_tensor does and the mask is sigmoid(logits) >= 0.5 (the staff rule). Staff A is pooled over
tiles per
(sigma, K, draw). sigma = 0 is always run and must reproduce report.json ordinary.<K>.overall.quality
within 1e-4
(recorded under sigma0_check; exit status 1 on mismatch; skipped with --limit). Evaluation-only: never a
submission
path. Only dev manifests are accepted (a manifest named *holdout* is refused).

trainfit (GPU; P1 of docs/history/plans/2026-10-29-iterative-gain.md): staff A per K (0 = y0 >= 0, plus
--ks) on the tiles the refiner trained on (--split train: the Train tiles via train.TileSet with no stress /
flip / rot cache, y0 from the out-of-fold heads, train.oof_y0) or on dev (--split dev: as perturb, full-Train
H0 baseline y0), overall and per domain. `--split dev` is the positive control: A per K must be within 0.002
(absolute) of report.json ordinary.<K>.overall.quality or the exit status is 1 (the train numbers are then not
to be reported).

gt_injection (GPU; P3, a stability probe): for inject_at j in --inject-at and lambda in --lambdas the y fed to
step j is (1 - lambda) * y + lambda * 4 * (2 * road - 1) (road = label 3; ignore = background), plus one
setting at the tile's own mean |y0| logit scale; A of the injected y and of the step-k outputs up to max(ks),
pooled over dev tiles.

Usage: step_diagnostics.py transitions --runs-dir R --runs a,b --out OUT.json [--workers N] [--limit N]
       step_diagnostics.py perturb --run R/<run> --sigmas 0.25,0.5,1.0 --draws 3 --ks 1,2,4,8 --out
         OUT.json
       step_diagnostics.py trainfit --run R/<run> --split train|dev --ks 1,2,4,8 --out OUT.json
       step_diagnostics.py gt_injection --run R/<run> --inject-at 1,2,4 --lambdas 0.25,0.5,1.0 --out OUT.json
"""
import argparse
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

try:
    from scripts import _bootstrap, pinholes
except ImportError:
    import _bootstrap
    import pinholes
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, image_counts, summarize  # staff

from roadseg.runlog import git_state

_ = _bootstrap
KS = (0, 1, 2, 4, 8)
DOMAINS = ("rural", "urban")
QUALITY_TOL = 1e-9      # transitions: pooled A vs report.json (counts must also be exactly equal)
SIGMA0_TOL = 1e-4       # perturb: sigma=0 A vs report.json
CONTROL_TOL = 0.002     # trainfit --split dev: A per K vs report.json (absolute)
DRAW_SEED_BASE = 10_000
DEFAULT_MANIFEST = _bootstrap.REPO / "splits" / "manifests" / "dev.json"
FIELDS = list(Counts.__dataclass_fields__)


def refuse_holdout(manifest):
    if "holdout" in Path(manifest).name:
        raise ValueError(f"step_diagnostics reads dev only; refusing holdout manifest {manifest}")


def load_rows(manifest, limit):
    refuse_holdout(manifest)
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    return rows[:limit] if limit else rows


def mask_path(runs_dir, run, k, tile_id):
    return Path(runs_dir) / run / "eval_dev" / f"pred_k{k}" / "masks" / f"{tile_id}.png"


def available_ks(runs_dir, run, rows):
    """(ks with every tile mask present, {k: reason} for the others)."""
    ok, missing = [], {}
    for k in KS:
        have = sum(mask_path(runs_dir, run, k, r["id"]).exists() for r in rows)
        if have == len(rows):
            ok.append(k)
        else:
            missing[str(k)] = "absent" if have == 0 else f"incomplete: {have} of {len(rows)} masks"
    return ok, missing


def _load_mask(path):
    with Image.open(path) as im:
        return np.asarray(im) > 0


def tile_transitions(masks, labels):
    """Per-tile numbers for masks {k: bool array} (ascending k) against an integer label array."""
    valid, truth = labels != 0, labels == 3
    skel = skeletonize(truth, method="zhang")
    out = {"per_k": {}, "pairs": {}}
    for k, m in masks.items():
        c = asdict(image_counts(m.astype(np.float32), labels))
        out["per_k"][k] = {"counts": [c[f] for f in FIELDS], "holes": pinholes.hole_stats(m)[0],
                           "A": summarize(Counts(**c))["quality"] if c["valid"] else None}
    ks = list(masks)
    for a, b in zip(ks[:-1], ks[1:], strict=True):
        ma, mb = masks[a] & valid, masks[b] & valid
        ca, cb = ma == truth, mb == truth
        missed = skel & ~ma
        Aa, Ab = out["per_k"][a]["A"], out["per_k"][b]["A"]
        out["pairs"][(a, b)] = {
            "valid": int(valid.sum()), "c2w": int((ca & ~cb & valid).sum()),
            "w2c": int((~ca & cb & valid).sum()),
            "skel_missed": int(missed.sum()), "skel_recovered": int((missed & mb).sum()),
            "skel_hit": int((skel & ma).sum()), "skel_lost": int((skel & ma & ~mb).sum()),
            "scored": Aa is not None, "A_lower": bool(Aa is not None and Ab < Aa)}
    return out


def _work(args):
    runs_dir, run, ks, row = args
    with Image.open(row["label"]) as im:
        labels = np.asarray(im)
    masks = {k: _load_mask(mask_path(runs_dir, run, k, row["id"])) for k in ks}
    return run, row["domain"], tile_transitions(masks, labels)


def _share(n, d):
    return n / d if d else None


def aggregate_k(tiles, k):
    total = np.sum([t["per_k"][k]["counts"] for t in tiles], axis=0)
    s = summarize(Counts(**{f: int(v) for f, v in zip(FIELDS, total, strict=True)}))
    c = s["counts"]
    s["holes_le16"] = int(sum(t["per_k"][k]["holes"] for t in tiles))
    s["pred_over_true_skeleton"] = _share(c["predicted_skeleton"], c["true_skeleton"])
    s["n_tiles"] = len(tiles)
    return s


def aggregate_pair(tiles, pair):
    ps = [t["pairs"][pair] for t in tiles]
    n = lambda key: int(sum(p[key] for p in ps))  # noqa: E731
    scored = [p for p in ps if p["scored"]]
    return {"n_tiles": len(ps), "valid": n("valid"),
            "correct_to_wrong": n("c2w"), "wrong_to_correct": n("w2c"),
            "p_correct_to_wrong": _share(n("c2w"), n("valid")),
            "p_wrong_to_correct": _share(n("w2c"), n("valid")),
            "skeleton_missed_earlier": n("skel_missed"), "skeleton_recovered_later": n("skel_recovered"),
            "skeleton_recovery_share": _share(n("skel_recovered"), n("skel_missed")),
            "skeleton_hit_earlier": n("skel_hit"), "skeleton_lost_later": n("skel_lost"),
            "skeleton_loss_share": _share(n("skel_lost"), n("skel_hit")),
            "n_tiles_scored": len(scored), "tiles_A_lower": int(sum(p["A_lower"] for p in scored)),
            "tiles_A_lower_share": _share(sum(p["A_lower"] for p in scored), len(scored))}


def check_report(eval_dir, k, overall):
    """pinholes.report_check (counts exact) plus the A tolerance asked for here."""
    r = pinholes.report_check(eval_dir, k, overall)
    if r["status"] == "ok" and r["abs_diff"] > QUALITY_TOL:
        r["status"] = "MISMATCH"
    return r


def run_transitions(runs_dir, runs, manifest, workers, limit=None):
    rows = load_rows(manifest, limit)
    avail, jobs, out = {}, [], {}
    for run in runs:
        ks, missing = available_ks(runs_dir, run, rows)
        avail[run] = ks
        out[run] = {"eval_dir": str(Path(runs_dir) / run / "eval_dev"), "ks_used": ks, "missing_ks": missing,
                    "errors": [], "K": {}, "transitions": {}, "report_check": {}}
        if len(ks) < 1:
            out[run]["errors"].append("no K has a complete mask directory")
        jobs += [(runs_dir, run, ks, row) for row in rows if ks]
    results = {}
    t0 = time.time()
    with Pool(workers) as pool:
        for run, domain, res in pool.imap_unordered(_work, jobs, chunksize=2):
            results.setdefault(run, []).append({"domain": domain, **res})
    bad = []
    for run in runs:
        ks, o = avail[run], out[run]
        tiles = results.get(run, [])
        for scope in ("overall", *DOMAINS):
            sel = tiles if scope == "overall" else [t for t in tiles if t["domain"] == scope]
            if not sel:
                continue
            for k in ks:
                o["K"].setdefault(str(k), {})[scope] = aggregate_k(sel, k)
            for a, b in zip(ks[:-1], ks[1:], strict=True):
                o["transitions"].setdefault(f"{a}->{b}", {})[scope] = aggregate_pair(sel, (a, b))
        for k in ks:
            if limit:
                o["report_check"][str(k)] = {"status": "skipped_limit"}
                continue
            chk = check_report(o["eval_dir"], k, o["K"][str(k)]["overall"])
            o["report_check"][str(k)] = chk
            if chk["status"] != "ok":
                o["errors"].append(f"K={k}: report_check {chk['status']}")
                bad.append(f"{run} K={k} {chk['status']}")
    return {**git_state(), "manifest": str(manifest), "n_tiles": len(rows), "limit": limit,
            "workers": workers, "seconds": round(time.time() - t0, 1), "runs": out,
            "defs": "valid = label != 0; correct = (mask == road) == (label == 3); "
                    "skeleton = Zhang skeleton of label==3; pairs are consecutive available K"}, bad


# ---- perturb ------------------------------------------------------------------------------------

def step_masks(model, f, y0, ks, sigma=0.0, generator=None, inject=None):
    """{k: bool mask [B,1,H,W]} after k steps from initialize(f, y0), state optionally noised.

    sigma > 0: state += sigma * std(state over all its elements, per sample) * randn (needs a generator).
    Steps feed back the previous logits like cli/predict.py:predict_tensor; mask = sigmoid(logits) >= 0.5.
    inject: {j: Tensor or callable(y) -> Tensor}: the y fed to step j (1-based) is replaced by the tensor (or
    by the callable applied to the y step j would have received); the state is not reset. None = unchanged.
    """
    import torch
    inject = inject or {}
    bad = [j for j in inject if not 1 <= j <= max(ks)]
    if bad:
        raise ValueError(f"inject steps must lie in 1..max(ks)={max(ks)}, got {sorted(bad)}")
    out = {}
    with torch.inference_mode():
        state = model.initialize(f.clone(), y0.clone())
        if sigma > 0:
            if generator is None:
                raise ValueError("sigma > 0 needs a seeded torch.Generator")
            std = state.flatten(1).std(dim=1).view(-1, *([1] * (state.dim() - 1)))
            state = state + sigma * std * torch.randn(state.shape, generator=generator, device=state.device,
                                                      dtype=state.dtype)
        y = y0.clone()
        for t in range(1, max(ks) + 1):
            if t in inject:
                y = inject[t](y) if callable(inject[t]) else inject[t].clone()
            state, y = model.step(f.clone(), state, y)
            if t in ks:
                out[t] = (y.sigmoid() >= 0.5)
    return out


def _staff_counts(mask_bool, labels):
    c = asdict(image_counts(mask_bool.astype(np.float32), labels))
    return np.array([c[f] for f in FIELDS], dtype=np.int64)


def _quality(total):
    return summarize(Counts(**{f: int(v) for f, v in zip(FIELDS, total, strict=True)}))["quality"]


def _load_refiner(run_dir, feature_channels, device):
    """The run's refiner (EMA weights, eval mode), built from run.json["config"] as run_eval.py does."""
    from safetensors.torch import load_file

    from roadseg import unrolled
    run_dir = Path(run_dir)
    model = unrolled.builder(read_json(run_dir / "run.json")["config"], feature_channels)().to(device)
    weights = load_file(str(run_dir / "refiner_ema.safetensors"), device=str(device))
    model.load_state_dict(weights, strict=True)
    return model.eval()


def _rgb_wrap_loader(run_dir, loader):
    """Wrap `loader` in cli/submission/v2.py:RGBFeatures when the run's config has v2.rgb_readout on, the
    same wrap scripts/run_eval.py applies (its `rgb = bool(... .get("rgb_readout"))` / loader override).
    perturb/trainfit/gt_injection predate rgb_readout and never grew this: a v2.rgb_readout run's refiner
    expects features with the RGB tile concatenated on (RGBFeatures), but these loaders handed it the plain
    encoder-only adapter output, which model.initialize rejects with a channel-count mismatch (KL-127)."""
    config = read_json(Path(run_dir) / "run.json")["config"]
    if not config.get("v2", {}).get("rgb_readout"):
        return loader
    from submission.v2 import RGBFeatures  # staff cli/ on sys.path via _bootstrap
    inner = loader

    def wrapped(path, device):
        return RGBFeatures(inner(path, device))
    return wrapped


def _read_tile(row):
    with Image.open(row["image"]) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(row["label"]) as im:
        labels = np.asarray(im)
    return arr, labels


def run_perturb(run_dir, manifest, sigmas, draws, ks, limit, device, baseline_file=None, loader=None):
    import torch

    from roadseg.encoder_select import active_encoder
    run_dir = Path(run_dir)
    rows = load_rows(manifest, limit)
    loader = _rgb_wrap_loader(run_dir, loader or active_encoder.load_baseline)
    baseline_file = Path(baseline_file or active_encoder.BASELINE_FILE)
    base = loader(baseline_file, device)
    model = _load_refiner(run_dir, base.feature_channels, device)
    seeds = [DRAW_SEED_BASE + d for d in range(draws)]
    if 523 in seeds:
        raise ValueError("seed 523 is the staff stress seed")
    conditions = [(0.0, 0)] + [(s, d) for s in sigmas if s > 0 for d in range(draws)]
    gens = {c: torch.Generator(device=device).manual_seed(DRAW_SEED_BASE + c[1])
            for c in conditions if c[0] > 0}
    pooled = {c: {k: np.zeros(len(FIELDS), dtype=np.int64) for k in ks} for c in conditions}
    t0 = time.time()
    for row in rows:
        arr, labels = _read_tile(row)
        x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device)
        with torch.inference_mode():
            f, y0 = base(x)
        for c in conditions:
            masks = step_masks(model, f, y0, ks, sigma=c[0], generator=gens.get(c))
            for k in ks:
                pooled[c][k] += _staff_counts(masks[k][0, 0].cpu().numpy(), labels)
    result = {}
    for s in sorted({c[0] for c in conditions}):
        result[str(s)] = {}
        for k in ks:
            qs = [_quality(pooled[c][k]) for c in conditions if c[0] == s]
            sd = float(np.std(qs, ddof=1)) if len(qs) > 1 else None
            result[str(s)][str(k)] = {"A_mean": float(np.mean(qs)), "A_sd": sd, "A_draws": qs}
    check = {}
    for k in ks:
        want_path = run_dir / "eval_dev" / "report.json"
        if limit:
            check[str(k)] = {"status": "skipped_limit"}
            continue
        if not want_path.exists():
            check[str(k)] = {"status": "no_report"}
            continue
        ordinary = read_json(want_path)["ordinary"]
        if str(k) not in ordinary:
            check[str(k)] = {"status": "no_report_k"}
            continue
        want = ordinary[str(k)]["overall"]["quality"]
        got = result["0.0"][str(k)]["A_mean"]
        check[str(k)] = {"status": "ok" if abs(got - want) <= SIGMA0_TOL else "MISMATCH", "A": got,
                         "report_A": want, "abs_diff": abs(got - want)}
    return {**git_state(), "run": str(run_dir), "manifest": str(manifest), "n_tiles": len(rows),
            "limit": limit, "sigmas": sigmas, "draws": draws, "ks": ks, "draw_seeds": seeds,
            "baseline": str(baseline_file), "seconds": round(time.time() - t0, 1), "A": result,
            "sigma0_check": check,
            "note": "A = staff quality pooled over tiles; A_sd is over draws; sigma 0.0 is one run"}


# ---- trainfit (P1) and gt_injection (P3) ---------------------------------------------------------

def _pooled_quality(counts):
    """Staff quality of pooled counts, or None when no valid pixel was counted."""
    return _quality(counts) if counts[FIELDS.index("valid")] else None


def run_trainfit(run_dir, split, limit, ks, device, manifest=DEFAULT_MANIFEST, baseline_file=None,
                 loader=None, fold_heads=None, tiles=None, key=None):
    """P1: staff A of a trained refiner on the tiles it was trained on (split "train") or on dev, per K.

    K0 (mask = y0 >= 0) is always added to ks. split "train": the 2522 Train tiles through train.TileSet with
    no stress, flip or rotation cache; each tile's y0 is the out-of-fold head's (train.oof_y0, heads from
    gpu_checks._fold_heads), features from the cache. split "dev": images through the full-Train H0 baseline
    adapter, as run_perturb and scripts/run_eval.py do. Overall and per-domain A (domain from
    splits/roadseg_v1.csv). Dev is the positive control: its A per K must be within CONTROL_TOL (0.002,
    absolute) of report.json ordinary.<K>.overall.quality; res["control"]["failures"] lists the misses
    (skipped with limit). If dev does not reproduce report.json, the train numbers are not to be reported.
    """
    import torch

    from roadseg import data, train
    from roadseg.encoder_select import active_encoder
    if split not in ("train", "dev"):
        raise ValueError(f"split must be train or dev, got {split!r}")
    run_dir, ks = Path(run_dir), sorted({0, *ks})
    steps = [k for k in ks if k > 0]
    pooled = {d: {k: np.zeros(len(FIELDS), dtype=np.int64) for k in ks} for d in DOMAINS}

    def score(model, f, y0, labels, domain):
        masks = {0: y0 >= 0, **(step_masks(model, f, y0, steps) if steps else {})}
        for k in ks:
            pooled[domain][k] += _staff_counts(masks[k][0, 0].cpu().numpy(), labels)

    t0 = time.time()
    if split == "dev":
        rows = load_rows(manifest, limit)
        dev_loader = _rgb_wrap_loader(run_dir, loader or active_encoder.load_baseline)
        base = dev_loader(Path(baseline_file or active_encoder.BASELINE_FILE), device)
        model = _load_refiner(run_dir, base.feature_channels, device)
        n_tiles, source = len(rows), "full-Train H0 via the baseline adapter (active_encoder.load_baseline)"
        for row in rows:
            arr, labels = _read_tile(row)
            x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device)
            with torch.inference_mode():
                f, y0 = base(x)
            score(model, f, y0, labels, row["domain"])
    else:
        if tiles is None:
            tiles = [t for t in data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
                     if t.split == "train"]
        if limit:
            tiles = tiles[:limit]
        not_train = [t.name for t in tiles if t.split != "train"]
        if not_train:
            raise ValueError(f"trainfit split train reads Train tiles only; got non-Train {not_train[:3]}")
        if fold_heads is None:
            try:
                from scripts import gpu_checks
            except ImportError:
                import gpu_checks
            fold_heads = gpu_checks._fold_heads(device)
        from roadseg import paths
        ts = train.TileSet(tiles, key or active_encoder.cache_key(), paths.TEAM / "features",
                           stress_root=None, stress_fraction=0.0)
        rgb_on = train.needs_rgb(read_json(run_dir / "run.json")["config"])
        ts.rgb = rgb_on  # KL-127: an rgb_readout refiner needs the RGB tile too; H0 (oof_y0) never does
        n_tiles, source = len(tiles), "train.oof_y0: out-of-fold heads fold0/fold1 (gpu_checks._fold_heads)"
        model = None
        for i, t in enumerate(tiles):
            if rgb_on:
                f, labels, fold, rgb = ts[i][:4]
            else:
                f, labels, fold = ts[i][:3]
            f = f[None].to(device).float()
            if model is None:
                model = _load_refiner(run_dir, f.shape[1], device)
            with torch.inference_mode():
                # H0's fold heads read the plain encoder features (f), never the RGB-concatenated ones
                # -- rgb_readout is a refiner-only option (roadseg/v2.py), so y0 is computed before that.
                y0 = train.oof_y0(fold_heads, f, torch.tensor([fold]), labels.shape[-2:])
            model_f = f
            if rgb_on:
                from submission.v2 import with_rgb  # staff cli/ on sys.path via _bootstrap
                model_f = with_rgb(f, rgb[None].to(device).float())
            score(model, model_f, y0, labels.numpy(), t.domain)
    total = {k: sum(pooled[d][k] for d in DOMAINS) for k in ks}
    A = {"overall": {str(k): _pooled_quality(total[k]) for k in ks},
         **{d: {str(k): _pooled_quality(pooled[d][k]) for k in ks} for d in DOMAINS}}
    control = ({"status": "not_applicable", "failures": []} if split == "train" else
               _control(run_dir / "eval_dev" / "report.json", A["overall"], limit))
    return {**git_state(), "run": str(run_dir), "split": split, "n_tiles": n_tiles, "limit": limit, "ks": ks,
            "y0_source": source, "seconds": round(time.time() - t0, 1), "A": A, "control": control,
            "note": f"A = staff quality pooled over tiles; control tolerance {CONTROL_TOL} absolute"}


def _control(report_path, A, limit):
    """The dev positive control: every K's A against report.json ordinary.<K>.overall.quality."""
    if limit:
        return {"status": "skipped_limit", "failures": [], "checks": {}}
    if not report_path.exists():
        msg = f"no report.json at {report_path}: the control cannot run"
        return {"status": "no_report", "failures": [msg], "checks": {}}
    ordinary = read_json(report_path)["ordinary"]
    checks, failures = {}, []
    for k, got in A.items():
        if k not in ordinary:
            checks[k] = {"status": "no_report_k"}
            failures.append(f"K={k}: report.json has no ordinary.{k}; the control cannot check it")
            continue
        want = ordinary[k]["overall"]["quality"]
        ok = got is not None and abs(got - want) <= CONTROL_TOL
        checks[k] = {"status": "ok" if ok else "MISMATCH", "A": got, "report_A": want}
        if not ok:
            failures.append(f"K={k}: recomputed A {got:.4f} vs report.json {want:.4f} "
                            f"(tolerance {CONTROL_TOL})")
    status = "ok" if not failures else ("MISMATCH" if any(c["status"] == "MISMATCH" for c in checks.values())
                                        else "no_report_k")
    return {"status": status, "failures": failures, "checks": checks}


def inject_target(y, road, lam, scale):
    """(1 - lam) * y + lam * scale * (2 * road - 1): lam 1 is the GT at logit +-scale."""
    return (1 - lam) * y + lam * scale * (2 * road.to(y.dtype) - 1)


def gt_injection_tile(model, f, y0, labels, inject_ats, lambdas, ks):
    """Staff counts of one tile: {(j, setting): {"inj": counts, k: counts for k >= j}, "uninjected": {k: ..}}.

    setting is "lam<l>" (injected y = inject_target(y_in, road, l, 4)) or "y0scale" (lam 1 at the tile's own
    mean |y0| logit scale). road = labels == 3; label 0 (ignore) is background in the injected y, not scored.
    "inj" scores the injected y itself (mask y >= 0); k scores the step-k output after injecting at step j.
    """
    import torch
    road = torch.from_numpy(labels == 3).to(y0.device)[None, None]
    settings = [(f"lam{lam}", lam, 4.0) for lam in lambdas] + [("y0scale", 1.0, float(y0.abs().mean()))]
    res = {"uninjected": {k: _staff_counts(m[0, 0].cpu().numpy(), labels)
                          for k, m in step_masks(model, f, y0, ks).items()}}
    for j in inject_ats:
        for name, lam, scale in settings:
            seen = []

            def fn(y, lam=lam, scale=scale, seen=seen):
                seen.append(inject_target(y, road, lam, scale))
                return seen[0]
            masks = step_masks(model, f, y0, ks, inject={j: fn})
            res[(j, name)] = {"inj": _staff_counts((seen[0] >= 0)[0, 0].cpu().numpy(), labels),
                              **{k: _staff_counts(m[0, 0].cpu().numpy(), labels) for k, m in masks.items()
                                 if k >= j}}
    return res


def run_gt_injection(run_dir, manifest, inject_ats, lambdas, ks, limit, device, baseline_file=None,
                     loader=None):
    """P3 (a stability probe): feed the GT back as the answer at step j and measure how long it survives.

    For each inject_at j and lambda the y fed to step j is inject_target(y, road, lambda, 4); one more setting
    uses the tile's own mean |y0| as the logit scale. A is pooled over dev tiles: of the injected y itself
    ("injected") and of the step-k outputs k >= j up to max(ks); "A_uninjected" is the plain run. Dev only.
    """
    import torch

    from roadseg.encoder_select import active_encoder
    rows = load_rows(manifest, limit)
    ks = sorted(ks)
    baseline_file = Path(baseline_file or active_encoder.BASELINE_FILE)
    loader = _rgb_wrap_loader(run_dir, loader or active_encoder.load_baseline)
    base = loader(baseline_file, device)
    model = _load_refiner(run_dir, base.feature_channels, device)
    pooled, t0 = {}, time.time()
    for row in rows:
        arr, labels = _read_tile(row)
        x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].to(device)
        with torch.inference_mode():
            f, y0 = base(x)
        for key, cells in gt_injection_tile(model, f, y0, labels, inject_ats, lambdas, ks).items():
            for name, c in cells.items():
                acc = pooled.setdefault(key, {}).setdefault(name, np.zeros(len(FIELDS), dtype=np.int64))
                acc += c
    A = {}
    for key, cells in pooled.items():
        if key == "uninjected":
            continue
        j, name = key
        A.setdefault(str(j), {})[name] = {
            "injected": _pooled_quality(cells["inj"]),
            "k": {str(k): _pooled_quality(c) for k, c in cells.items() if k != "inj"}}
    return {**git_state(), "run": str(run_dir), "manifest": str(manifest), "n_tiles": len(rows),
            "limit": limit, "inject_ats": inject_ats, "lambdas": lambdas, "ks": ks,
            "seconds": round(time.time() - t0, 1),
            "A": A, "A_uninjected": {str(k): _pooled_quality(c) for k, c in pooled["uninjected"].items()},
            "note": "A = staff quality pooled over tiles; injected y = (1-lam)*y + lam*4*(2*road-1); "
                    "y0scale uses the tile's mean |y0|; ignore pixels are background in the injected y"}


def _ints(s):
    return [int(x) for x in s.split(",") if x]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("transitions")
    t.add_argument("--runs-dir", type=Path, required=True)
    t.add_argument("--runs", required=True, help="comma-separated run names")
    t.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--limit", type=int, default=None)
    q = sub.add_parser("perturb")
    q.add_argument("--run", type=Path, required=True)
    q.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    q.add_argument("--sigmas", default="0.25,0.5,1.0")
    q.add_argument("--draws", type=int, default=3)
    q.add_argument("--ks", default="1,2,4,8")
    q.add_argument("--out", type=Path, required=True)
    q.add_argument("--limit", type=int, default=None)
    q.add_argument("--device", default="cuda")
    q.add_argument("--baseline", type=Path, default=None)
    for name in ("trainfit", "gt_injection"):
        g = sub.add_parser(name)
        g.add_argument("--run", type=Path, required=True)
        g.add_argument("--ks", default="1,2,4,8")
        g.add_argument("--out", type=Path, required=True)
        g.add_argument("--limit", type=int, default=None)
        g.add_argument("--device", default="cuda")
        g.add_argument("--baseline", type=Path, default=None)
        g.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        if name == "trainfit":
            g.add_argument("--split", choices=("train", "dev"), required=True)
        else:
            g.add_argument("--inject-at", default="1,2,4")
            g.add_argument("--lambdas", default="0.25,0.5,1.0")
    a = p.parse_args(argv)
    if a.cmd == "trainfit":
        res = run_trainfit(a.run, a.split, a.limit, _ints(a.ks), a.device, a.manifest, a.baseline)
        bad, label = res["control"]["failures"], "POSITIVE CONTROL FAILED"
    elif a.cmd == "gt_injection":
        lambdas = [float(x) for x in a.lambdas.split(",") if x]
        res = run_gt_injection(a.run, a.manifest, _ints(a.inject_at), lambdas, _ints(a.ks), a.limit, a.device,
                               a.baseline)
        bad, label = [], ""
    elif a.cmd == "transitions":
        runs = [r for r in a.runs.split(",") if r]
        res, bad = run_transitions(a.runs_dir, runs, a.manifest, a.workers, a.limit)
        label = "REPORT MISMATCH"
        for run, o in res["runs"].items():
            print(run, "ks", o["ks_used"], "missing", o["missing_ks"], "errors", o["errors"])
    else:
        sigmas = [float(x) for x in a.sigmas.split(",") if x]
        res = run_perturb(a.run, a.manifest, sigmas, a.draws, _ints(a.ks), a.limit, a.device, a.baseline)
        bad = [f"K={k} {c['status']}" for k, c in res["sigma0_check"].items() if c["status"] == "MISMATCH"]
        label = "SIGMA0 MISMATCH"
    write_json(a.out, res)
    if bad:
        print(f"{label}:", ", ".join(bad), file=sys.stderr)
        sys.exit(1)
    print(f"DIAG_DONE {a.cmd} {a.out}")
    return res


if __name__ == "__main__":
    main()
