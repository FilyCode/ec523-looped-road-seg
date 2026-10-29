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

Usage: step_diagnostics.py transitions --runs-dir R --runs a,b --out OUT.json [--workers N] [--limit N]
       step_diagnostics.py perturb --run R/<run> --sigmas 0.25,0.5,1.0 --draws 3 --ks 1,2,4,8 --out
         OUT.json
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

def step_masks(model, f, y0, ks, sigma=0.0, generator=None):
    """{k: bool mask [B,1,H,W]} after k steps from initialize(f, y0), state optionally noised.

    sigma > 0: state += sigma * std(state over all its elements, per sample) * randn (needs a generator).
    Steps feed back the previous logits like cli/predict.py:predict_tensor; mask = sigmoid(logits) >= 0.5.
    """
    import torch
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
            state, y = model.step(f.clone(), state, y)
            if t in ks:
                out[t] = (y.sigmoid() >= 0.5)
    return out


def _staff_counts(mask_bool, labels):
    c = asdict(image_counts(mask_bool.astype(np.float32), labels))
    return np.array([c[f] for f in FIELDS], dtype=np.int64)


def _quality(total):
    return summarize(Counts(**{f: int(v) for f, v in zip(FIELDS, total, strict=True)}))["quality"]


def run_perturb(run_dir, manifest, sigmas, draws, ks, limit, device, baseline_file=None, loader=None):
    import torch
    from safetensors.torch import load_file

    from roadseg import active_encoder, unrolled
    run_dir = Path(run_dir)
    rows = load_rows(manifest, limit)
    cfg = read_json(run_dir / "run.json")["config"]
    loader = loader or active_encoder.load_baseline
    baseline_file = Path(baseline_file or active_encoder.BASELINE_FILE)
    base = loader(baseline_file, device)
    model = unrolled.builder(cfg, base.feature_channels)().to(device)
    weights = load_file(str(run_dir / "refiner_ema.safetensors"), device=str(device))
    model.load_state_dict(weights, strict=True)
    model.eval()
    seeds = [DRAW_SEED_BASE + d for d in range(draws)]
    if 523 in seeds:
        raise ValueError("seed 523 is the staff stress seed")
    conditions = [(0.0, 0)] + [(s, d) for s in sigmas if s > 0 for d in range(draws)]
    gens = {c: torch.Generator(device=device).manual_seed(DRAW_SEED_BASE + c[1])
            for c in conditions if c[0] > 0}
    pooled = {c: {k: np.zeros(len(FIELDS), dtype=np.int64) for k in ks} for c in conditions}
    t0 = time.time()
    for row in rows:
        with Image.open(row["image"]) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(row["label"]) as im:
            labels = np.asarray(im)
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
    a = p.parse_args(argv)
    if a.cmd == "transitions":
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
