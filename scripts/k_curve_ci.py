#!/usr/bin/env python3
"""K-curve of A with block-bootstrap confidence intervals, from the tiles.npz of N seed runs.

Input: tiles.npz written by scripts/eval_long_k.py (per-tile staff Counts, [n_tiles, n_ks, n_fields]), one per
run (seed). A = 0.5 IoU + 0.3 clDice + 0.2 BIoU of the pooled counts (staff summarize "quality", which is what
report.json calls quality; paired_bootstrap.quality). Each bootstrap draw resamples whole abutment components
(KL-004: paired_bootstrap.blocks_of / block_draw_indices on splits/abutment_v1.json) and applies the SAME
tiles
to every run, every K and the --compare group, so differences are paired. Reported per K: mean over seeds of
A_K with its 95% CI and the seed spread (std, min, max of the per-seed pooled A_K), and per consecutive scored
pair the difference A_(K+1) - A_K with its CI. --compare RUN...: a second group (control); reports
mean_seeds A_arm(K) - mean_seeds A_control(K) per K with its CI.

Monotonicity verdict ("as K increases performance should increase"): PASS if for every K in 1..16 the CI lower
bound of A_(K+1) - A_K is >= -0.001 and the CI lower bound of A_32 - A_16 is >= -0.002; FAIL if any is below;
UNDETERMINED if a needed K is not in the runs (never PASS on missing data).

Usage: k_curve_ci.py --runs RUN/eval_dev_longk32/tiles.npz ... [--compare ...] [--out FILE] [--n-boot 2000]
"""
import argparse
from pathlib import Path

import numpy as np

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import write_json  # staff

from scripts import paired_bootstrap as pb

_ = _bootstrap
STEP_TOL = -0.001  # CI lower bound of A_(K+1) - A_K, K = 1..16
LONG_TOL = -0.002  # CI lower bound of A_32 - A_16
STEP_KS = range(1, 17)


def load_group(paths):
    """-> (counts [n_runs, n_tiles, n_ks, n_fields], ids, ks); every run must hold the same tiles and Ks."""
    counts, ids, ks = [], None, None
    for p in paths:
        with np.load(p) as z:
            if list(z["fields"]) != pb.FIELDS:
                raise ValueError(f"{p}: fields {list(z['fields'])} differ from the staff Counts fields")
            i, k = list(z["ids"]), list(z["ks"])
            if ids is None:
                ids, ks = i, k
            if i != ids or k != ks:
                raise ValueError(f"{p}: tile ids or Ks differ from the first run's")
            counts.append(z["counts"])
    return np.stack(counts), ids, [int(k) for k in ks]


def _quality_grid(c):
    """c [n_runs, n_ks, n_fields] pooled counts -> A [n_runs, n_ks]."""
    return np.array([[pb.quality(c[s, j]) for j in range(c.shape[1])] for s in range(c.shape[0])])


def _ci(d):
    lo, hi = pb._ci(d)
    return [lo, hi]


def curve(groups, ids, ks, pairs, n_boot=2000, seed=7):
    """groups: {name: counts [n_runs, n_tiles, n_ks, n_fields]}; the first is the main one."""
    blocks = pb.blocks_of(ids, pairs)
    idx = pb.block_draw_indices(blocks, n_boot, seed)
    point = {g: _quality_grid(c.sum(axis=1)) for g, c in groups.items()}  # [n_runs, n_ks]
    draws = {g: np.array([_quality_grid(c[:, i].sum(axis=1)).mean(axis=0) for i in idx])  # [n_boot, n_ks]
             for g, c in groups.items()}
    main = next(iter(groups))
    out = {"ks": ks, "n_tiles": len(ids), "n_runs": {g: int(c.shape[0]) for g, c in groups.items()},
           "n_boot": n_boot, "seed": seed, "n_blocks": len(blocks),
           "resample_unit": "abutment_component"}
    out["A"] = {str(k): {"mean": float(point[main][:, j].mean()), "ci95": _ci(draws[main][:, j]),
                         "seed_std": float(point[main][:, j].std(ddof=1)) if len(point[main]) > 1 else None,
                         "seed_min": float(point[main][:, j].min()),
                         "seed_max": float(point[main][:, j].max()),
                         "per_seed": [float(a) for a in point[main][:, j]]}
                for j, k in enumerate(ks)}
    out["diff"] = {}
    for j in range(len(ks) - 1):
        d = draws[main][:, j + 1] - draws[main][:, j]
        out["diff"][f"{ks[j + 1]}-{ks[j]}"] = {
            "mean": float(point[main][:, j + 1].mean() - point[main][:, j].mean()), "ci95": _ci(d)}
    for g in list(groups)[1:]:
        out.setdefault("vs", {})[g] = {str(k): {
            "mean": float(point[main][:, j].mean() - point[g][:, j].mean()),
            "ci95": _ci(draws[main][:, j] - draws[g][:, j])} for j, k in enumerate(ks)}
    out["verdict"] = verdict(ks, draws[main])
    return out


def _lower(ks, draws, hi, lo):
    j = {k: i for i, k in enumerate(ks)}
    return pb._ci(draws[:, j[hi]] - draws[:, j[lo]])[0]


def verdict(ks, draws):
    """PASS / FAIL / UNDETERMINED from draws [n_boot, n_ks] of the mean-over-seeds A_K (module docstring)."""
    need = set(STEP_KS) | {17, 32}
    missing = sorted(need - set(ks))
    if missing:
        return {"status": "UNDETERMINED", "reason": f"Ks {missing} not in the runs", "failed": []}
    failed = []
    for k in STEP_KS:
        lb = _lower(ks, draws, k + 1, k)
        if lb < STEP_TOL:
            failed.append({"diff": f"A{k + 1}-A{k}", "ci_lower": lb, "need": STEP_TOL})
    lb = _lower(ks, draws, 32, 16)
    if lb < LONG_TOL:
        failed.append({"diff": "A32-A16", "ci_lower": lb, "need": LONG_TOL})
    return {"status": "FAIL" if failed else "PASS", "reason": None, "failed": failed}


def print_table(res):
    print(f"runs {res['n_runs']}, {res['n_tiles']} tiles, {res['n_blocks']} blocks, {res['n_boot']} draws")
    print(f"{'K':>3} {'A mean':>8} {'CI95':>19} {'seed std':>9} {'dA vs K-1':>10} {'dA CI95':>19}")
    prev = None
    for k in res["ks"]:
        a = res["A"][str(k)]
        d = res["diff"].get(f"{k}-{prev}") if prev is not None else None
        std = f"{a['seed_std']:.4f}" if a["seed_std"] is not None else "n/a"
        dtxt = f"{d['mean']:+10.4f} [{d['ci95'][0]:+.4f},{d['ci95'][1]:+.4f}]" if d else ""
        print(f"{k:>3} {a['mean']:8.4f} [{a['ci95'][0]:.4f},{a['ci95'][1]:.4f}] {std:>9} {dtxt}")
        prev = k
    for g, rows in res.get("vs", {}).items():
        print(f"main minus {g}:")
        for k, r in rows.items():
            print(f"  K={k:>2} {r['mean']:+.4f} [{r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}]")
    v = res["verdict"]
    print(f"MONOTONICITY {v['status']}: need CI lower of A(K+1)-A(K) >= {STEP_TOL} for K=1..16 and of "
          f"A32-A16 >= {LONG_TOL}" + (f"; {v['reason']}" if v["reason"] else "")
          + "".join(f"; {f['diff']} lower {f['ci_lower']:+.4f}" for f in v["failed"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True, help="tiles.npz per seed run")
    p.add_argument("--compare", type=Path, nargs="*", default=[], help="tiles.npz of the control group")
    p.add_argument("--pairs", type=Path, default=_bootstrap.REPO / "splits" / "abutment_v1.json")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    groups = {}
    c, ids, ks = load_group(a.runs)
    groups["main"] = c
    if a.compare:
        c2, ids2, ks2 = load_group(a.compare)
        if ids2 != ids or ks2 != ks:
            raise ValueError("--compare runs hold different tiles or Ks than --runs")
        groups["compare"] = c2
    res = curve(groups, ids, ks, pb.load_pairs(a.pairs), a.n_boot, a.seed)
    res["runs"] = [str(x) for x in a.runs]
    res["compare"] = [str(x) for x in a.compare]
    print_table(res)
    if a.out:
        write_json(a.out, res)
    return res


if __name__ == "__main__":
    main()
