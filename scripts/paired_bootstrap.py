#!/usr/bin/env python3
"""Paired tile bootstrap of A(4)-A(0), A(4)-A(1) on one eval dir, optionally vs another run's A(K).

Reads staff predict's masks/<id>.png (prob >= 0.5, the only thing image_counts uses), so the
probabilities need not be kept. Per-tile staff image_counts are computed once; each resample draws
tiles with replacement and pools counts with staff summarize. --compare OTHER:K_OTHER[:K_MAIN]
(K_MAIN default 4) adds A_main(K_MAIN) - A_other(K_OTHER) on the same resampled tiles.
Usage: paired_bootstrap.py --eval-dir DIR --manifest splits/manifests/dev.json [--compare OTHER_DIR:1]
"""
import argparse
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, image_counts, summarize  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
KS = (0, 1, 4)
LIMITATION = "plain tile bootstrap; spatial correlation not modelled"
BLOCK_LIMITATION = ("cluster bootstrap over abutment components (KL-004): neighbours resample together, "
                    "so the interval is wider and honest about spatial correlation. Still one training "
                    "run per arm, and components are only as good as the abutment matcher.")
FIELDS = [f.name for f in fields(Counts)]


def tile_counts(eval_dir, rows, k):
    """(n_tiles, n_fields) int64 array of staff per-tile counts for pred_k{k}."""
    out = []
    for row in rows:
        with Image.open(Path(eval_dir) / f"pred_k{k}" / "masks" / f"{row['id']}.png") as im:
            prob = (np.asarray(im) > 0).astype(np.float32)  # staff mask = (prob >= 0.5) * 255
        with Image.open(row["label"]) as im:
            labels = np.asarray(im)
        out.append([asdict(image_counts(prob, labels))[f] for f in FIELDS])
    return np.asarray(out, dtype=np.int64)


def quality(total):
    return summarize(Counts(**{f: int(v) for f, v in zip(FIELDS, total, strict=True)}))["quality"]


def _ci(diffs):
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return [float(lo), float(hi)]


def draw_indices(n, n_boot=2000, seed=7):
    """The one resample draw: id-sorted tiles, (n_boot, n) indices. Every statistic that must share draws
    (paired contrasts across K/models) is bootstrapped on these same indices."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def load_pairs(path):
    """Abutting tile pairs [(id, id)] from splits/abutment_v1.json (scripts/abutment.py output)."""
    return [(p["a"], p["b"]) for p in read_json(path)["pairs"]]


def blocks_of(ids, pairs):
    """Index blocks for the cluster bootstrap: one block per connected component of the abutment graph.

    KL-004: abutting tiles share ground, so resampling tiles independently treats correlated units as
    independent and makes every interval too narrow. Resampling whole components instead keeps
    neighbours together. Edges touching an id outside `ids` are dropped, so a component is always
    within the split being bootstrapped; an isolated tile is a block of one.
    """
    from roadseg import abutment
    pos = {t: i for i, t in enumerate(ids)}
    inside = [(a, b) for a, b in pairs if a in pos and b in pos]
    return [np.array([pos[t] for t in comp], dtype=np.int64)
            for comp in abutment.components(list(ids), inside)]


def block_draw_indices(blocks, n_boot=2000, seed=7):
    """Cluster bootstrap: draw len(blocks) blocks with replacement and concatenate their tile indices.

    Returns a list of index arrays, not a rectangular array -- blocks differ in size, so each draw holds
    a different number of tiles. That is fine for the pooled-count ratios A is built from, and it is what
    makes the interval honest: a draw that happens to take the 148-tile component twice really is a
    sample in which that neighbourhood counts twice.
    """
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(blocks), size=(n_boot, len(blocks)))
    return [np.concatenate([blocks[b] for b in row]) for row in pick]


def bootstrap_stat(counts, stat, n_boot=2000, seed=7, idx=None):
    """Paired tile bootstrap of stat(pooled counts). counts: (n_tiles, n_fields) rows in id-sorted tile order;
    stat: pooled 1-D counts -> float, or None when undefined. Draws on which stat is undefined are counted in
    n_undefined; lo/hi (2.5/97.5 percentiles of the draws, as _ci) are None if any draw is undefined, and
    point is None if the pooled statistic is. idx overrides the draws (default: draw_indices)."""
    counts = np.asarray(counts)
    n = len(counts)
    if idx is None:
        idx = draw_indices(n, n_boot, seed)
    point = stat(counts.sum(axis=0))
    draws = [stat(counts[i].sum(axis=0)) for i in idx]
    n_undefined = sum(d is None for d in draws)
    out = {"point": point, "mean": None, "lo": None, "hi": None, "n_tiles": n, "n_undefined": n_undefined}
    if n_undefined == 0:
        d = np.array(draws, dtype=float)
        out["mean"] = float(d.mean())
        out["lo"], out["hi"] = _ci(d)
    return out


def checkpoint_sha256(eval_dir):
    """Checkpoint hash from staff predict's pred_k4/run.json, else report.json."""
    eval_dir = Path(eval_dir)
    for f in (eval_dir / "pred_k4" / "run.json", eval_dir / "report.json"):
        if f.exists():
            return read_json(f)["checkpoint_sha256"]
    raise FileNotFoundError(f"no checkpoint_sha256 source (pred_k4/run.json or report.json) in {eval_dir}")


def ablation_of(eval_dir):
    """Staff runner --ablation of an eval dir: report.json "ablation", else staff pred_k4/run.json "ablation".

    A report.json without the key was written before 919360b, when run_eval had no --ablation and always
    ran "none"; such a report is read as "none". Recorded only: comparing different ablations is allowed
    (control 2c vs main is deliberate)."""
    eval_dir = Path(eval_dir)
    if (eval_dir / "report.json").exists():
        return read_json(eval_dir / "report.json").get("ablation", "none")  # missing key: pre-919360b -> none
    if (eval_dir / "pred_k4" / "run.json").exists():
        return read_json(eval_dir / "pred_k4" / "run.json")["ablation"]
    raise FileNotFoundError(f"no ablation source (report.json or pred_k4/run.json) in {eval_dir}")


def check_against_report(eval_dir, point, tol=1e-9):
    """Assert pooled full-set A per K in point equals report.json ordinary quality; warn if no report.json."""
    report = Path(eval_dir) / "report.json"
    if not report.exists():
        print(f"WARNING: {report} absent; pooled A not cross-checked")
        return
    ordinary = read_json(report)["ordinary"]
    for k in point:
        want = ordinary[str(k)]["overall"]["quality"]
        if abs(point[k] - want) > tol:
            raise AssertionError(
                f"K={k}: bootstrap pooled A={point[k]!r} != report.json ordinary quality={want!r}"
                f" (tol {tol}); manifest/eval-dir mismatch?")


def bootstrap(eval_dir, manifest, n_boot=2000, seed=7, compare=(), pairs_file=None):
    """compare: list of (other_eval_dir, k_other, k_main) -> out["comparisons"].

    pairs_file: abutment pairs JSON -> cluster bootstrap over components instead of tiles (KL-004).
    """
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    main_ks = sorted(set(KS) | {c[2] for c in compare})
    counts = {k: tile_counts(eval_dir, rows, k) for k in main_ks}
    n = len(rows)
    blocks = None
    if pairs_file:
        blocks = blocks_of([r["id"] for r in rows], load_pairs(pairs_file))
        idx = block_draw_indices(blocks, n_boot, seed)
    else:
        idx = draw_indices(n, n_boot, seed)
    qs = {k: np.array([quality(counts[k][i].sum(axis=0)) for i in idx]) for k in main_ks}
    point = {k: quality(counts[k].sum(axis=0)) for k in main_ks}
    check_against_report(eval_dir, point)
    out = {**git_state(), "checkpoint_sha256": checkpoint_sha256(eval_dir), "ablation": ablation_of(eval_dir),
           "n_tiles": n, "n_boot": n_boot,
           "seed": seed, "eval_dir": str(eval_dir), "manifest": str(manifest),
           "A": {str(k): point[k] for k in KS},
           "resample_unit": "abutment_component" if blocks else "tile",
           "pairs_file": str(pairs_file) if pairs_file else None,
           "n_blocks": len(blocks) if blocks else None,
           "largest_block": int(max(len(b) for b in blocks)) if blocks else None,
           "limitation": BLOCK_LIMITATION if blocks else LIMITATION}
    for name, hi_k, lo_k in (("A4_minus_A0", 4, 0), ("A4_minus_A1", 4, 1)):
        f = len(FIELDS)

        def diff(a, f=f):
            return quality(a[:f]) - quality(a[f:])

        r = bootstrap_stat(np.hstack([counts[hi_k], counts[lo_k]]), diff, n_boot, seed, idx=idx)
        out[name] = {"point": r["point"], "mean": r["mean"], "ci95": [r["lo"], r["hi"]]}
    if compare:
        out["comparisons"] = [compare_run(eval_dir, rows, idx, qs, point, *c) for c in compare]
    return out


def report_baseline(eval_dir):
    """baseline_sha256 from eval_dir/report.json; a comparison needs it, so a missing report.json raises."""
    report = Path(eval_dir) / "report.json"
    if not report.exists():
        raise FileNotFoundError(f"{report} absent; --compare needs report.json in both eval dirs")
    return read_json(report)["baseline_sha256"]


def compare_run(eval_dir, rows, idx, qs, point, other_dir, k_other, k_main):
    """A_main(k_main) - A_other(k_other) on the main run's resample indices idx (same tiles, same draws)."""
    base_main, base_other = report_baseline(eval_dir), report_baseline(other_dir)
    ab_main, ab_other = ablation_of(eval_dir), ablation_of(other_dir)
    c = tile_counts(other_dir, rows, k_other)
    other_point = quality(c.sum(axis=0))
    check_against_report(other_dir, {k_other: other_point})
    d = qs[k_main] - np.array([quality(c[i].sum(axis=0)) for i in idx])
    return {"point": point[k_main] - other_point, "mean": float(d.mean()), "ci95": _ci(d),
            "main_eval_dir": str(eval_dir), "other_eval_dir": str(other_dir),
            "k_main": k_main, "k_other": k_other, "A_main": point[k_main], "A_other": other_point,
            "main_checkpoint_sha256": checkpoint_sha256(eval_dir),
            "other_checkpoint_sha256": checkpoint_sha256(other_dir),
            "main_baseline_sha256": base_main, "other_baseline_sha256": base_other,
            "same_baseline": base_main == base_other,  # recorded, not enforced (H0' vs refiner differ)
            "main_ablation": ab_main, "other_ablation": ab_other,
            "same_ablation": ab_main == ab_other}  # recorded, not enforced (2c vs main differ on purpose)


def parse_compare(text):
    """'OTHER_DIR:K_OTHER[:K_MAIN]' -> (Path, k_other, k_main); K_MAIN defaults to 4."""
    parts = text.split(":")
    if len(parts) not in (2, 3):
        raise argparse.ArgumentTypeError(f"--compare wants OTHER_DIR:K_OTHER[:K_MAIN], got {text!r}")
    return Path(parts[0]), int(parts[1]), int(parts[2]) if len(parts) == 3 else 4


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--compare", type=parse_compare, action="append", default=[],
                   help="OTHER_EVAL_DIR:K_OTHER[:K_MAIN] (K_MAIN default 4); repeatable")
    p.add_argument("--blocks", type=Path, default=None,
                   help="abutment pairs JSON: resample whole components, not tiles (KL-004)")
    p.add_argument("--out", type=Path, default=None,
                   help="output path (default <eval-dir>/bootstrap.json); use it to keep both variants")
    a = p.parse_args(argv)
    res = bootstrap(a.eval_dir, a.manifest, a.n_boot, a.seed, a.compare, a.blocks)
    write_json(a.out or (a.eval_dir / "bootstrap.json"), res)
    print(f"resample unit: {res['resample_unit']}"
          + (f" ({res['n_blocks']} blocks, largest {res['largest_block']} tiles, "
             f"{res['n_tiles']} tiles)" if res["n_blocks"] else f" ({res['n_tiles']} tiles)"))
    for key in ("A4_minus_A0", "A4_minus_A1"):
        print(key, "mean %.4f  CI95 [%.4f, %.4f]" % (res[key]["mean"], *res[key]["ci95"]))
    for c in res.get("comparisons", []):
        print(f"A{c['k_main']}(main) - A{c['k_other']}({c['other_eval_dir']})",
              "mean %.4f  CI95 [%.4f, %.4f]" % (c["mean"], *c["ci95"]))
    print("note:", res["limitation"])
    return res


if __name__ == "__main__":
    main()
