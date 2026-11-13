#!/usr/bin/env python3
"""Label-free gates that keep road-free tiles empty, scored on the pooled staff score (probe only).

Rules, applied per tile to the saved masks pred_k1 / pred_k2 / pred_k4 / pred_stress_k4 (masks only):
  raw; small_T{16,64,256}: drop 8-connected components < T px; k0gate: empty output if the tile's pred_k0 mask
  has no road; anchor_d{0,8,32}: keep a component only if it touches the K0 mask dilated by d px
  (Euclidean; empty K0 removes everything); k0gate_T{256,1024,4096}: only on tiles with empty K0 drop
  components < T;
  area_A{256,1024}: clear a tile whose total road px < A; ORACLE_no_gt_road: clear tiles without GT road
  (uses labels, a ceiling only).
Scoring: staff image_counts / summarize / leaderboard_score, pooled over the manifest as
  scripts/postproc_sweep.py (whose remove_small_components, SETS, pooled and check_raw are reused); the raw
  rule must reproduce
  <eval_dir>/report.json, else nothing is written (not checked with --limit).
Strata (K4): (a) no GT road, (b) GT road and empty K0, (c) GT road and non-empty K0, overall and per domain.
  GT road = any pixel with label 3 (staff truth = labels == 3; valid = labels != 0; TP/FP are counted on valid
  pixels, as image_counts does). The empty-K0 flag is read from pred_k0 as scripts/strata.py does.
Stress: eval dirs hold no stress K0 mask (only pred_stress_k4). The stress tiles are the same ids and labels
  as the ordinary tiles with only the image perturbed, but its K0 was never saved, so the
  clean-image K0 is NOT substituted: K0-dependent rules leave the stress mask raw and carry
  stress_rule_not_applied=true. Label-free rules without K0 (small_T, area_A) and the oracle are applied.
Usage: empty_gates.py --eval-dir NAME=DIR ... --manifest splits/manifests/dev.json --out F.json
       [--workers N] [--limit N]
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

try:
    from scripts import _bootstrap
    from scripts import postproc_sweep as pp
except ImportError:
    import _bootstrap
    import postproc_sweep as pp
from common import load_manifest, write_json  # staff
from metrics import leaderboard_score  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
SETS, FIELDS = pp.SETS, pp.FIELDS
STRATA = ("no_gt_road", "gt_road_empty_k0", "gt_road_nonempty_k0")
ORACLE = "ORACLE_no_gt_road"


def anchor(mask, k0, d):
    """Components of mask (8-connected) that touch the K0 mask dilated by d px; all removed if K0 is empty."""
    if not k0.any() or not mask.any():
        return np.zeros_like(mask)
    near = ndimage.distance_transform_edt(~k0) <= d
    lab, n = ndimage.label(mask, structure=pp.EIGHT)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[near & mask])] = True
    keep[0] = False
    return keep[lab]


def rules():
    """[(name, needs_k0, fn(mask, k0, gt_road) -> mask)] in report order."""
    empty = np.zeros_like
    out = [("raw", False, lambda m, k, g: m)]
    out += [(f"small_T{t}", False, lambda m, k, g, t=t: pp.remove_small_components(m, t))
            for t in (16, 64, 256)]
    out += [("k0gate", True, lambda m, k, g: m if k.any() else empty(m))]
    out += [(f"anchor_d{d}", True, lambda m, k, g, d=d: anchor(m, k, d)) for d in (0, 8, 32)]
    out += [(f"k0gate_T{t}", True, lambda m, k, g, t=t: m if k.any() else pp.remove_small_components(m, t))
            for t in (256, 1024, 4096)]
    out += [(f"area_A{a}", False, lambda m, k, g, a=a: empty(m) if m.sum() < a else m) for a in (256, 1024)]
    out += [(ORACLE, False, lambda m, k, g: m if g else empty(m))]
    return out


def tp_fp_fn(mask, labels):
    """Pixel TP / FP / FN of mask against labels on the staff definition (pred & valid; truth = label 3)."""
    pred, truth = mask & (labels != 0), labels == 3
    return [int((pred & truth).sum()), int((pred & ~truth).sum()), int((truth & ~pred).sum())]


def _png(path):
    with Image.open(path) as im:
        return np.asarray(im)


def tile_job(args):
    """Per-rule counts of one tile: {rule: {set: counts}} plus K4 TP/FP/FN, changed-at-K4 and tile flags."""
    run, eval_dir, row = args
    labels, k0 = _png(row["label"]), _png(Path(eval_dir) / "pred_k0" / "masks" / f"{row['id']}.png") > 0
    gt_road = bool(((labels == 3) & (labels != 0)).any())
    masks = {s: _png(Path(eval_dir) / sub / "masks" / f"{row['id']}.png") > 0 for s, sub, *_ in SETS}
    cache, res = {}, {}
    for name, needs_k0, fn in rules():
        counts = {}
        for s, _sub, *_ in SETS:
            m = masks[s] if (s == "stress4" and needs_k0) else fn(masks[s], k0, gt_road)
            key = (s, m.tobytes())
            if key not in cache:
                cache[key] = pp._counts(m, labels)
            counts[s] = cache[key]
            if s == "k4":
                counts["k4_pixels"] = tp_fp_fn(m, labels)
                counts["k4_changed"] = bool((m != masks["k4"]).any())
        res[name] = counts
    return run, row["id"], {"domain": row["domain"], "gt_road": gt_road, "k0_empty": bool(not k0.any()),
                            "rules": res}


def stratum_of(tile):
    return STRATA[0] if not tile["gt_road"] else STRATA[1] if tile["k0_empty"] else STRATA[2]


def decompose(tiles, rule):
    """{group: {stratum|'all': {n, A_k4, tp, fp, fn, changed}}} for all/urban/rural, from per-tile data."""
    out = {}
    for group in ("all", "urban", "rural"):
        out[group] = {}
        for st in (*STRATA, "all"):
            sel = [t for t in tiles if group in ("all", t["domain"]) and st in ("all", stratum_of(t))]
            if not sel:
                out[group][st] = {"n": 0, "A_k4": None, "tp": 0, "fp": 0, "fn": 0, "changed": 0}
                continue
            tp, fp, fn = np.sum([t["rules"][rule]["k4_pixels"] for t in sel], axis=0).tolist()
            out[group][st] = {"n": len(sel), "tp": tp, "fp": fp, "fn": fn,
                              "A_k4": pp.pooled([t["rules"][rule]["k4"] for t in sel])["quality"],
                              "changed": sum(t["rules"][rule]["k4_changed"] for t in sel)}
    return out


def run_result(tiles):
    """Per-rule block for one run from its per-tile dicts."""
    res = {}
    for name, needs_k0, _fn in rules():
        sums = {s: pp.pooled([t["rules"][name][s] for t in tiles]) for s, *_ in SETS}
        a = {s: sums[s]["quality"] for s, *_ in SETS}
        res[name] = {"score": leaderboard_score(a["k1"], a["k2"], a["k4"], a["stress4"]), "A": a,
                     "stress_rule_not_applied": bool(needs_k0), "oracle": name == ORACLE,
                     "strata": decompose(tiles, name), "_sums": sums}
    return res


def run_gates(evals, manifest, workers, limit=None):
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    t0 = time.time()
    per = {run: [] for run, _ in evals}
    with Pool(workers) as pool:
        for run, _id, tile in pool.imap_unordered(tile_job, [(run, d, r) for run, d in evals for r in rows],
                                                   chunksize=2):
            per[run].append(tile)
    runs, bad = {}, []
    for run, d in evals:
        res = run_result(per[run])
        if not limit:  # check_raw reads sums[set]["T0_r0"]; the raw rule is that setting
            raw = {s: {"T0_r0": res["raw"]["_sums"][s]} for s, *_ in SETS}
            bad += pp.check_raw(run, d, raw, res["raw"]["score"])
        for v in res.values():
            del v["_sums"]
        runs[run] = {"eval_dir": str(d), "n_tiles": len(per[run]),
                     "strata_n": {st: sum(stratum_of(t) == st for t in per[run]) for st in STRATA},
                     "rules": res}
    return {**git_state(), "manifest": str(manifest), "n_tiles": len(rows), "limit": limit,
            "seconds": round(time.time() - t0, 1), "runs": runs}, bad


def markdown(result):
    """One row per rule, means over the runs: score, A at K1/K2/K4/stress, then per stratum (a no GT road,
    b GT road + empty K0, c GT road + non-empty K0) n, A_K4, FP px and tiles changed at K4."""
    runs = list(result["runs"])
    blocks = [result["runs"][r]["rules"] for r in runs]
    base = np.mean([b["raw"]["score"] for b in blocks])
    head = ["rule", "score", "d_raw", "A1", "A2", "A4", "Astress"]
    for st in ("a", "b", "c"):
        head += [f"{st}:n", f"{st}:A4", f"{st}:FP", f"{st}:chg"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in blocks[0]:
        score = np.mean([b[n]["score"] for b in blocks])
        tag = " (stress raw)" if blocks[0][n]["stress_rule_not_applied"] else ""
        cells = [n + tag, f"{score:.3f}", f"{score - base:+.3f}"]
        cells += [f"{np.mean([b[n]['A'][k] for b in blocks]):.4f}" for k in ("k1", "k2", "k4", "stress4")]
        for st in STRATA:
            g = [b[n]["strata"]["all"][st] for b in blocks]
            a4 = [x["A_k4"] for x in g if x["A_k4"] is not None]
            cells += [str(g[0]["n"]), f"{np.mean(a4):.4f}" if a4 else "n/a",
                      f"{np.mean([x['fp'] for x in g]):.0f}", f"{np.mean([x['changed'] for x in g]):.0f}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval-dir", action="append", required=True, help="NAME=DIR (repeatable)")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--limit", type=int, default=None, help="first N id-sorted tiles (skips the report check)")
    a = p.parse_args(argv)
    res, bad = run_gates([tuple(x.split("=", 1)) for x in a.eval_dir], a.manifest, a.workers, a.limit)
    if bad:
        print("RAW CHECK FAILED, nothing written:\n" + "\n".join(bad), file=sys.stderr)
        sys.exit(1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(a.out, res)
    print(markdown(res))
    return res


if __name__ == "__main__":
    main()
