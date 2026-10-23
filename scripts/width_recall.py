#!/usr/bin/env python3
"""E1: width-binned skeleton recall, tolerant recall and width ratio, with paired contrasts (CPU-only).

Reads, per run_eval out dir, pred_k{K}/masks/<id>.png (staff masks, prob >= 0.5) and report.json
(ablation, variant, checkpoint_sha256). Instruments (D011): GT road = label 3, valid = label != 0,
prediction = mask & valid. GT skeleton = Zhang skeleton of GT road; w2 = 2*EDT(GT road) at each
skeleton pixel (straight road of width w: w2 = w for even w, w+1 for odd w). Bins: narrow = w2 <= --narrow-max
(16), wide = w2 > --narrow-max. Per bin: sk (skeleton px), hit (skeleton px on the prediction; the staff
rule, bins sum to staff skeleton_recall_hits), hit2 (prediction within 2 px: binary_dilation(pred, disk(2))).
Width ratio = sum of 2*EDT(pred) over narrow hit px / sum of w2 over the same px (1 = right width).
Every undefined value is None in the JSON (never 1.0; the staff `ratio` convention is not used).
EDT treats the tile edge as foreground, for GT and prediction alike.

Arms: --arm NAME=DIR[,DIR...] (exactly two for the contrasts, first = arm1). Dirs are paired by position
(position = training seed, e.g. s11,s12,s13 as given); unequal counts are refused. Contrasts per seed pair
(D013: paired tile bootstrap, 2000 draws, seed 7, one shared draw per contrast, pooled counts, 2.5/97.5
percentiles, None CI if any draw is undefined): D_* = (arm1 K_hi - arm1 K_lo) - (arm2 K_hi - arm2 K_lo)
for narrow recall, narrow tolerant recall, IoU, clDice (K_lo=1, K_hi=4); K1 arm difference (arm1 - arm2 at
K=1); with --ablation-arm NAME=DIR,... (reset-state evals of the same models) the interaction
(clDice(normal K4) - clDice(reset K4)) for arm2 minus arm1. Then mean over seeds and the sign rule
"all seeds > 0". Tile bootstrap only; training-seed variability is shown by the per-seed values.
Usage: width_recall.py --arm main=D1,D2,D3 --arm avgpool=E1,E2,E3 --ks 1,4
       [--ablation-arm main=R1,R2,R3 --ablation-arm avgpool=S1,S2,S3] --manifest dev.json --out OUT.json
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt
from skimage.morphology import disk, skeletonize

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, write_json  # staff

from roadseg.runlog import git_state  # noqa: E402
from scripts import paired_bootstrap as pb  # noqa: E402
from scripts.paired_bootstrap import ablation_of, bootstrap_stat, checkpoint_sha256, draw_indices  # noqa: E402

_ = _bootstrap
WIDTH_FIELDS = ["narrow_sk", "narrow_hit", "narrow_hit2", "narrow_w2_true_sum", "narrow_w2_pred_sum",
                "wide_sk", "wide_hit", "wide_hit2"]
FIELDS = WIDTH_FIELDS + pb.FIELDS  # width counts, then staff Counts fields
IX = {f: i for i, f in enumerate(FIELDS)}
LIMITATION = "tile bootstrap per seed pair; training-seed variability reported as per-seed values, not pooled"
NORMAL, RESET = "none", "reset-state"
ALL = "all"


def skeleton_w2(labels):
    """(Zhang skeleton of GT road bool[H,W], w2 float[H,W] = 2*EDT(road) on skeleton pixels, 0 elsewhere)."""
    road = np.asarray(labels) == 3
    sk = skeletonize(road, method="zhang")
    w2 = np.where(sk, 2.0 * distance_transform_edt(road), 0.0)
    return sk, w2


def tile_counts(mask, labels, narrow_max=16, sk_w2=None):
    """Per-tile width-bin counts -> dict over WIDTH_FIELDS. mask: staff mask (nonzero = road);
    sk_w2: optional precomputed skeleton_w2(labels) (K-independent)."""
    labels = np.asarray(labels)
    pred = (np.asarray(mask) > 0) & (labels != 0)
    sk, w2 = skeleton_w2(labels) if sk_w2 is None else sk_w2
    near = binary_dilation(pred, structure=disk(2))
    narrow = sk & (w2 <= narrow_max)
    wide = sk & (w2 > narrow_max)
    n = lambda x: int(np.count_nonzero(x))  # noqa: E731
    nh = narrow & pred
    w2p = 2.0 * distance_transform_edt(pred) if nh.any() else None
    return {"narrow_sk": n(narrow), "narrow_hit": n(nh), "narrow_hit2": n(narrow & near),
            "narrow_w2_true_sum": float(w2[nh].sum()),
            "narrow_w2_pred_sum": float(w2p[nh].sum()) if nh.any() else 0.0,
            "wide_sk": n(wide), "wide_hit": n(wide & pred), "wide_hit2": n(wide & near)}


def _div(a, b):
    return a / b if b else None


def metrics(v):
    """Pooled FIELDS-ordered vector -> metrics; None where the pool is empty."""
    g = lambda f: float(v[IX[f]])  # noqa: E731
    p = _div(g("skeleton_precision_hits"), g("predicted_skeleton"))
    r = _div(g("skeleton_recall_hits"), g("true_skeleton"))
    cl = None if p is None or r is None else (2 * p * r / (p + r) if p + r else 0.0)
    return {"narrow_recall": _div(g("narrow_hit"), g("narrow_sk")),
            "narrow_recall_tol": _div(g("narrow_hit2"), g("narrow_sk")),
            "narrow_width_ratio": _div(g("narrow_w2_pred_sum"), g("narrow_w2_true_sum")),
            "wide_recall": _div(g("wide_hit"), g("wide_sk")),
            "wide_recall_tol": _div(g("wide_hit2"), g("wide_sk")),
            "iou": _div(g("intersection"), g("union")), "cldice": cl}


def cell(arr):
    """One pooled report cell with its n (tiles, skeleton px) and counts."""
    v = arr.sum(axis=0) if len(arr) else np.zeros(len(FIELDS))
    return {"n_tiles": int(len(arr)), "n_narrow_sk_px": int(v[IX["narrow_sk"]]),
            "n_wide_sk_px": int(v[IX["wide_sk"]]), "n_valid_px": int(v[IX["valid"]]),
            "counts": {f: (int(x) if f not in ("narrow_w2_true_sum", "narrow_w2_pred_sum") else float(x))
                       for f, x in zip(FIELDS, v, strict=True)},
            **metrics(v)}


def parse_named(text):
    """NAME=DIR[,DIR...] -> (name, [Path])."""
    name, sep, d = text.partition("=")
    dirs = [Path(x) for x in d.split(",") if x]
    if not sep or not name or not dirs:
        raise argparse.ArgumentTypeError(f"wants NAME=DIR[,DIR...], got {text!r}")
    return name, dirs


def _check_masks(eval_dir, ks, rows):
    for k in ks:
        d = Path(eval_dir) / f"pred_k{k}" / "masks"
        if not d.is_dir():
            raise FileNotFoundError(f"{eval_dir}: missing pred_k{k}/masks for K={k} ({d})")
        for r in rows:
            if not (d / f"{r['id']}.png").exists():
                raise FileNotFoundError(f"{eval_dir}: pred_k{k}/masks lacks tile {r['id']} for K={k}")


def _check_ablation(eval_dir, want):
    got = ablation_of(eval_dir)
    if got != want:
        raise ValueError(f"{eval_dir}: ablation {got!r}, but this role needs {want!r}")


def _sk_cache(rows):
    out = []
    for r in rows:
        with Image.open(r["label"]) as im:
            out.append(np.asarray(im))
    return out


def dir_table(eval_dir, rows, labels, sks, ks, narrow_max):
    """{k: (n_tiles, len(FIELDS)) float64 counts in id-sorted tile order}."""
    out = {}
    for k in ks:
        staff = pb.tile_counts(eval_dir, rows, k)
        wid = []
        for r, lab, sk in zip(rows, labels, sks, strict=True):
            with Image.open(Path(eval_dir) / f"pred_k{k}" / "masks" / f"{r['id']}.png") as im:
                m = np.asarray(im)
            c = tile_counts(m, lab, narrow_max, sk)
            wid.append([c[f] for f in WIDTH_FIELDS])
        out[k] = np.hstack([np.asarray(wid, dtype=np.float64).reshape(len(rows), len(WIDTH_FIELDS)),
                            staff.astype(np.float64)])
    return out


def contrast(terms, n_boot, seed, idx):
    """terms: [(coef, counts array, metric name)] on the same tiles; stat = sum coef * metric(pooled),
    None if any term is undefined. Shares idx across every contrast of the same tile set (D013)."""
    f = len(FIELDS)

    def stat(a):
        vals = [metrics(a[i * f:(i + 1) * f])[m] for i, (_, _, m) in enumerate(terms)]
        if any(v is None for v in vals):
            return None
        return sum(c * v for (c, _, _), v in zip(terms, vals, strict=True))

    r = bootstrap_stat(np.hstack([t[1] for t in terms]), stat, n_boot, seed, idx=idx)
    r["n_narrow_sk_px_by_term"] = [int(t[1][:, IX["narrow_sk"]].sum()) for t in terms]
    return r


def sign_summary(per_seed):
    """per_seed: list of contrast results; rule: all seed points > 0 (predicted sign positive)."""
    pts = [r["point"] for r in per_seed]
    if any(p is None for p in pts):
        return {"mean_of_seeds": None, "sign_rule": "all D_s > 0", "state": "undefined", "n_seeds": len(pts)}
    return {"mean_of_seeds": float(np.mean(pts)), "sign_rule": "all D_s > 0",
            "state": "all_positive" if all(p > 0 for p in pts) else "not_all_positive", "n_seeds": len(pts)}


def analyse(arms, manifest, ks, ablation_arms=None, narrow_max=16, n_boot=2000, seed=7, k_lo=1, k_hi=4):
    """arms/ablation_arms: {name: [dir, ...]} (position = training seed). Returns the JSON-able result."""
    ablation_arms = ablation_arms or {}
    if len(arms) != 2:
        raise ValueError(f"contrasts need exactly two arms, got {sorted(arms)}")
    a1, a2 = list(arms)
    counts = {len(v) for v in arms.values()}
    if len(counts) != 1:
        raise ValueError(f"arms have unequal numbers of dirs (paired by position = seed): "
                         f"{ {n: len(v) for n, v in arms.items()} }")
    n_seeds = counts.pop()
    ks = sorted(set(ks))
    if not {k_lo, k_hi} <= set(ks):
        raise ValueError(f"--ks must include {k_lo} and {k_hi}, got {ks}")
    if ablation_arms:
        if set(ablation_arms) != set(arms):
            raise ValueError(f"--ablation-arm names {sorted(ablation_arms)} must equal arm names "
                             f"{sorted(arms)}")
        if any(len(v) != n_seeds for v in ablation_arms.values()):
            raise ValueError("--ablation-arm dir counts must equal the arm dir counts (paired by position)")
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    for dirs in arms.values():
        for d in dirs:
            _check_ablation(d, NORMAL)
            _check_masks(d, ks, rows)
    for name, dirs in ablation_arms.items():
        for s, d in enumerate(dirs):
            _check_ablation(d, RESET)
            _check_masks(d, (k_hi,), rows)
            if checkpoint_sha256(d) != checkpoint_sha256(arms[name][s]):
                raise ValueError(f"{d}: checkpoint differs from its normal pair {arms[name][s]} "
                                 f"({name} position {s}); the reset-state dir must evaluate the same model")
    labels = _sk_cache(rows)
    sks = [skeleton_w2(lab) for lab in labels]
    tab = {}
    for name, dirs in arms.items():
        for s, d in enumerate(dirs):
            tab[("normal", name, s)] = dir_table(d, rows, labels, sks, ks, narrow_max)
    for name, dirs in ablation_arms.items():
        for s, d in enumerate(dirs):
            tab[("reset", name, s)] = dir_table(d, rows, labels, sks, [k_hi], narrow_max)
    prov = {f"{role}/{name}/{s}": {"dir": str(d), "checkpoint_sha256": checkpoint_sha256(d),
                                   "ablation": ablation_of(d)}
            for role, group in (("normal", arms), ("reset", ablation_arms)) for name, dirs in group.items()
            for s, d in enumerate(dirs)}
    domains = [ALL] + sorted({r["domain"] for r in rows})
    sel = {dom: np.array([dom == ALL or r["domain"] == dom for r in rows]) for dom in domains}
    out = {**git_state(), "provenance": prov, "arms": {n: [str(d) for d in v] for n, v in arms.items()},
           "ablation_arms": {n: [str(d) for d in v] for n, v in ablation_arms.items()},
           "manifest": str(manifest), "ks": ks, "narrow_max": narrow_max, "n_boot": n_boot, "seed": seed,
           "k_lo": k_lo, "k_hi": k_hi, "n_tiles": len(rows), "limitation": LIMITATION,
           "metrics": {}, "contrasts": {}, "summary": {}}
    for (role, name, s), t in tab.items():
        for k, arr in t.items():
            for dom in domains:
                out["metrics"][f"{role}/{name}/{s}/K{k}/{dom}"] = cell(arr[sel[dom]])
    for dom in domains:
        idx = draw_indices(int(sel[dom].sum()), n_boot, seed)

        def g(role, name, s, k, dom=dom):
            return tab[(role, name, s)][k][sel[dom]]

        per = {}
        for s in range(n_seeds):
            c = {}
            for metric in ("narrow_recall", "narrow_recall_tol", "iou", "cldice"):
                c[f"D_{metric}_K{k_hi}_minus_K{k_lo}"] = contrast(
                    [(1, g("normal", a1, s, k_hi), metric), (-1, g("normal", a1, s, k_lo), metric),
                     (-1, g("normal", a2, s, k_hi), metric), (1, g("normal", a2, s, k_lo), metric)],
                    n_boot, seed, idx)
            for metric in ("narrow_recall", "iou", "cldice"):
                c[f"K{k_lo}_diff_{metric}"] = contrast(
                    [(1, g("normal", a1, s, k_lo), metric), (-1, g("normal", a2, s, k_lo), metric)],
                    n_boot, seed, idx)
            if ablation_arms:
                c[f"reset_interaction_cldice_loss_K{k_hi}"] = contrast(
                    [(1, g("normal", a2, s, k_hi), "cldice"), (-1, g("reset", a2, s, k_hi), "cldice"),
                     (-1, g("normal", a1, s, k_hi), "cldice"), (1, g("reset", a1, s, k_hi), "cldice")],
                    n_boot, seed, idx)
            for key, r in c.items():
                per.setdefault(key, []).append(r)
                out["contrasts"][f"{dom}/seed{s}/{key}"] = r
        for key, rs in per.items():
            if key.startswith("D_") or key.startswith("reset_interaction"):
                out["summary"][f"{dom}/{key}"] = sign_summary(rs)
            else:
                pts = [r["point"] for r in rs]
                out["summary"][f"{dom}/{key}"] = {
                    "mean_of_seeds": None if any(p is None for p in pts) else float(np.mean(pts)),
                    "n_seeds": len(pts)}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", type=parse_named, action="append", required=True,
                   help="NAME=DIR[,DIR...] ordinary eval dirs, paired across arms by position = seed")
    p.add_argument("--ablation-arm", type=parse_named, action="append", default=[],
                   help="NAME=DIR[,DIR...] reset-state eval dirs of the same models, same order")
    p.add_argument("--ks", default="1,4")
    p.add_argument("--narrow-max", type=int, default=16)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = analyse(dict(a.arm), a.manifest, [int(k) for k in a.ks.split(",")], dict(a.ablation_arm) or None,
                  a.narrow_max, a.n_boot, a.seed)
    write_json(a.out, res)
    print(f"wrote {a.out}: {len(res['metrics'])} metric cells, {len(res['contrasts'])} contrasts")
    for key, s in res["summary"].items():
        if key.startswith(f"{ALL}/") and "state" in s:
            print(key, s["state"], "mean", s["mean_of_seeds"])
    return res


if __name__ == "__main__":
    main()
