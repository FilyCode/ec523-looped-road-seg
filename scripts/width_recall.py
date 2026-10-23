#!/usr/bin/env python3
"""E1: width-binned skeleton recall, tolerant recall and width ratio, with paired contrasts (CPU-only).

Reads, per run_eval out dir, pred_k{K}/masks/<id>.png (staff masks, prob >= 0.5) and report.json
(ablation, variant, checkpoint_sha256). Instruments (D011): GT road = label 3, valid = label != 0,
prediction = mask & valid. GT skeleton = Zhang skeleton of GT road; w2 = 2*EDT(GT road) at each
skeleton pixel (straight road of width w: w2 = w for even w, w+1 for odd w). Bins: narrow = w2 <= --narrow-max
(16), wide = w2 > --narrow-max. Per bin: sk (skeleton px), hit (skeleton px on the prediction; the staff
rule, bins sum to staff skeleton_recall_hits), hit2 (prediction within 2 px: binary_dilation(pred, disk(2))).
Width ratio = sum of 2*EDT(pred) over narrow hit px / sum of w2 over the same px (1 = right width).
Width-bin metrics that are undefined (empty pool) are None in the JSON, never 1.0. Pixel IoU and clDice are
the staff `summarize` values from staff Counts (staff `ratio` convention: an empty pool gives 1.0, clDice
0.0 for an empty prediction on a road tile), None only with no valid pixels. EDT treats the tile edge as
foreground, for GT and prediction alike.

Arms: --arm NAME=DIR[,DIR...], exactly two, first = arm1. Each dir's report.json gives `variant` and
`train_run` -> run.json config.seed; dirs are paired across arms by that seed (any order; results are labelled
s<seed>); unequal seed sets, a mixed-variant arm, two arms of one variant, a missing train_run, or variants
other than arm1 looped / arm2 avgpool (override: --expect-variants V1,V2) are refused. Contrasts per seed
(D013: paired tile bootstrap, 2000 draws, seed 7, one shared draw per tile set, pooled counts, 2.5/97.5
percentiles, None CI if any draw is undefined): per arm, the K1->K4 gain of narrow recall, narrow tolerant
recall, IoU, clDice; D_* = arm1 gain - arm2 gain; relative_reduction = 1 - arm2 gain / arm1 gain of narrow
recall (None if arm1 gain is 0), per seed and mean over seeds; K1 arm difference
(arm1 - arm2); with --ablation-arm
NAME=DIR,... (reset-state evals of the same models, paired to the normal dir of the same seed) per-arm
clDice loss at K4 (normal - reset) and the interaction (arm2 loss - arm1 loss). Then mean over seeds and the
sign rule "all seeds > 0". Tile bootstrap only; training-seed variability is shown by the per-seed values.
Usage: width_recall.py --arm main=D1,D2,D3 --arm avgpool=E1,E2,E3 --ks 1,4
       [--ablation-arm main=R1,R2,R3 --ablation-arm avgpool=S1,S2,S3] --manifest dev.json --out OUT.json
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, distance_transform_edt
from skimage.morphology import disk, skeletonize

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, image_counts, summarize  # staff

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
    """Pooled FIELDS-ordered vector -> metrics. Width-bin metrics are None where the pool is empty (D011);
    iou and cldice are the staff summarize values (staff `ratio` convention: empty pools give 1.0, clDice 0.0
    for an empty prediction on a road tile), None only when there are no valid pixels."""
    g = lambda f: float(v[IX[f]])  # noqa: E731
    staff = Counts(**{f: int(v[IX[f]]) for f in pb.FIELDS})
    s = summarize(staff) if staff.valid else {"road_iou": None, "cldice": None}
    return {"narrow_recall": _div(g("narrow_hit"), g("narrow_sk")),
            "narrow_recall_tol": _div(g("narrow_hit2"), g("narrow_sk")),
            "narrow_width_ratio": _div(g("narrow_w2_pred_sum"), g("narrow_w2_true_sum")),
            "wide_recall": _div(g("wide_hit"), g("wide_sk")),
            "wide_recall_tol": _div(g("wide_hit2"), g("wide_sk")),
            "iou": s["road_iou"], "cldice": s["cldice"]}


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


def dir_info(eval_dir):
    """{variant, seed, checkpoint_sha256, ablation} of an eval dir; the seed comes from report.json
    train_run -> that run.json config.seed. A missing or unreadable link is an error naming the dir."""
    d = Path(eval_dir)
    try:
        report = read_json(d / "report.json")
    except (OSError, ValueError) as e:
        raise ValueError(f"{d}: report.json unreadable ({e})") from e
    variant = report.get("variant")
    if not variant:
        raise ValueError(f"{d}: report.json has no variant")
    run = report.get("train_run")
    if not run:
        raise ValueError(f"{d}: report.json has no train_run (rerun run_eval with --train-run); "
                         "seed pairing needs the training seed")
    try:
        seed = int(read_json(Path(run))["config"]["seed"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{d}: train_run {run} unreadable or lacks config.seed ({e!r})") from e
    return {"dir": str(d), "variant": variant, "seed": seed, "checkpoint_sha256": checkpoint_sha256(d),
            "ablation": ablation_of(d)}


def _by_seed(name, dirs, role):
    infos = [dir_info(d) for d in dirs]
    seeds = [i["seed"] for i in infos]
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{role} arm {name}: duplicate training seeds {sorted(seeds)} in "
                         f"{[str(d) for d in dirs]}")
    return {i["seed"]: i for i in infos}


def collect(tasks, rows, narrow_max):
    """tasks: [(key, eval_dir, ks)] -> {key: {k: (n_tiles, len(FIELDS)) float64}}. One pass per tile: the
    label is read and skeletonised once, each mask once; nothing dense is kept between tiles."""
    out = {key: {k: [] for k in ks} for key, _, ks in tasks}
    for r in rows:
        with Image.open(r["label"]) as im:
            lab = np.asarray(im)
        sk_w2 = skeleton_w2(lab)
        for key, d, ks in tasks:
            for k in ks:
                with Image.open(Path(d) / f"pred_k{k}" / "masks" / f"{r['id']}.png") as im:
                    m = np.asarray(im) > 0  # staff mask = (prob >= 0.5) * 255
                c = tile_counts(m, lab, narrow_max, sk_w2)
                st = asdict(image_counts(m.astype(np.float32), lab))
                out[key][k].append([c[f] for f in WIDTH_FIELDS] + [st[f] for f in pb.FIELDS])
    return {key: {k: np.asarray(v, dtype=np.float64).reshape(len(rows), len(FIELDS)) for k, v in t.items()}
            for key, t in out.items()}


def contrast(terms, n_boot, seed, idx, combine=None):
    """terms: [(coef, counts array, metric name)] on the same tiles; stat = sum coef * metric(pooled),
    None if any term is undefined. Shares idx across every contrast of the same tile set (D013).
    combine, if given, replaces the signed sum: combine([metric per term]) -> float or None (None draws are
    counted in n_undefined)."""
    f = len(FIELDS)

    def stat(a):
        vals = [metrics(a[i * f:(i + 1) * f])[m] for i, (_, _, m) in enumerate(terms)]
        if any(v is None for v in vals):
            return None
        if combine is not None:
            return combine(vals)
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


def analyse(arms, manifest, ks, ablation_arms=None, narrow_max=16, n_boot=2000, seed=7, k_lo=1, k_hi=4,
            expect_variants=("looped", "avgpool")):
    """arms/ablation_arms: {name: [dir, ...]}; dirs are paired by training seed (report.json train_run ->
    run.json config.seed), in any order. arm1 = first arm, must be variant expect_variants[0], arm2 the second
    variant. Returns the JSON-able result; results are labelled s<seed>."""
    ablation_arms = ablation_arms or {}
    if len(arms) != 2:
        raise ValueError(f"contrasts need exactly two arms, got {sorted(arms)}")
    a1, a2 = list(arms)
    ks = sorted(set(ks))
    if not {k_lo, k_hi} <= set(ks):
        raise ValueError(f"--ks must include {k_lo} and {k_hi}, got {ks}")
    if ablation_arms and set(ablation_arms) != set(arms):
        raise ValueError(f"--ablation-arm names {sorted(ablation_arms)} must equal arm names {sorted(arms)}")
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    info = {("normal", n): _by_seed(n, v, "normal") for n, v in arms.items()}
    info.update({("reset", n): _by_seed(n, v, "reset-state") for n, v in ablation_arms.items()})
    seeds = sorted(info[("normal", a1)])
    for (role, n), per in info.items():
        if sorted(per) != seeds:
            raise ValueError(f"{role} arm {n} has training seeds {sorted(per)}, but {a1} has {seeds}; "
                             "arms must cover the same seed set")
    variants = {}
    for n in arms:
        vs = {i["variant"] for role in ("normal", "reset") if (role, n) in info
              for i in info[(role, n)].values()}
        if len(vs) != 1:
            raise ValueError(f"arm {n} mixes variants {sorted(vs)}")
        variants[n] = vs.pop()
    if variants[a1] == variants[a2]:
        raise ValueError(f"arms {a1} and {a2} are both variant {variants[a1]!r}")
    if (variants[a1], variants[a2]) != tuple(expect_variants):
        raise ValueError(f"arm1 {a1} is {variants[a1]!r}, arm2 {a2} is {variants[a2]!r}; expected "
                         f"{tuple(expect_variants)} (arm order sets the sign of every contrast; "
                         "--expect-variants overrides)")
    for (role, n), per in info.items():
        for sd, i in per.items():
            _check_ablation(i["dir"], NORMAL if role == "normal" else RESET)
            _check_masks(i["dir"], ks if role == "normal" else (k_hi,), rows)
            if role == "reset" and i["checkpoint_sha256"] != info[("normal", n)][sd]["checkpoint_sha256"]:
                raise ValueError(f"{i['dir']}: checkpoint differs from its normal pair "
                                 f"{info[('normal', n)][sd]['dir']} ({n} seed {sd}); the reset-state dir "
                                 "must evaluate the same model")
    tasks = [((role, n, sd), i["dir"], ks if role == "normal" else [k_hi])
             for (role, n), per in info.items() for sd, i in per.items()]
    tab = collect(tasks, rows, narrow_max)
    domains = [ALL] + sorted({r["domain"] for r in rows})
    sel = {dom: np.array([dom == ALL or r["domain"] == dom for r in rows]) for dom in domains}
    out = {**git_state(), "provenance": {f"{role}/{n}/s{sd}": i for (role, n), per in info.items()
                                         for sd, i in per.items()},
           "variants": variants, "seeds": seeds, "manifest": str(manifest), "ks": ks,
           "narrow_max": narrow_max,
           "n_boot": n_boot, "seed": seed, "k_lo": k_lo, "k_hi": k_hi, "n_tiles": len(rows),
           "limitation": LIMITATION, "metrics": {}, "contrasts": {}, "summary": {}}
    for (role, n, sd), t in tab.items():
        for k, arr in t.items():
            for dom in domains:
                out["metrics"][f"{role}/{n}/s{sd}/K{k}/{dom}"] = cell(arr[sel[dom]])
    gain_metrics = ("narrow_recall", "narrow_recall_tol", "iou", "cldice")
    for dom in domains:
        idx = draw_indices(int(sel[dom].sum()), n_boot, seed)

        def g(role, n, sd, k, dom=dom):
            return tab[(role, n, sd)][k][sel[dom]]

        per = {}
        for sd in seeds:
            c = {}
            for n in arms:  # per-arm gains and reset-state loss, on the same draws as the contrasts
                for metric in gain_metrics:
                    c[f"{n}/gain_{metric}_K{k_hi}_minus_K{k_lo}"] = contrast(
                        [(1, g("normal", n, sd, k_hi), metric), (-1, g("normal", n, sd, k_lo), metric)],
                        n_boot, seed, idx)
                if ablation_arms:
                    c[f"{n}/reset_cldice_loss_K{k_hi}"] = contrast(
                        [(1, g("normal", n, sd, k_hi), "cldice"), (-1, g("reset", n, sd, k_hi), "cldice")],
                        n_boot, seed, idx)
            for metric in gain_metrics:
                c[f"D_{metric}_K{k_hi}_minus_K{k_lo}"] = contrast(
                    [(1, g("normal", a1, sd, k_hi), metric), (-1, g("normal", a1, sd, k_lo), metric),
                     (-1, g("normal", a2, sd, k_hi), metric), (1, g("normal", a2, sd, k_lo), metric)],
                    n_boot, seed, idx)
            # spec E1 "30-70 % reduction": 1 - gain(arm2) / gain(arm1) of narrow recall, same draws; undefined
            # (None, counted in n_undefined) when the arm1 gain is 0
            c[f"relative_reduction_narrow_recall_K{k_hi}_minus_K{k_lo}"] = contrast(
                [(1, g("normal", n, sd, k), "narrow_recall") for n in (a1, a2) for k in (k_hi, k_lo)],
                n_boot, seed, idx,
                combine=lambda v: None if v[0] - v[1] == 0 else 1 - (v[2] - v[3]) / (v[0] - v[1]))
            for metric in ("narrow_recall", "iou", "cldice"):
                c[f"K{k_lo}_diff_{metric}"] = contrast(
                    [(1, g("normal", a1, sd, k_lo), metric), (-1, g("normal", a2, sd, k_lo), metric)],
                    n_boot, seed, idx)
            if ablation_arms:
                c[f"reset_interaction_cldice_loss_K{k_hi}"] = contrast(
                    [(1, g("normal", a2, sd, k_hi), "cldice"), (-1, g("reset", a2, sd, k_hi), "cldice"),
                     (-1, g("normal", a1, sd, k_hi), "cldice"), (1, g("reset", a1, sd, k_hi), "cldice")],
                    n_boot, seed, idx)
            for key, r in c.items():
                per.setdefault(key, []).append(r)
                out["contrasts"][f"{dom}/s{sd}/{key}"] = r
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
                   help="NAME=DIR[,DIR...] ordinary eval dirs, paired across arms by training seed")
    p.add_argument("--ablation-arm", type=parse_named, action="append", default=[],
                   help="NAME=DIR[,DIR...] reset-state eval dirs of the same models (paired by seed)")
    p.add_argument("--ks", default="1,4")
    p.add_argument("--narrow-max", type=int, default=16)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--expect-variants", default="looped,avgpool",
                   help="variants of arm1,arm2 (arm order sets the sign of every contrast)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    res = analyse(dict(a.arm), a.manifest, [int(k) for k in a.ks.split(",")], dict(a.ablation_arm) or None,
                  a.narrow_max, a.n_boot, a.seed, expect_variants=tuple(a.expect_variants.split(",")))
    write_json(a.out, res)
    print(f"wrote {a.out}: {len(res['metrics'])} metric cells, {len(res['contrasts'])} contrasts")
    for key, s in res["summary"].items():
        if key.startswith(f"{ALL}/") and "state" in s:
            print(key, s["state"], "mean", s["mean_of_seeds"])
    return res


if __name__ == "__main__":
    main()
