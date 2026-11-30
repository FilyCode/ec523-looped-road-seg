#!/usr/bin/env python3
"""Report figures for the final recipe (frozen w9 Tversky/hole recipe, dev, seeds 11-13).

Usage: final_recipe_figures.py [--data-dir docs/results/final_recipe_w9] [--out-dir docs/figures/final]
                               [--only a_by_k,occlusion_by_k,...] [--holefill <json>]

Reads (read-only) only the committed copies in --data-dir: eval_reports/*.json (ordinary[K].overall),
stress_regions_w9_s1*.json, strata_w9_s1*.json, timing.json, cv_epoch_w9_cv_prog16_lr5e4_hole2_tversky.json.
Writes <out-dir>/<stem>.png (dpi 200) and <stem>.pdf for stems: a_by_k, occlusion_by_k, strata_gt_road,
feedback_components, cv_epoch, time_per_tile. Prints one RESULT line per headline number (unrounded, with n).
A = 0.5 road IoU + 0.3 clDice + 0.2 boundary IoU (dev). feedback_components gets panel c (frozen minus
no-feedback K4 gap, raw vs holes <= 16 px filled) from <data-dir>/holefill_pinholes_w9_nofb_untied.json
when that file exists, or from --holefill PATH; if neither exists the panel is omitted.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap

REPO = _bootstrap.REPO
SEEDS = (11, 12, 13)
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "sky": "#56B4E9", "verm": "#D55E00",
      "purple": "#CC79A7", "black": "#000000", "grey": "#999999"}
# one colour per model, used in every figure
MODELS = {
    "frozen": ("frozen (tied, feedback)", OI["blue"], "frozen_w9"),
    "nofb": ("retrained no feedback", OI["orange"], "retrained_nofb"),
    "untied": ("untied cores", OI["green"], "untied"),
    "onestep": ("one-step control", OI["purple"], "onestep_control"),
    "tt_nofb": ("test-time no feedback", OI["sky"], "intervention_no-mask-feedback"),
    "tt_reset": ("test-time state reset", OI["verm"], "intervention_reset-state"),
}
A_LABEL = "A = 0.5 IoU + 0.3 clDice + 0.2 BIoU (dev)"
STEM_ORDER = ("a_by_k", "occlusion_by_k", "strata_gt_road", "feedback_components", "cv_epoch",
              "time_per_tile")
HOLEFILL_FILE = "holefill_pinholes_w9_nofb_untied.json"
CV_FILE = "cv_epoch_w9_cv_prog16_lr5e4_hole2_tversky.json"
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def load(path):
    with open(path) as f:
        return json.load(f)


def quality(overall):
    return 0.5 * overall["road_iou"] + 0.3 * overall["cldice"] + 0.2 * overall["boundary_iou"]


def eval_path(data_dir, model, seed):
    return Path(data_dir) / "eval_reports" / f"{MODELS[model][2]}_s{seed}.json"


def a_by_k(data_dir):
    """{model: {K (int): [A per seed 11, 12, 13]}} from report['ordinary'][K]['overall']."""
    out = {}
    for model in MODELS:
        reps = [load(eval_path(data_dir, model, s)) for s in SEEDS]
        ks = sorted(int(k) for k in reps[0]["ordinary"])
        out[model] = {k: [quality(r["ordinary"][str(k)]["overall"]) for r in reps] for k in ks}
    return out


def feedback_gap(data_dir, k=4):
    """Per seed: frozen minus retrained-no-feedback at K: gap in A, weighted contribution of each component
    (0.5 dIoU, 0.3 dclDice, 0.2 dBIoU) and share = contribution / gap."""
    rows = []
    for s in SEEDS:
        fz = load(eval_path(data_dir, "frozen", s))["ordinary"][str(k)]["overall"]
        nf = load(eval_path(data_dir, "nofb", s))["ordinary"][str(k)]["overall"]
        w = {"IoU": 0.5 * (fz["road_iou"] - nf["road_iou"]), "clDice": 0.3 * (fz["cldice"] - nf["cldice"]),
             "BIoU": 0.2 * (fz["boundary_iou"] - nf["boundary_iou"])}
        gap = quality(fz) - quality(nf)
        rows.append({"seed": s, "gap": gap, "contrib": w, "share": {c: v / gap for c, v in w.items()}})
    return rows


def holefill_gap(path, k=4):
    """Per seed: frozen (w9) minus no-feedback at K for 'raw' and 'fill16' (holes <= 16 px filled): gap in
    A and weighted component contributions (0.5 dIoU, 0.3 dclDice, 0.2 dBIoU)."""
    runs = load(path)["runs"]
    rows = []
    for s in SEEDS:
        row = {"seed": s}
        for variant in ("raw", "fill16"):
            fz = runs[f"w9_s{s}"]["K"][str(k)]["overall"][variant]
            nf = runs[f"nofb_s{s}"]["K"][str(k)]["overall"][variant]
            row[variant] = {"gap": quality(fz) - quality(nf),
                            "contrib": {"IoU": 0.5 * (fz["road_iou"] - nf["road_iou"]),
                                        "clDice": 0.3 * (fz["cldice"] - nf["cldice"]),
                                        "BIoU": 0.2 * (fz["boundary_iou"] - nf["boundary_iou"])}}
        rows.append(row)
    return rows


def len_ratio_by_k(data_dir, model):
    """{K: [predicted/true skeleton pixels per seed]}."""
    reps = [load(eval_path(data_dir, model, s)) for s in SEEDS]
    return {int(k): [r["ordinary"][k]["overall"]["counts"]["predicted_skeleton"]
                     / r["ordinary"][k]["overall"]["counts"]["true_skeleton"] for r in reps]
            for k in reps[0]["ordinary"]}


def stress_regions(data_dir):
    """{(kind, cond, K, region): {'iou': [per seed], 'n': tiles}}; kind occlusion|shadow, cond stress|clean,
    region box|outside, road-bearing tiles."""
    reps = [load(Path(data_dir) / f"stress_regions_w9_s{s}.json")["metrics"] for s in SEEDS]
    out = {}
    for kind in ("occlusion", "shadow"):
        for cond in ("stress", "clean"):
            for region in ("box", "outside"):
                for k in (0, 1, 2, 4):
                    name = f"w9/{cond}/K{k}/{kind}/{region}/road_bearing"
                    if name not in reps[0]:
                        continue
                    ns = {m[name]["n_tiles"] for m in reps}
                    if len(ns) != 1:
                        raise ValueError(f"{name}: n_tiles differs across seeds: {ns}")
                    out[(kind, cond, k, region)] = {"iou": [m[name]["iou"] for m in reps], "n": ns.pop()}
    return out


def strata(data_dir):
    """Per seed: {(domain, empty_first_guess, gt_road): stratum dict}; n must agree across seeds."""
    per_seed = []
    for s in SEEDS:
        rows = load(Path(data_dir) / f"strata_w9_s{s}.json")["strata_by_gt_road"]
        per_seed.append({(r["domain"], r["empty_first_guess"], r["gt_road"]): r for r in rows})
    for key in per_seed[0]:
        ns = {d[key]["n"] for d in per_seed}
        if len(ns) != 1:
            raise ValueError(f"stratum {key}: n differs across seeds: {ns}")
    return per_seed


def mean(xs):
    return statistics.fmean(xs)


def save(fig, out_dir, stem, rect=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect) if rect else fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=200)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def line_with_seeds(ax, ks, per_seed_vals, color, label, ls="-", marker="o"):
    """Faint per-seed points, bold mean line. per_seed_vals: one list (per seed) per K."""
    for k, vals in zip(ks, per_seed_vals, strict=True):
        ax.scatter([k] * len(vals), vals, color=color, alpha=0.3, s=12, zorder=2)
    ax.plot(ks, [mean(v) for v in per_seed_vals], color=color, lw=2, ls=ls, marker=marker, ms=4, label=label,
            zorder=3)


def fig_a_by_k(data, out_dir):
    fig, (ax, axz) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for panel, zoom in ((ax, False), (axz, True)):
        for model, (label, color, _) in MODELS.items():
            ks = sorted(data[model])
            if zoom and model == "onestep":
                panel.scatter([1], [mean(data[model][1])], color=color, marker="D", s=40, zorder=4,
                              label="one-step control (K=1)")
                continue
            line_with_seeds(panel, ks, [data[model][k] for k in ks], color, label)
        panel.scatter([0], [mean(data["frozen"][0])], color="black", s=40, zorder=5,
                      label="H0 (K=0, first guess)")
        panel.set_xlabel("loop steps K")
        panel.set_xticks(sorted(data["frozen"]))
    ax.set_ylabel(A_LABEL)
    ax.set_title("a) full range (n = 3 seeds)")
    axz.set_ylim(0.52, 0.555)
    axz.set_title("b) zoom (faint = per seed, line = mean)")
    handles, labels = axz.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4)
    save(fig, out_dir, "a_by_k", rect=(0, 0.14, 1, 1))


def fig_occlusion(sr, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, kind in zip(axes, ("occlusion", "shadow"), strict=True):
        n = sr[(kind, "stress", 0, "box")]["n"]
        styles = (("stress", "box", OI["verm"], "-", "box, stressed image"),
                  ("clean", "box", OI["blue"], "--", "same box, clean image"),
                  ("stress", "outside", OI["grey"], ":", "outside box, stressed image"))
        for cond, region, color, ls, label in styles:
            ks = sorted(k for (kd, c, k, r) in sr if (kd, c, r) == (kind, cond, region))
            if not ks:
                continue
            line_with_seeds(ax, ks, [sr[(kind, cond, k, region)]["iou"] for k in ks], color, label, ls=ls)
        ax.set_xlabel("loop steps K")
        ax.set_title(f"{kind} boxes with GT road (n = {n} tiles, 3 seeds)")
        ax.set_xticks([0, 1, 2, 4])
    axes[0].set_ylabel("road IoU inside region (dev)")
    axes[1].legend(loc="center right")
    save(fig, out_dir, "occlusion_by_k")


def fig_strata(per_seed, out_dir):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    a_groups = [("rural", True, True), ("urban", True, True), ("rural", False, True), ("urban", False, True)]
    width = 0.38
    for i, (k, color) in enumerate(((0, OI["grey"]), (4, OI["blue"]))):
        for j, key in enumerate(a_groups):
            vals = [d[key]["A"][str(k)] for d in per_seed]
            x = j + (i - 0.5) * width
            ax1.bar(x, mean(vals), width, color=color, label=f"K={k}" if j == 0 else None)
            ax1.scatter([x] * 3, vals, color="black", alpha=0.4, s=10, zorder=3)
    ax1.set_xticks(range(len(a_groups)))
    ax1.set_xticklabels([f"{d}\nH0 {'empty' if e else 'non-empty'}\nn={per_seed[0][(d, e, g)]['n']}"
                         for d, e, g in a_groups])
    ax1.set_ylabel("A pooled per stratum (dev)")
    ax1.set_title("a) tiles with GT road, by H0 state (3 seeds)")
    ax1.legend()
    fp_groups = [("rural", True, False), ("urban", True, False)]
    for j, key in enumerate(fp_groups):
        vals = [d[key]["counts"]["4"]["union"] - d[key]["counts"]["4"]["intersection"] for d in per_seed]
        ax2.bar(j, mean(vals), 0.6, color=OI["verm"])
        ax2.scatter([j] * 3, vals, color="black", alpha=0.4, s=10, zorder=3)
    ax2.set_xticks(range(len(fp_groups)))
    ax2.set_xticklabels([f"{d}\nH0 empty, no GT road\nn={per_seed[0][(d, e, g)]['n']}"
                         for d, e, g in fp_groups])
    ax2.set_ylabel("false-positive pixels at K=4 (sum over tiles)")
    ax2.set_title("b) tiles without GT road (3 seeds)")
    save(fig, out_dir, "strata_gt_road")


def fig_feedback(gap_rows, ratios, out_dir, hole_rows=None):
    ncols = 3 if hole_rows else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.2))
    ax1, ax2 = axes[0], axes[1]
    comps = (("clDice", OI["green"]), ("IoU", OI["blue"]), ("BIoU", OI["orange"]))
    width = 0.25
    for i, (c, color) in enumerate(comps):
        xs = [j + (i - 1) * width for j in range(len(gap_rows))]
        ax1.bar(xs, [r["contrib"][c] for r in gap_rows], width, color=color, label=c)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(range(len(gap_rows)))
    ax1.set_xticklabels([f"seed {r['seed']}" for r in gap_rows])
    ax1.set_ylabel("weighted contribution to A gap (K=4)")
    ax1.set_title("a) frozen minus retrained no-feedback (n = 3 seeds)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    for model in ("frozen", "nofb"):
        ks = sorted(ratios[model])
        line_with_seeds(ax2, ks, [ratios[model][k] for k in ks], MODELS[model][1], MODELS[model][0])
    ax2.axhline(1, color="black", lw=0.8, ls="--", label="ratio = 1")
    ax2.set_xlabel("loop steps K")
    ax2.set_ylabel("predicted / true skeleton length")
    ax2.set_title("b) skeleton length ratio on dev (n = 3 seeds)")
    ax2.legend()
    if hole_rows:
        ax3 = axes[2]
        for j, row in enumerate(hole_rows):
            for i, variant in enumerate(("raw", "fill16")):
                x = j + (i - 0.5) * 0.4
                pos = neg = 0.0
                for c, color in comps:
                    v = row[variant]["contrib"][c]
                    bottom = pos if v >= 0 else neg
                    ax3.bar(x, v, 0.36, bottom=bottom, color=color,
                            hatch="//" if variant == "fill16" else None,
                            edgecolor="white", label=c if (j, i) == (0, 0) else None)
                    pos, neg = (pos + v, neg) if v >= 0 else (pos, neg + v)
                ax3.scatter([x], [row[variant]["gap"]], color="black", marker="_", s=300, zorder=4,
                            label="gap in A" if (j, i) == (0, 0) else None)
        ax3.axhline(0, color="black", lw=0.8)
        ax3.set_xticks([j + (i - 0.5) * 0.4 for j in range(len(hole_rows)) for i in (0, 1)])
        ax3.set_xticklabels([f"s{r['seed']}\n{v}" for r in hole_rows for v in ("raw", "filled")], fontsize=8)
        ax3.set_ylabel("weighted contribution to A gap (K=4)")
        ax3.set_title("c) raw vs holes <= 16 px filled (hatched), n = 3 seeds", fontsize=9)
        ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4)
    save(fig, out_dir, "feedback_components")


def fig_cv(cv, out_dir):
    eps = cv["epochs"]
    x = [e["epoch"] for e in eps]
    m = [e["mean"] for e in eps]
    se = [e["se"] for e in eps]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for f in range(cv["n_folds"]):
        ax.plot(x, [e["per_fold"][f] for e in eps], color=OI["grey"], alpha=0.35, lw=0.8,
                label="per fold" if f == 0 else None)
    ax.fill_between(x, [a - b for a, b in zip(m, se, strict=True)],
                    [a + b for a, b in zip(m, se, strict=True)], color=OI["blue"], alpha=0.25,
                    label="mean +- SE")
    ax.plot(x, m, color=OI["blue"], lw=2, label="mean over folds")
    marks = ((cv["recommended_epoch"], "one-SE rule", OI["green"]), (33, "shipped stop", OI["verm"]),
             (cv["argmax_epoch"], "argmax", OI["purple"]), (60, "last epoch", OI["black"]))
    for ep, label, color in marks:
        ax.axvline(ep, color=color, ls="--", lw=1.2, label=f"epoch {ep}: {label}")
    ax.set_xlabel("epoch")
    ax.set_ylabel("held-out A at K=4 (CV)")
    ax.set_title(f"CV held-out A_K4 vs epoch (n = {cv['n_folds']} folds)")
    ax.legend(loc="lower right")
    save(fig, out_dir, "cv_epoch")


def fig_time(timing, out_dir):
    ks = sorted(int(k) for k in timing)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    line_with_seeds(ax, ks, [timing[str(k)]["per_seed_median_s"] for k in ks], MODELS["frozen"][1],
                    "frozen: mean of per-seed medians")
    ax.set_xlabel("loop steps K")
    ax.set_ylabel("median seconds per tile")
    ax.set_title("Inference time per tile (n = 3 seeds; staff runner; GPU type not recorded)", fontsize=9)
    ax.legend()
    save(fig, out_dir, "time_per_tile")


def results(data, gap_rows, ratios, sr, ps, hole_rows=None):
    """Print the headline numbers (unrounded) with n."""
    def r(name, val, n):
        print(f"RESULT {name} = {val!r} (n={n} seeds)")
    for k in (0, 1, 4):
        r(f"frozen A{k} mean", mean(data["frozen"][k]), 3)
    r("onestep control A1 mean", mean(data["onestep"][1]), 3)
    r("retrained nofb A4 mean", mean(data["nofb"][4]), 3)
    r("frozen A4 per seed", data["frozen"][4], 3)
    r("untied A4 per seed", data["untied"][4], 3)
    for row in gap_rows:
        sh = row["share"]
        print(f"RESULT feedback gap K4 seed {row['seed']}: gap_A = {row['gap']!r}, "
              f"share clDice = {sh['clDice']!r}, "
              f"IoU = {sh['IoU']!r}, BIoU = {sh['BIoU']!r} (n=1 seed)")
    for row in hole_rows or []:
        for variant in ("raw", "fill16"):
            v = row[variant]
            print(f"RESULT hole-fill {variant} K4 seed {row['seed']}: gap_A = {v['gap']!r}, weighted IoU = "
                  f"{v['contrib']['IoU']!r}, clDice = {v['contrib']['clDice']!r}, BIoU = "
                  f"{v['contrib']['BIoU']!r} (n=1 seed)")
    for model in ("frozen", "nofb"):
        r(f"skeleton length ratio K4 {model} per seed", ratios[model][4], 3)
    occ = sr[("occlusion", "stress", 0, "box")]
    r(f"occlusion box IoU K0 mean (tiles {occ['n']})", mean(occ["iou"]), 3)
    r(f"occlusion box IoU K4 mean (tiles {occ['n']})", mean(sr[("occlusion", "stress", 4, "box")]["iou"]), 3)
    for key, name in ((("rural", True, True), "rural H0-empty GT-road"),
                      (("urban", True, True), "urban H0-empty GT-road")):
        r(f"{name} A0 -> A4 per seed (tiles {ps[0][key]['n']})",
          [(d[key]["A"]["0"], d[key]["A"]["4"]) for d in ps], 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(REPO / "docs/results/final_recipe_w9"))
    ap.add_argument("--out-dir", default=str(REPO / "docs/figures/final"))
    ap.add_argument("--only", default="", help="comma-separated stems; default all")
    ap.add_argument("--holefill", default=None, help="hole-fill json; default <data-dir>/" + HOLEFILL_FILE)
    args = ap.parse_args(argv)
    only = [s for s in args.only.split(",") if s] or list(STEM_ORDER)
    bad = sorted(set(only) - set(STEM_ORDER))
    if bad:
        ap.error(f"unknown stems {bad}; choose from {list(STEM_ORDER)}")
    d, out = args.data_dir, args.out_dir
    data = a_by_k(d)
    gap_rows = feedback_gap(d)
    ratios = {m: len_ratio_by_k(d, m) for m in ("frozen", "nofb")}
    sr = stress_regions(d)
    ps = strata(d)
    hf = Path(args.holefill) if args.holefill else Path(d) / HOLEFILL_FILE
    hole_rows = holefill_gap(hf) if hf.is_file() else None
    if args.holefill and hole_rows is None:
        ap.error(f"--holefill {hf} does not exist")
    results(data, gap_rows, ratios, sr, ps, hole_rows)
    if "a_by_k" in only:
        fig_a_by_k(data, out)
    if "occlusion_by_k" in only:
        fig_occlusion(sr, out)
    if "strata_gt_road" in only:
        fig_strata(ps, out)
    if "feedback_components" in only:
        fig_feedback(gap_rows, ratios, out, hole_rows)
    if "cv_epoch" in only:
        fig_cv(load(Path(d) / CV_FILE), out)
    if "time_per_tile" in only:
        fig_time(load(Path(d) / "timing.json"), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
