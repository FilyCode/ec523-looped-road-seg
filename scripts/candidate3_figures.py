#!/usr/bin/env python3
"""Figures comparing candidate 3 against midway, the shipped final, and candidate 1 (D066; post-leaderboard
check, docs/EXPERIMENT_GUIDE.md Part 8, docs/CANDIDATE3_SUMMARY.md, docs/HANDIN_CANDIDATES_COMPARISON.md).

Midway, candidate 1 and candidate 3 each have 3 seeds (11/12/13) -- midway's and candidate 1's predate this
session; candidate 3's were trained this session specifically to match the project's 3-seed standard. The
shipped final has no 3-seed version anywhere (trained once, on all data) and is shown as a single,
distinctly-styled line -- not averaged, because there is nothing to average. Reads only each run's own
eval_dev/report.json (midway, candidate 1, final) or eval_cv/report.json (candidate 3, scored on its
reserved fold 0, not dev). Writes <out-dir>/<stem>.png (dpi 200) and .pdf.

Usage: candidate3_figures.py [--out-dir docs/figures/candidate3]
"""
import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load(path):
    return json.loads(Path(path).read_text())


TEAM = Path("/projectnb/ec523kb/students/phitro/team_shared/runs")
SEEDS = (11, 12, 13)

# Okabe-Ito colorblind-safe palette, same convention as scripts/final_recipe_figures.py
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00"}

# (label, color, run-dir template, eval subfolder) -- eval subfolder differs for candidate 3 (scored on its
# reserved fold 0, not dev). Labels carry the fixed submission ordinal (D067,
# docs/HANDIN_CANDIDATES_COMPARISON.md "Submission history") -- candidate 1 here is the 4th submission
# (corrected), not the 3rd (original, already sent with the wrong recipe).
MULTISEED = {
    "midway": ("1st - Midway (v2s_strip)", OI["verm"], "v2s_strip_s{s}", "eval_dev"),
    "candidate1": ("4th - Candidate 1, corrected (train-only, e33)", OI["orange"],
                   "v2s_w9_tversky_lr5e4_hole2_v3l_s{s}", "eval_dev"),
    "candidate3": ("5th - Candidate 3 (folds 1-4, e21, fold 0)", OI["green"],
                   "cv5_w13_tversky_hole2_prog16_r0_e21_reserved_s{s}", "eval_cv"),
}
FINAL = ("2nd - Shipped final (all-data, e33) -- single seed, no replication", OI["blue"],
        "cv5_w10_final_tversky_e60s33_final", "eval_dev")

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def quality(overall):
    return 0.5 * overall["road_iou"] + 0.3 * overall["cldice"] + 0.2 * overall["boundary_iou"]


def report(run_dir_tmpl, eval_sub, seed=None):
    d = TEAM / (run_dir_tmpl.format(s=seed) if seed is not None else run_dir_tmpl)
    return load(d / eval_sub / "report.json")


def a_by_k_per_seed(run_dir_tmpl, eval_sub, seed):
    r = report(run_dir_tmpl, eval_sub, seed)
    return {int(k): quality(v["overall"]) for k, v in r["ordinary"].items()}


def mean(xs):
    return statistics.fmean(xs)


def save(fig, out_dir, stem):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{stem}.png", dpi=200)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def line_with_seeds(ax, ks, per_seed_vals, color, label):
    """Faint per-seed points, bold mean line -- same convention as scripts/final_recipe_figures.py."""
    for k, vals in zip(ks, per_seed_vals, strict=True):
        ax.scatter([k] * len(vals), vals, color=color, alpha=0.35, s=16, zorder=2)
    ax.plot(ks, [mean(v) for v in per_seed_vals], color=color, lw=2, marker="o", ms=5, label=label, zorder=3)


def fig_a_by_k(out_dir):
    """A vs K, standard K range (0,1,2,4,6,8 -- 6 missing for midway). 3-seed mean + faint per-seed points
    for midway/candidate1/candidate3; the shipped final is a single dashed line (no seeds to average)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for name, (label, color, run_tmpl, eval_sub) in MULTISEED.items():
        per_seed = [a_by_k_per_seed(run_tmpl, eval_sub, s) for s in SEEDS]
        ks = sorted(per_seed[0])
        line_with_seeds(ax, ks, [[d[k] for d in per_seed] for k in ks], color, label)
    label, color, run_tmpl, eval_sub = FINAL
    final_curve = a_by_k_per_seed(run_tmpl, eval_sub, None)
    ks = sorted(final_curve)
    ax.plot(ks, [final_curve[k] for k in ks], color=color, lw=2, ls="--", marker="D", ms=5, label=label,
           zorder=3)
    ax.set_xlabel("loop steps K")
    ax.set_ylabel("A = 0.5 IoU + 0.3 clDice + 0.2 BIoU")
    ax.set_xticks([0, 1, 2, 4, 6, 8])
    ax.set_title("Quality vs K -- solid + faint dots = 3-seed mean/spread; dashed = single seed (final)\n"
                "midway/candidate 1: dev (held-out); candidate 3: its reserved fold 0; final: dev (in-sample)")
    ax.legend(loc="center right", fontsize=8)
    save(fig, out_dir, "a_by_k_candidate3")


def fig_score_comparison(out_dir):
    """Score comparison, explicit about what each number is: genuine held-out (clean, now 3-seed mean with
    a min/max range bar where available), in-sample (contaminated, not a generalization claim), post-
    selection CV (recipe chosen partly on these folds), or the real external leaderboard (single real
    submission, never averaged)."""
    midway_scores = [report("v2s_strip_s{s}", "eval_dev", s)["score"] for s in SEEDS]
    cand1_scores = [report("v2s_w9_tversky_lr5e4_hole2_v3l_s{s}", "eval_dev", s)["score"] for s in SEEDS]
    cand3_scores = [report("cv5_w13_tversky_hole2_prog16_r0_e21_reserved_s{s}", "eval_cv", s)["score"]
                    for s in SEEDS]
    final_score = report(*FINAL[2:], None)["score"]

    def spread(scores):
        return mean(scores), min(scores), max(scores)

    rows = []  # (label, mean, lo, hi, kind, color)
    m, lo, hi = spread(midway_scores)
    rows.append((f"1st: Midway\n(dev, held-out,\n3-seed mean)", m, lo, hi, "clean", OI["verm"]))
    rows.append(("1st: Midway\n(leaderboard)", 45.32, None, None, "leaderboard", OI["verm"]))
    rows.append(("2nd: Final\n(dev, in-sample)", final_score, None, None, "contaminated", OI["blue"]))
    rows.append(("2nd: Final\n(CV, post-selection)", 57.926, 57.036, 59.343, "cv", OI["blue"]))
    rows.append(("2nd: Final\n(leaderboard)", 43.57, None, None, "leaderboard", OI["blue"]))
    m, lo, hi = spread(cand1_scores)
    rows.append(("4th: Candidate 1\ncorrected (dev,\nheld-out, 3-seed)", m, lo, hi, "clean", OI["orange"]))
    m, lo, hi = spread(cand3_scores)
    rows.append(("5th: Candidate 3\n(fold 0, held-out,\n3-seed mean)", m, lo, hi, "clean", OI["green"]))
    rows.append(("5th: Candidate 3\n(dev, partly\nin-sample, s11 only)", 60.864, None, None, "contaminated",
                OI["green"]))

    hatch = {"clean": None, "contaminated": "///", "cv": "..", "leaderboard": "xx"}
    fig, ax = plt.subplots(figsize=(11.5, 6))
    xs = range(len(rows))
    for x, (label, score, lo, hi, kind, color) in zip(xs, rows):
        ax.bar(x, score, width=0.7, color=color, hatch=hatch[kind], edgecolor="black", linewidth=0.6,
              alpha=0.85)
        if lo is not None:
            ax.errorbar([x], [score], yerr=[[score - lo], [hi - score]], color="black", capsize=4, lw=1.2)
        ax.text(x, score + 1.4, f"{score:.1f}", ha="center", fontsize=9)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([r[0] for r in rows], fontsize=8.5, rotation=20, ha="right")
    ax.set_ylabel("score (0-100)")
    ax.set_ylim(0, max(r[1] for r in rows) + 8)
    ax.set_title("Score type matters: solid = genuine held-out (error bar = min/max over 3 seeds where\n"
                "available), /// = in-sample, .. = post-selection CV (5-fold range), xx = real leaderboard"
                " (one real submission, never averaged)")
    save(fig, out_dir, "score_comparison_candidate3")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", default="docs/figures/candidate3")
    a = p.parse_args()
    fig_a_by_k(a.out_dir)
    fig_score_comparison(a.out_dir)
    print(f"wrote a_by_k_candidate3.{{png,pdf}}, score_comparison_candidate3.{{png,pdf}} to {a.out_dir}")


if __name__ == "__main__":
    main()
