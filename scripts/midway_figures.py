#!/usr/bin/env python3
"""Midway-report figures from JSON artifacts (owner ruling 2026-10-29, DECISIONS D021) -> docs/figures/.

  midway_kcurve      quality A vs K, v1 (= v2s_base) / strip / kitchen: seed mean + min-max band over
                     seeds 11-13, the submitted model (strip s13) as its own line; right panel: staff
                     score per seed.
  screen_overview    per screen arm: d_s per seed (dots) and mean (bar), sorted by mean, coloured by the
                     verdict of scripts/screen_table.build_rows; placebo min-max band shaded; arms with
                     < 3 seeds hollow.
  step_diagnostics   (a) A vs K under z0 noise (perturb_v2s_{base,kitchen}_s11.json,
                     step_diagnostics.py perturb), (b) per-interval transitions (step_diagnostics.py
                     transitions JSON, --transitions).

Every plotted number is read from <runs>/<run>/eval_dev/report.json (+ screen_table's artifacts) or from those
two JSON files. A run or file that is absent is left out and named on stderr and in the figure footnote.
Each plot function returns (fig, data): `data` holds the arrays that were passed to matplotlib.
Usage: midway_figures.py [--only kcurve|screen|steps] [--runs $TEAM/runs] [--out-dir docs/figures]
                         [--transitions JSON] [--perturb-dir DIR]
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

try:
    from scripts import _bootstrap, k_curve, screen_table
    from scripts.results_tables import dig, read, report_path
except ImportError:
    import _bootstrap
    import k_curve
    import screen_table
    from results_tables import dig, read, report_path

_ = _bootstrap
SEEDS = (11, 12, 13)
KS = (0, 1, 2, 4, 8)
ARM_RUNS = {"v1": "v2s_base", "strip": "v2s_strip", "kitchen": "v2s_kitchen"}  # v2s_base = v1 retrain (D018)
SUBMITTED = ("strip", 13)
# Okabe-Ito colour-blind-safe palette
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "sky": "#56B4E9", "verm": "#D55E00",
      "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000", "grey": "#999999"}
ARM_COLOR = {"v1": OI["grey"], "strip": OI["blue"], "kitchen": OI["orange"]}
V = screen_table.Verdict
VERDICT_COLOR = {V.CONFIRMED: OI["green"], V.NOT_EXCLUDED: OI["sky"], V.REMOVABLE: OI["orange"],
                 V.FAILS: OI["verm"], V.INCOMPLETE: OI["grey"], V.DIAGNOSTIC: OI["purple"],
                 V.COMBO: OI["blue"], V.PLACEBO: OI["black"]}
SIGMA_COLOR = {"0.0": OI["black"], "0.25": OI["sky"], "0.5": OI["orange"], "1.0": OI["verm"]}
TRANS_ARMS = {"v1": "base", "kitchen": "kitchen"}  # arm label -> <arm> in v2s_<arm>_s<seed>


def run_of(arm, seed):
    return f"{ARM_RUNS[arm]}_s{seed}"


def n_tiles(runs):
    """Dev tiles evaluated: len(images) of the first v2s run's pred_k4/run.json that has one, else None."""
    for arm in ARM_RUNS:
        for s in SEEDS:
            st, rec = read(Path(runs) / run_of(arm, s) / "eval_dev" / "pred_k4" / "run.json")
            if st == "ok" and isinstance(rec.get("images"), list):
                return len(rec["images"])
    return None


def _n_text(runs):
    n = n_tiles(runs)
    return f"n = {n} dev tiles" if n else "n tiles: not available"


# --- 1. K curve -----------------------------------------------------------------------------------

def kcurve_data(runs):
    """{"curves": {arm: {K: {mean, lo, hi, n}}}, "submitted": {K: A}, "scores": {arm: {seed: score}},
    "missing": [run names without a report.json]}."""
    curves, scores, missing = {}, {}, []
    for arm in ARM_RUNS:
        names = [run_of(arm, s) for s in SEEDS]
        missing += [n for n in names if not k_curve.values(runs, n, "quality")]
        curves[arm] = k_curve.band(runs, names, "quality")
        scores[arm] = {}
        for s in SEEDS:
            st, rep = read(report_path(runs, run_of(arm, s)))
            if st == "ok" and isinstance(rep.get("score"), int | float):
                scores[arm][s] = float(rep["score"])
    sub = k_curve.values(runs, run_of(*SUBMITTED), "quality")
    return {"curves": curves, "submitted": sub, "scores": scores, "missing": sorted(missing)}


def plot_kcurve(runs):
    data = kcurve_data(runs)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for arm, b in data["curves"].items():
        if not b:
            continue
        ks = list(b)
        ax.plot(ks, [b[k]["mean"] for k in ks], "o-", color=ARM_COLOR[arm], lw=2,
                label=f"{arm} (seed mean, band = min-max over seeds 11-13)")
        ax.fill_between(ks, [b[k]["lo"] for k in ks], [b[k]["hi"] for k in ks], color=ARM_COLOR[arm],
                        alpha=0.25)
    if data["submitted"]:
        ks = list(data["submitted"])
        ax.plot(ks, list(data["submitted"].values()), "*--", color=OI["black"], ms=12, lw=1.2,
                label=f"submitted model (strip s{SUBMITTED[1]})")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel("K (refinement steps at evaluation)", fontsize=12)
    ax.set_ylabel("quality A (dev, staff metric, 0-1)", fontsize=12)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")
    ax.set_title("A vs K", fontsize=12)
    arms = list(ARM_RUNS)
    for i, arm in enumerate(arms):
        for s, v in data["scores"][arm].items():
            is_sub = (arm, s) == SUBMITTED
            bx.scatter([i + (s - 12) * 0.12], [v], color=ARM_COLOR[arm], s=90 if is_sub else 45,
                       marker="*" if is_sub else "o", edgecolor="black", zorder=3)
    bx.set_xticks(range(len(arms)), arms)
    bx.set_xlabel("arm (dots at seeds 11 / 12 / 13, left to right)", fontsize=11)
    bx.set_ylabel("staff score (dev, points)", fontsize=12)
    bx.grid(alpha=0.3)
    bx.set_title("score per seed (star = submitted model)", fontsize=12)
    note = (f"{_n_text(runs)}; seeds 11-13 per arm; v1 = v2s_base (bit-identical retrain of v1, D018); "
            f"submitted = {run_of(*SUBMITTED)}.")
    if data["missing"]:
        note += " Not included (no report.json): " + ", ".join(data["missing"]) + "."
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.text(0.01, 0.01, note, fontsize=8, ha="left")
    return fig, data


# --- 2. screen overview ---------------------------------------------------------------------------

def screen_data(runs):
    """Rows for the plot, from screen_table.build_rows: one dict per arm with at least one known d_s.
    d = the d_s that decides the verdict (fill16 for readout arms, staff score otherwise), known seeds only;
    "placebo_band" = (min, max) of the placebo arms' d; "no_d" = arms with no known d_s."""
    _base, rows = screen_table.build_rows(runs)
    out, no_d = [], []
    for r in rows:
        d = {s: x for s, x in zip(screen_table.SEEDS, r["d_rule"], strict=True) if screen_table.known(x)}
        if not d:
            no_d.append(r["arm"])
            continue
        out.append({"arm": r["arm"], "kind": r["kind"], "verdict": r["verdict"],
                    "label": screen_table.verdict_label(r), "d": d, "mean": sum(d.values()) / len(d),
                    "complete": len(d) == len(screen_table.SEEDS)})
    out.sort(key=lambda r: r["mean"])
    pl = [x for r in out if r["kind"] == "placebo" for x in r["d"].values()]
    return {"rows": out, "placebo_band": (min(pl), max(pl)) if pl else None, "no_d": sorted(no_d)}


def plot_screen(runs):
    data = screen_data(runs)
    rows = data["rows"]
    fig, ax = plt.subplots(figsize=(10, max(5.0, 0.3 * len(rows) + 1.8)))
    if data["placebo_band"]:
        ax.axvspan(*data["placebo_band"], color=OI["yellow"], alpha=0.35, zorder=0)
    ax.axvline(0, color="black", lw=0.8, zorder=1)
    for i, r in enumerate(rows):
        c = VERDICT_COLOR[r["verdict"]]
        ax.plot([0, r["mean"]], [i, i], color=c, lw=5, alpha=0.35, solid_capstyle="butt", zorder=2)
        xs = list(r["d"].values())
        ax.scatter(xs, [i] * len(xs), s=38, zorder=3, edgecolor=c, linewidth=1.5,
                   facecolor=c if r["complete"] else "white")
        ax.plot([r["mean"]], [i], "|", color="black", ms=11, mew=2, zorder=4)
    labels = [r["arm"] + (" (fill16)" if r["kind"] == "readout" else "")
              + ("" if r["complete"] else f"  [{r['label']}]") for r in rows]
    ax.set_yticks(range(len(rows)), labels, fontsize=8.5)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel("d_s = score(arm, s) - score(base, s), staff score points (dev)", fontsize=12)
    ax.set_ylabel("screen arm (sorted by mean d_s)", fontsize=12)
    ax.grid(axis="x", alpha=0.3)
    handles = [Patch(color=VERDICT_COLOR[v], label=v.value) for v in V
               if any(r["verdict"] is v for r in rows)]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec=OI["grey"],
                       label="hollow: fewer than 3 seeds"),
                Line2D([], [], marker="|", ls="", color="black", ms=11, mew=2, label="mean over seeds")]
    if data["placebo_band"]:
        handles.append(Patch(color=OI["yellow"], alpha=0.35, label="placebo min-max d_s (all seeds)"))
    ax.legend(handles=handles, fontsize=8.5, loc="lower right")
    note = (f"{_n_text(runs)}; one dot per seed (11, 12, 13) where the run exists. d_s is the staff-score "
            "difference except readout arms (smooth, icnr, convex, twostage), where it is the fill16 score "
            "difference, "
            "the d_s their verdict uses. Verdicts from scripts/screen_table.build_rows.")
    if data["no_d"]:
        note += " Not plotted (no readable d_s): " + ", ".join(data["no_d"]) + "."
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.01, _wrap(note, 150), fontsize=8, ha="left", va="bottom")
    return fig, data


def _wrap(text, width):
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


# --- 3. step diagnostics --------------------------------------------------------------------------

def perturb_data(perturb_dir):
    """{arm: {sigma: {K: {"mean": A_mean, "draws": A_draws}}}} for v1 (base) and kitchen from
    perturb_v2s_{base,kitchen}_s11.json; {"missing": [files]}."""
    out, missing = {}, []
    for arm, name in (("v1", "base"), ("kitchen", "kitchen")):
        path = Path(perturb_dir) / f"perturb_v2s_{name}_s11.json"
        st, rec = read(path)
        a = dig(rec, "A") if st == "ok" else None
        if not a:
            missing.append(path.name)
            continue
        out[arm] = {sg: {int(k): {"mean": v["A_mean"], "draws": v["A_draws"]} for k, v in by_k.items()}
                    for sg, by_k in sorted(a.items(), key=lambda kv: float(kv[0]))}
    return {"arms": out, "missing": missing}


def _split_run(name):
    m = re.fullmatch(r"v2s_(.+)_s(\d+)", name)
    return (m.group(1), int(m.group(2))) if m else (None, None)


def transitions_data(path):
    """{arm: {metric: {interval: {seed: value}}}} for the arms in TRANS_ARMS, metric in
    p_correct_to_wrong / p_wrong_to_correct / skeleton_recovery_share, overall scope; "runs" = run names
    used; "missing" = reason string if the file is absent or unreadable."""
    metrics = ("p_correct_to_wrong", "p_wrong_to_correct", "skeleton_recovery_share")
    out = {arm: {m: {} for m in metrics} for arm in TRANS_ARMS}
    if path is None:
        return {"arms": out, "runs": [], "missing": "no --transitions file"}
    st, rec = read(path)
    if st != "ok" or not isinstance(dig(rec, "runs"), dict):
        return {"arms": out, "runs": [], "missing": f"{path} {st}"}
    used = []
    for name, run in rec["runs"].items():
        base, seed = _split_run(name)
        arm = next((a for a, b in TRANS_ARMS.items() if b == base), None)
        if arm is None or not run.get("transitions"):
            continue
        used.append(name)
        for interval, by_scope in run["transitions"].items():
            for m in metrics:
                v = dig(by_scope, "overall", m)
                if v is not None:
                    out[arm][m].setdefault(interval, {})[seed] = v
    return {"arms": out, "runs": sorted(used), "missing": None}


def _interval_order(arms):
    ivs = {iv for a in arms.values() for m in a.values() for iv in m}
    return sorted(ivs, key=lambda s: tuple(int(x) for x in s.split("->")))


def plot_steps(runs, perturb_dir, transitions):
    pert, trans = perturb_data(perturb_dir), transitions_data(transitions)
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 6)
    axa = [fig.add_subplot(gs[0, 0:3]), fig.add_subplot(gs[0, 3:6])]
    for ax, arm in zip(axa, ("v1", "kitchen"), strict=True):
        ax.set_title(f"(a) z0 noise, {arm} s11", fontsize=11)
        ax.set_xlabel("K (refinement steps)", fontsize=11)
        ax.set_ylabel("quality A (dev, staff metric, 0-1)", fontsize=11)
        ax.grid(alpha=0.3)
        for sg, by_k in pert["arms"].get(arm, {}).items():
            ks = sorted(by_k)
            ax.plot(ks, [by_k[k]["mean"] for k in ks], "o-", color=SIGMA_COLOR.get(sg, OI["grey"]),
                    label=f"sigma = {sg}" + (" (no noise)" if float(sg) == 0 else " (mean of draws)"))
            for k in ks:
                d = by_k[k]["draws"]
                if len(d) > 1:
                    ax.scatter([k] * len(d), d, s=10, color=SIGMA_COLOR.get(sg, OI["grey"]), alpha=0.6,
                               zorder=3)
        ax.legend(fontsize=8.5, loc="lower right")
        ax.set_xticks(KS[1:])
    axb = [fig.add_subplot(gs[1, 2 * i:2 * i + 2]) for i in range(3)]
    panels = (("p_correct_to_wrong", "P(correct -> wrong)"), ("p_wrong_to_correct", "P(wrong -> correct)"),
              ("skeleton_recovery_share", "skeleton recovery"))
    ivs = _interval_order(trans["arms"])
    for ax, (m, title) in zip(axb, panels, strict=True):
        ax.set_title(f"(b) {title}", fontsize=11)
        ax.set_xlabel("K interval (steps from K_a to K_b)", fontsize=11)
        ax.set_ylabel("share of valid pixels" if m != "skeleton_recovery_share"
                      else "share of missed skeleton px recovered", fontsize=10)
        ax.grid(alpha=0.3)
        for arm in TRANS_ARMS:
            by_iv = trans["arms"][arm][m]
            xs = [i for i, iv in enumerate(ivs) if iv in by_iv]
            if not xs:
                continue
            mean = [sum(by_iv[ivs[i]].values()) / len(by_iv[ivs[i]]) for i in xs]
            ax.plot(xs, mean, "o-", color=ARM_COLOR[arm], label=f"{arm}")
            for i in xs:
                vals = list(by_iv[ivs[i]].values())
                ax.scatter([i] * len(vals), vals, s=12, color=ARM_COLOR[arm], alpha=0.6, zorder=3)
        ax.set_xticks(range(len(ivs)), [iv.replace("->", "→") for iv in ivs])
        if any(trans["arms"][a][m] for a in TRANS_ARMS):
            ax.legend(fontsize=8.5)
    note = f"{_n_text(runs)}. (a) perturb files: " + (", ".join(
        f"{a} (draws per noisy sigma: {max(len(v['draws']) for by_k in s.values() for v in by_k.values())})"
        for a, s in pert["arms"].items()) or "none") + "; dots = individual draws."
    if pert["missing"]:
        note += " Missing: " + ", ".join(pert["missing"]) + "."
    note += (" (b) runs included: " + (", ".join(trans["runs"]) or "none")
             + "; seed mean (line) with per-seed dots; per interval of consecutive evaluated K, not per step."
             + (f" Not available: {trans['missing']}." if trans["missing"] else ""))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.01, _wrap(note, 170), fontsize=8, ha="left", va="bottom")
    return fig, {"perturb": pert, "transitions": trans}


# --- CLI ------------------------------------------------------------------------------------------

def main(argv=None):
    from roadseg import paths
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=paths.TEAM / "runs")
    p.add_argument("--out-dir", type=Path, default=_bootstrap.REPO / "docs" / "figures")
    p.add_argument("--transitions", type=Path, default=None,
                   help="step_diagnostics.py transitions JSON (panel b); absent -> panel b empty")
    p.add_argument("--perturb-dir", type=Path, default=None,
                   help="dir with perturb_v2s_{base,kitchen}_s11.json (default <runs>/analysis_2026-10-28)")
    p.add_argument("--only", choices=("kcurve", "screen", "steps"), default=None)
    a = p.parse_args(argv)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    perturb_dir = a.perturb_dir or a.runs / "analysis_2026-10-28"
    figs = {"kcurve": ("midway_kcurve", lambda: plot_kcurve(a.runs)),
            "screen": ("screen_overview", lambda: plot_screen(a.runs)),
            "steps": ("step_diagnostics", lambda: plot_steps(a.runs, perturb_dir, a.transitions))}
    written = []
    for key, (stem, make) in figs.items():
        if a.only not in (None, key):
            continue
        fig, data = make()
        for ext in ("png", "pdf"):
            path = a.out_dir / f"{stem}.{ext}"
            fig.savefig(path, dpi=200)
            written.append(path)
        plt.close(fig)
        for k in ("missing", "no_d"):
            if data.get(k):
                print(f"{stem}: {k}: {data[k]}", file=sys.stderr)
    print("MIDWAY_FIGURES_DONE", *written, file=sys.stderr)
    return written


if __name__ == "__main__":
    main()
