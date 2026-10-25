#!/usr/bin/env python3
"""Quality, road_iou, cldice and boundary_iou vs K from the eval report.json files ->
docs/figures/k_curve.{png,pdf}, plus docs/figures/k_time.png (seconds per tile vs K, main s11) and
k_quality_time.png (A vs staff median seconds per tile, one point per K, main and avgpool).

Main and avgpool are the mean over seeds 11-13 with a min-max band (n per K is the number of seeds that
have that K); A, 2c (no mask feedback), B and cap16k4 are s11 lines.
A run without a report.json is left out of the plot and
named on stderr. k_curve_zoom.png shows main and avgpool only. Time = median over tiles of the staff
images[].seconds_with_trace_transfer in pred_k{K}/run.json (staff timing_note: no warmup, includes CPU
trace transfer, not an official latency benchmark), main s11-13 mean with min-max band.
Usage: k_curve.py [--runs $TEAM/runs] [--out-dir docs/figures]
"""
import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scripts import _bootstrap
    from scripts.results_tables import ARMS, dig, read, report_path, staff_latency, trained_k
except ImportError:
    import _bootstrap
    from results_tables import ARMS, dig, read, report_path, staff_latency, trained_k

_ = _bootstrap
LINES = (("A (s11)", "refiner_v1_k1_s11"), ("2c no feedback (s11)", "refiner_v1_nofb_s11"),
         ("B (s11)", "refiner_v1_capb_s11"), ("cap16k4 (s11)", "refiner_v1_cap16k4_s11"))
PANELS = (("quality", "quality A"), ("road_iou", "road_iou"), ("cldice", "cldice"),
          ("boundary_iou", "boundary_iou"))
LINE_COLORS = ("tab:green", "tab:red", "tab:purple", "tab:brown")
XLABEL = "K (refinement steps)"


def values(runs, name, metric):
    """{K: ordinary overall metric} of one run; {} if its report.json is missing or unreadable."""
    st, rep = read(report_path(runs, name))
    if st != "ok":
        return {}
    out = {int(k): dig(v, "overall", metric) for k, v in (dig(rep, "ordinary") or {}).items()}
    return {k: v for k, v in sorted(out.items()) if v is not None}


def _band(per):
    """{K: {mean, lo, hi, n}} over the {K: value} dicts that have K."""
    return {k: {"mean": sum(v) / len(v), "lo": min(v), "hi": max(v), "n": len(v)}
            for k in sorted({k for p in per for k in p}) for v in [[p[k] for p in per if k in p]]}


def band(runs, names, metric):
    return _band([values(runs, n, metric) for n in names])


def seconds_per_tile(runs, name):
    """{K: median staff seconds_with_trace_transfer} of one run's ordinary passes; a K whose
    pred_k{K}/run.json lacks the field is absent."""
    st, rep = read(report_path(runs, name))
    out = {}
    for key in ((dig(rep, "runs") or {}) if st == "ok" else ()):
        med, _ = staff_latency(runs, name, key)
        if key.startswith("ordinary_k") and med is not None:
            out[int(key[len("ordinary_k"):])] = med
    return dict(sorted(out.items()))


def timing_note(runs, name="refiner_v1_s11"):
    for key in ("ordinary_k4", "ordinary_k1"):
        note = staff_latency(runs, name, key)[1]
        if note:
            return note
    return "timing_note not available"


def plot_curves(runs, zoom=False):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    missing = []
    for ax, (metric, label) in zip(axes.flat, PANELS, strict=True):
        for color, arm in (("tab:blue", "main"), ("tab:orange", "avgpool")):
            title = f"{arm} (mean of s11-13)"
            b = band(runs, ARMS[arm], metric)
            if not b:
                missing.append(arm)
                continue
            ks = list(b)
            ax.plot(ks, [b[k]["mean"] for k in ks], "o-", color=color, label=title)
            ax.fill_between(ks, [b[k]["lo"] for k in ks], [b[k]["hi"] for k in ks], color=color, alpha=0.2)
        for (title, name), marker, color in zip(LINES, "sD^v", LINE_COLORS, strict=True):
            if zoom:
                continue
            v = values(runs, name, metric)
            if not v:
                missing.append(name)
                continue
            tk = trained_k(runs, name)
            line_label = f"{title}, trained K=1" if tk == "1" else title
            ax.plot(list(v), list(v.values()), marker + "--", color=color, label=line_label)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel(XLABEL, fontsize=12)
        ax.set_ylabel(label, fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle("Dev quality vs K (band = min-max over seeds)" + (", main and avgpool only" if zoom else ""),
                 fontsize=13)
    fig.tight_layout()
    return fig, sorted(set(missing))


def plot_time(runs):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    b = _band([seconds_per_tile(runs, n) for n in ARMS["main"]])
    ks = list(b)
    ax.plot(ks, [b[k]["mean"] for k in ks], "o-", label="main (mean of s11-13 medians)")
    ax.fill_between(ks, [b[k]["lo"] for k in ks], [b[k]["hi"] for k in ks], alpha=0.2)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel(XLABEL, fontsize=12)
    ax.set_ylabel("median seconds per tile (staff, with trace transfer)", fontsize=11)
    ax.set_title(f"staff timing_note: {timing_note(runs)}", fontsize=8)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


def plot_quality_time(runs):
    """A (y) vs staff median seconds per tile (x), one labelled point per K, main and avgpool as the mean over
    seeds (vertical min-max A band). Returns (fig, [(arm, K, "quality"|"seconds")]): K on one side only."""
    fig, ax = plt.subplots(figsize=(6.5, 5))
    missing = []
    for color, arm in (("tab:blue", "main"), ("tab:orange", "avgpool")):
        q = band(runs, ARMS[arm], "quality")
        t = _band([seconds_per_tile(runs, n) for n in ARMS[arm]])
        missing += [(arm, k, "seconds") for k in sorted(set(q) - set(t))]
        missing += [(arm, k, "quality") for k in sorted(set(t) - set(q))]
        ks = sorted(set(q) & set(t))
        if not ks:
            continue
        xs = [t[k]["mean"] for k in ks]
        ax.plot(xs, [q[k]["mean"] for k in ks], "o-", color=color, label=f"{arm} (mean of s11-13)")
        ax.vlines(xs, [q[k]["lo"] for k in ks], [q[k]["hi"] for k in ks], color=color, alpha=0.4, lw=3)
        for k, x in zip(ks, xs, strict=True):
            ax.annotate(f"K{k}", (x, q[k]["mean"]), textcoords="offset points", xytext=(5, -11), fontsize=9,
                        color=color)
    ax.set_xlabel("median seconds per tile (staff, with trace transfer)", fontsize=11)
    ax.set_ylabel("quality A", fontsize=12)
    note = textwrap.fill(f"A vs time (bar = min-max over seeds); staff timing_note: {timing_note(runs)}", 90)
    ax.set_title(note, fontsize=8)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig, missing


def main(argv=None):
    from roadseg import paths
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=paths.TEAM / "runs")
    p.add_argument("--out-dir", type=Path, default=_bootstrap.REPO / "docs" / "figures")
    a = p.parse_args(argv)
    if not band(a.runs, ARMS["main"], "quality"):
        raise SystemExit(f"no main report.json under {a.runs}: nothing to plot")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    fig, missing = plot_curves(a.runs)
    for ext in ("png", "pdf"):
        fig.savefig(a.out_dir / f"k_curve.{ext}", dpi=200)
    zfig, _ = plot_curves(a.runs, zoom=True)
    zfig.savefig(a.out_dir / "k_curve_zoom.png", dpi=200)
    tfig = plot_time(a.runs)
    tfig.savefig(a.out_dir / "k_time.png", dpi=200)
    qfig, qt_missing = plot_quality_time(a.runs)
    qfig.savefig(a.out_dir / "k_quality_time.png", dpi=200)
    for arm, k, side in qt_missing:
        print(f"k_quality_time: {arm} K={k} has no {side}: point left out", file=sys.stderr)
    print("K_CURVE_DONE", a.out_dir, "left out (no report.json):", missing or "none", file=sys.stderr)
    return fig


if __name__ == "__main__":
    main()
