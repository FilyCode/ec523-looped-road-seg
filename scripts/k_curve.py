#!/usr/bin/env python3
"""Quality, road_iou, cldice and boundary_iou vs K from the eval report.json files ->
docs/figures/k_curve.{png,pdf}, plus docs/figures/k_time.png (seconds per tile vs K, main s11).

Main and avgpool are the mean over seeds 11-13 with a min-max band (n per K is the number of seeds that
have that K); A, 2c, B and cap16k4 are s11 lines. A run without a report.json is left out of the plot and
named on stderr. seconds per tile = report["runs"]["ordinary_k{K}"]["seconds"] / number_of_images: a
whole-pass wall time (model load, image I/O, mask writing included), not model-only latency.
Usage: k_curve.py [--runs $TEAM/runs] [--out-dir docs/figures]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker  # noqa: F401

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scripts import _bootstrap
    from scripts.results_tables import ARMS, dig, n_images, read, report_path
except ImportError:
    import _bootstrap
    from results_tables import ARMS, dig, n_images, read, report_path

_ = _bootstrap
LINES = (("A (s11)", "refiner_v1_k1_s11"), ("2c (s11)", "refiner_v1_nofb_s11"),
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


def band(runs, names, metric):
    """{K: {mean, lo, hi, n}} over the runs that have K."""
    per = [values(runs, n, metric) for n in names]
    return {k: {"mean": sum(v) / len(v), "lo": min(v), "hi": max(v), "n": len(v)}
            for k in sorted({k for p in per for k in p}) for v in [[p[k] for p in per if k in p]]}


def seconds_per_tile(runs, name):
    """{K: seconds / number_of_images} for the ordinary passes of one run."""
    st, rep = read(report_path(runs, name))
    out = {}
    for key, v in ((dig(rep, "runs") or {}).items() if st == "ok" else ()):
        n = n_images(runs, name, key)
        if key.startswith("ordinary_k") and n and dig(v, "seconds") is not None:
            out[int(key[len("ordinary_k"):])] = v["seconds"] / n
    return dict(sorted(out.items()))


def plot_curves(runs):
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
            v = values(runs, name, metric)
            if not v:
                missing.append(name)
                continue
            ax.plot(list(v), list(v.values()), marker + "--", color=color, label=title)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.set_xlabel(XLABEL, fontsize=12)
        ax.set_ylabel(label, fontsize=12)
        ax.tick_params(labelsize=11)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=9)
    fig.suptitle("Dev quality vs K (band = min-max over seeds)", fontsize=13)
    fig.tight_layout()
    return fig, sorted(set(missing))


def plot_time(runs, name="refiner_v1_s11"):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    t = seconds_per_tile(runs, name)
    ax.plot(list(t), list(t.values()), "o-", label="main s11")
    ax.set_xlabel(XLABEL, fontsize=12)
    ax.set_ylabel("seconds per tile (whole predict pass, includes I/O)", fontsize=11)
    ax.tick_params(labelsize=11)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
    fig.tight_layout()
    return fig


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
    tfig = plot_time(a.runs)
    tfig.savefig(a.out_dir / "k_time.png", dpi=200)
    print("K_CURVE_DONE", a.out_dir, "left out (no report.json):", missing or "none", file=sys.stderr)
    return fig


if __name__ == "__main__":
    main()
