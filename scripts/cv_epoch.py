#!/usr/bin/env python3
"""Stopping epoch of an arm from its 5 CV rounds: paired one-standard-error rule on the held-out A_K4 curve.

Usage: cv_epoch.py --arm w4_rgb_enrich_color_e60s45 [--runs DIR] --out PATH.json

Reads <runs>/cv5_<arm>_r{0..4}/epoch_log.json (roadseg/train.py fit: one row per validated epoch; `epoch` is
1-based, the number of completed epochs when the row was written, so the epoch to train the final model for
is the row's `epoch`). Per epoch: mean and SE (sd / sqrt(n)) over folds of a_k4 and of each per-domain
a_k4_*. The argmax epoch is the earliest one with the highest mean. The plateau is every epoch whose
paired per-fold difference to the argmax epoch has mean <= its SE (the argmax itself always); the
recommendation is the earliest plateau epoch. This is a PAIRED variant of the one-standard-error rule of
Hastie, Tibshirani, Friedman (ESL 7.10), not the textbook rule: the textbook rule keeps every epoch whose mean
is >= max mean - SE of the max (unpaired) and picked epoch 28 on cv5_stop_epoch.json, where this rule picks
33 (critic-reviewer 2026-11-09, KL-127). The choice of rule moves the epoch by 5.

A round whose epoch_log.json is absent, rows that differ in count between rounds, epoch numbers that differ
between rounds, or a row without a_k4 are refused with ValueError: never a partial average. Writes the JSON
and a PNG (same stem) of the mean curve with a +-SE band, each fold faint, and lines at the argmax and the
recommended epoch.
"""
import argparse
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scripts import _bootstrap, screen
except ImportError:
    import _bootstrap
    import screen

_ = _bootstrap
ROUNDS = tuple(range(5))
DOMAINS = ("urban", "rural")
CONVENTION = ("epoch is 1-based: the number of completed epochs when the row was written "
              "(roadseg/train.py fit); train the final model for `epoch` epochs")


def _se(vals):
    return statistics.stdev(vals) / math.sqrt(len(vals))


def load_rounds(runs, arm):
    """{round: epoch_log rows}; ValueError if a round is missing, the rounds' run.json encoders differ (or are
    unrecorded), or rows differ in count or epoch numbers."""
    paths = {k: Path(runs) / screen.cv_run_name(arm, k) / "epoch_log.json" for k in ROUNDS}
    absent = [k for k, p in paths.items() if not p.is_file()]
    if absent:
        raise ValueError(f"{arm}: refusing a partial average over folds: missing rounds {absent} "
                         f"(no epoch_log.json under {runs}/cv5_{arm}_r<k>)")
    logs = {k: json.loads(p.read_text()) for k, p in paths.items()}
    encoders = {}
    for k, p in paths.items():
        rj = p.with_name("run.json")
        encoders[k] = json.loads(rj.read_text()).get("config", {}).get("encoder") if rj.is_file() else None
    if None in encoders.values() or len(set(encoders.values())) != 1:
        raise ValueError(f"{arm}: rounds were not all trained on one recorded encoder (run.json config "
                         f"\"encoder\" per round, None = no run.json or no encoder): {encoders}; "
                         "a mixed or unknown average is meaningless")
    lengths = {k: len(v) for k, v in logs.items()}
    if len(set(lengths.values())) != 1 or not logs[0]:
        raise ValueError(f"{arm}: rounds have different numbers of epoch rows (or none): {lengths}; "
                         "epochs would not line up across folds")
    epochs = {k: [r["epoch"] for r in v] for k, v in logs.items()}
    if any(e != epochs[0] for e in epochs.values()):
        raise ValueError(f"{arm}: epoch numbers differ between rounds: {epochs}")
    for k, v in logs.items():
        for r in v:
            if not isinstance(r.get("a_k4"), int | float):
                raise ValueError(f"{arm} round {k} epoch {r['epoch']}: row has no numeric a_k4")
    return logs


def _stat(vals):
    return {"mean": statistics.fmean(vals), "se": _se(vals), "per_fold": list(vals)}


def choose(runs, arm):
    logs = load_rounds(runs, arm)
    rj0 = Path(runs) / screen.cv_run_name(arm, 0) / "run.json"
    encoder = json.loads(rj0.read_text())["config"]["encoder"]  # load_rounds proved all rounds equal
    n = len(logs)
    epochs = [r["epoch"] for r in logs[0]]
    rows = []
    for i, e in enumerate(epochs):
        row = {"epoch": e, **_stat([logs[k][i]["a_k4"] for k in ROUNDS])}
        for d in DOMAINS:
            if all(f"a_k4_{d}" in logs[k][i] for k in ROUNDS):
                row[d] = _stat([logs[k][i][f"a_k4_{d}"] for k in ROUNDS])
        rows.append(row)
    best = max(range(len(rows)), key=lambda i: (rows[i]["mean"], -i))  # earliest on a tie
    plateau = []
    for row in rows:
        gap = [b - a for b, a in zip(rows[best]["per_fold"], row["per_fold"], strict=True)]
        row["gap_to_argmax"] = {"mean": statistics.fmean(gap), "se": _se(gap)}
        if row["gap_to_argmax"]["mean"] <= row["gap_to_argmax"]["se"]:
            plateau.append(row["epoch"])
    return {"arm": arm, "encoder": encoder, "n_folds": n, "epoch_convention": CONVENTION, "epochs": rows,
            "argmax_epoch": rows[best]["epoch"], "argmax_mean": rows[best]["mean"],
            "plateau_epochs": plateau, "recommended_epoch": plateau[0],
            "rule": "earliest epoch whose paired per-fold gap to the argmax epoch has mean <= SE"}


def plot(res, path):
    ep = [r["epoch"] for r in res["epochs"]]
    mean = [r["mean"] for r in res["epochs"]]
    se = [r["se"] for r in res["epochs"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k in range(res["n_folds"]):
        ax.plot(ep, [r["per_fold"][k] for r in res["epochs"]], color="gray", alpha=0.3, linewidth=0.8)
    ax.plot(ep, mean, color="tab:green", label="mean over folds")
    ax.fill_between(ep, [m - s for m, s in zip(mean, se, strict=True)],
                    [m + s for m, s in zip(mean, se, strict=True)], color="tab:green", alpha=0.25,
                    label="+-1 SE")
    ax.axvline(res["argmax_epoch"], color="k", linestyle="--", linewidth=1,
               label=f"argmax e{res['argmax_epoch']}")
    ax.axvline(res["recommended_epoch"], color="tab:red", linestyle=":", linewidth=1.5,
               label=f"1-SE e{res['recommended_epoch']}")
    ax.set_xlabel("epoch (completed)")
    ax.set_ylabel("dev A at K=4")
    ax.set_title(res["arm"])
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", required=True)
    p.add_argument("--runs", type=Path, default=screen.RUNS)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        res = choose(a.runs, a.arm)
    except ValueError as e:
        raise SystemExit(f"cv_epoch: {e}") from e
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    png = a.out.with_suffix(".png")
    plot(res, png)
    print(f"{res['arm']}: encoder {res['encoder']}, {res['n_folds']} folds, "
          f"{len(res['epochs'])} epochs ({CONVENTION})")
    print(f"argmax epoch {res['argmax_epoch']} (mean A_K4 {res['argmax_mean']:.4f}); "
          f"plateau {res['plateau_epochs']}")
    print(f"recommended (earliest within 1 SE) epoch {res['recommended_epoch']}")
    print("WROTE", a.out, png)


if __name__ == "__main__":
    main()
