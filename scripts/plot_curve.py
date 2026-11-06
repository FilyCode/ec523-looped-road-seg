#!/usr/bin/env python3
"""Training curve of one run: train loss and dev val loss per epoch (left axis), dev A_K4 (right axis), the
best epoch marked.

Usage: plot_curve.py --run $TEAM/runs/<run> --out curve.png [--steps-per-epoch N]

A run with epoch_log.json (config val_every, roadseg/devval.py) is plotted from it. An older run has only
loss_log.json (one loss every 50 steps): the train loss of an epoch is the mean of the logged steps that fall
in it (a sample of ~steps/50 values, not every step), and there is no val loss, A or best epoch. Steps per
epoch default to train tiles // batch_size (drop_last), read from the split csv; CV-scheme runs train on other
tiles, so pass --steps-per-epoch for them.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap

from roadseg import data  # noqa: E402


def steps_per_epoch(run, override=None):
    if override:
        return override
    cfg = json.loads((Path(run) / "run.json").read_text())["config"]
    if cfg.get("fold_scheme", "id64") in data.CV_FOLDS:
        raise ValueError(f"{run}: CV-scheme run trains on a fold subset; pass --steps-per-epoch")
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    return sum(t.split == "train" for t in tiles) // cfg["batch_size"]


def per_epoch_train_loss(loss_log, spe):
    """[(epoch, mean logged loss)] from loss_log.json entries {"step", "loss"}; epoch = step // spe + 1."""
    by = {}
    for e in loss_log:
        by.setdefault(e["step"] // spe + 1, []).append(e["loss"])
    return [(ep, sum(v) / len(v)) for ep, v in sorted(by.items())]


def curve(run, spe=None):
    """(rows, best epoch or None): rows = [{"epoch", "train_loss", "val_loss"?, "a_k4"?}]."""
    run = Path(run)
    if (run / "epoch_log.json").exists():
        rows = json.loads((run / "epoch_log.json").read_text())
        best = max(rows, key=lambda e: e["a_k4"])["epoch"] if rows else None
        return rows, best
    log = json.loads((run / "loss_log.json").read_text())
    return [{"epoch": ep, "train_loss": v}
            for ep, v in per_epoch_train_loss(log, steps_per_epoch(run, spe))], None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--steps-per-epoch", type=int, default=None)
    a = p.parse_args()
    rows, best = curve(a.run, a.steps_per_epoch)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot([r["epoch"] for r in rows], [r["train_loss"] for r in rows], label="train loss")
    val = [r for r in rows if "val_loss" in r]
    if val:
        ax.plot([r["epoch"] for r in val], [r["val_loss"] for r in val], label="dev val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    handles, labels = ax.get_legend_handles_labels()
    if val:
        ax2 = ax.twinx()
        ax2.plot([r["epoch"] for r in val], [r["a_k4"] for r in val], color="tab:green", label="dev A (K=4)")
        ax2.set_ylabel("dev A at K=4 (subset)")
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    if best is not None:
        ax.axvline(best, color="k", linestyle="--", linewidth=1)
        ax.text(best, ax.get_ylim()[1], f" best e{best}", va="top")
    ax.legend(handles, labels, loc="upper right")
    ax.set_title(a.run.name)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("PLOT", a.out, "epochs", len(rows), "best", best)


if __name__ == "__main__":
    main()
