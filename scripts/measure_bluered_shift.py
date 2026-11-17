#!/usr/bin/env python3
"""H2 step 1 (docs/H0_ENCODER_TASKS.md): independently re-measure the Train-vs-dev per-tile blue-red
colour-cast statistic, rather than trusting the uncommitted external report's figures (mean blue-red
0.011 Train-rural-road / 0.044 dev-rural-road; 0%/49.5% share above 0.04) on faith.

Per road-bearing rural tile: mean(blue channel) - mean(red channel) over the whole tile (the "mean-RGB
proxy" framing in the task doc), computed directly from the dataset images via roadseg.data.load_tile.
Road-bearing: at least one ROAD-labelled pixel. Writes per-tile values plus summary stats (mean, median,
share above 0.04) for Train-rural-road vs dev-rural-road, so a later augmentation's delta can be
calibrated against a number this project actually measured.

Usage: measure_bluered_shift.py [--out $TEAM/probes/h2_colour_shift_rrquiroz/bluered_stats.json]
"""
import argparse

import numpy as np

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import write_json  # staff

from roadseg import data, paths  # noqa: E402

_ = _bootstrap
ROAD = 3
THRESHOLD = 0.04


def blue_red(rgb):
    """rgb: float [3,H,W] in [0,1] (roadseg.data.load_tile's own layout)."""
    return float(rgb[2].mean() - rgb[0].mean())


def summarize(values):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return {"n": 0, "mean": None, "median": None, "share_above_0.04": None}
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
           "share_above_0.04": float((v > THRESHOLD).mean())}


def run(out_path=None):
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    rows = []
    for t in tiles:
        if t.domain != "rural" or t.split not in ("train", "dev"):
            continue
        rgb, labels = data.load_tile(t)
        if not (labels == ROAD).any():
            continue
        rows.append({"id": data.tile_id(t), "split": t.split, "blue_minus_red": blue_red(rgb)})
    train_vals = [r["blue_minus_red"] for r in rows if r["split"] == "train"]
    dev_vals = [r["blue_minus_red"] for r in rows if r["split"] == "dev"]
    result = {"rows": rows, "train_rural_road": summarize(train_vals), "dev_rural_road": summarize(dev_vals)}
    if out_path:
        write_json(out_path, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(paths.TEAM / "probes" / "h2_colour_shift_rrquiroz" /
                                       "bluered_stats.json"))
    a = p.parse_args()
    result = run(a.out)
    print("MEASURE_BLUERED_DONE", "train_rural_road", result["train_rural_road"],
          "dev_rural_road", result["dev_rural_road"])


if __name__ == "__main__":
    main()
