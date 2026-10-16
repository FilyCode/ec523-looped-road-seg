#!/usr/bin/env python3
"""Measure road half-widths on Train ground truth and derive soft-clDice iterations."""
import json
import math

import _bootstrap  # noqa: F401
import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize

from roadseg import data, paths

CAP = 16  # declared ours (memory)


def main():
    tiles = [t for t in data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv") if t.split == "train"]
    hw = {"urban": [], "rural": []}
    for t in tiles:
        road = data.load_tile(t)[1] == 3
        if road.any():
            hw[t.domain].append(distance_transform_edt(road)[skeletonize(road, method="zhang")])
    out = {"half_width_px": {d: {"p50": float(np.percentile(np.concatenate(v), 50)),
                                 "p90": float(np.percentile(np.concatenate(v), 90))} for d, v in hw.items()}}
    out["cldice_iters"] = min(math.ceil(max(v["p90"] for v in out["half_width_px"].values()) / 2), CAP)
    dest = paths.TEAM / "runs" / "road_widths"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "result.json").write_text(json.dumps(out, indent=2) + "\n")
    print("WIDTHS_DONE", json.dumps(out))


if __name__ == "__main__":
    main()
