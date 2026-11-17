#!/usr/bin/env python3
"""H0 recall by tile origin (H1 step A, docs/H0_ENCODER_TASKS.md §2, job J1): for each CV5 fold k, read the
K0 masks already on disk from an existing CV refiner run and report, per tile: id, origin split
(train/dev/holdout, from splits/roadseg_v1.csv), domain, GT road pixels, predicted road pixels, empty flag
(no predicted road pixel at all) and road IoU.

K0 is sigma(y0) from the frozen encoder and the fold-k-excluded H0 head alone (roadseg/active_encoder.py,
the staff contract): it does not depend on which refiner arm the CV run trained, so the pred_k0 masks any
existing cv5_<arm>_r{k}/eval_cv directory already has are the correct per-fold-head first guess -- no new
GPU inference is needed here. Raw probabilities were not kept on disk (run_eval.py --keep-probs default
none), so "max p on road" is not reported; empty/road-IoU only need the binary mask.

Usage: h0_recall_by_origin.py --cv-dir-template '$TEAM/runs/cv5_w4_rgb_enrich_color_r{k}' --out OUT.json
Check: fold 0's rural road-bearing tiles must reproduce dev 2/39 (5.1%), holdout 4/21 (19%), train 1/107
(0.9%) (docs/H0_ENCODER_TASKS.md §1 item 4).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scripts import _bootstrap
    from scripts.strata import ROAD
except ImportError:
    import _bootstrap
    from strata import ROAD
from common import load_manifest, write_json  # staff

from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
N_FOLDS = 5


def origin_lookup(csv_path):
    """{"<domain>/<stem>": split} for every row of splits/roadseg_v1.csv."""
    out = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            out[f"{row['domain']}/{Path(row['name']).stem}"] = row["split"]
    return out


def tile_stats(label_path, mask_path):
    with Image.open(label_path) as im:
        lab = np.asarray(im)
    with Image.open(mask_path) as im:
        mask = np.asarray(im) > 0
    gt_road = lab == ROAD
    gt_road_px, pred_road_px = int(gt_road.sum()), int(mask.sum())
    inter = int((mask & gt_road).sum())
    union = pred_road_px + gt_road_px - inter
    return {
        "gt_road_px": gt_road_px, "pred_road_px": pred_road_px, "empty": pred_road_px == 0,
        "road_iou": (inter / union) if union else None,
    }


def run(cv_dir_template, manifest_template, roadseg_csv, out_path, folds=range(N_FOLDS)):
    origins = origin_lookup(roadseg_csv)
    rows = []
    for k in folds:
        cv_dir = Path(str(cv_dir_template).format(k=k))
        eval_cv = cv_dir / "eval_cv"
        if not eval_cv.is_dir():
            raise FileNotFoundError(f"fold {k}: no eval_cv under {cv_dir} (pick an existing cv5_<arm>_r{k} "
                                     "run; pred_k0 is head-only, any arm's CV run works)")
        manifest = Path(str(manifest_template).format(k=k))
        for row in load_manifest(manifest):
            if row["id"] not in origins:
                raise KeyError(f"{row['id']} not in {roadseg_csv}: origin lookup built from the wrong file "
                               "or the manifest and csv disagree on tile ids")
            stats = tile_stats(row["label"], eval_cv / "pred_k0" / "masks" / f"{row['id']}.png")
            rows.append({"id": row["id"], "fold": k, "origin": origins[row["id"]], "domain": row["domain"],
                        **stats})
    write_json(out_path, {"git": git_state(), "cv_dir_template": str(cv_dir_template), "rows": rows})
    return rows


def summarize(rows):
    """Share of rural, road-bearing tiles with an empty K0, per origin and per fold."""
    rural_road = [r for r in rows if r["domain"] == "rural" and r["gt_road_px"] > 0]
    out = {}
    for origin in sorted({r["origin"] for r in rural_road}):
        tiles = [r for r in rural_road if r["origin"] == origin]
        empty = [r for r in tiles if r["empty"]]
        out[origin] = {"n": len(tiles), "n_empty": len(empty),
                       "share_empty": len(empty) / len(tiles) if tiles else None}
    per_fold = {}
    for k in sorted({r["fold"] for r in rural_road}):
        fold_rows = [r for r in rural_road if r["fold"] == k]
        per_fold[k] = {}
        for origin in sorted({r["origin"] for r in fold_rows}):
            tiles = [r for r in fold_rows if r["origin"] == origin]
            empty = [r for r in tiles if r["empty"]]
            per_fold[k][origin] = {"n": len(tiles), "n_empty": len(empty)}
    return out, per_fold


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cv-dir-template", required=True,
                   help="e.g. $TEAM/runs/cv5_w4_rgb_enrich_color_r{k} ({k} replaced 0..4)")
    p.add_argument("--manifest-template", default="splits/manifests/cv5_v1_fold{k}.json")
    p.add_argument("--roadseg-csv", default=str(_bootstrap.REPO / "splits" / "roadseg_v1.csv"))
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = run(a.cv_dir_template, a.manifest_template, a.roadseg_csv, a.out)
    overall, per_fold = summarize(rows)
    print("H0_RECALL_BY_ORIGIN_DONE", "overall", overall, "fold0", per_fold.get(0))


if __name__ == "__main__":
    main()
