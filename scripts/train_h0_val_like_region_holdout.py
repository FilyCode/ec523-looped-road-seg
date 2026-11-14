#!/usr/bin/env python3
"""H1 step B, leave-one-region-out check (docs/H0_ENCODER_TASKS.md §5, open question 2: "is F5 coverage
or same-source leakage? ... a leave-one-region-out check would settle it. Not measured.").

D042 trained H0 on Train + the 86 holdout tiles whose abutment component has no dev tile, and measured a
large recall gain on dev as a whole. The open worry: those 86 tiles are not in dev's own component, but
they may still share dev's broader acquisition/region, so the gain could be same-source similarity rather
than generalization to truly unseen imagery.

This script holds out one whole CV5 region (`--held-out-fold`, default 0: a geographically disjoint
component group, not just a single abutment component) from ALL of training -- every Train tile and every
one of the 86 safe tiles that happens to fall in it -- then measures the recall gain specifically on that
fold's own dev tiles, which the model has now never seen anything from, directly or by component adjacency.
If the gain survives there, it is region-held-out generalization, not just not-directly-abutting.

Usage: train_h0_val_like_region_holdout.py --out-dir $TEAM/runs/h0_val_like_region0_rrquiroz
       [--held-out-fold 0] [--seed 111]
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file

try:
    from scripts import _bootstrap
    from scripts.count_val_components_without_dev import run as count_val_components
except ImportError:
    import _bootstrap
    from count_val_components_without_dev import run as count_val_components
from common import write_json  # staff

from roadseg import cache, data, paths, train_h0  # noqa: E402
from roadseg.encoder_select import active_encoder as ae  # noqa: E402
from roadseg.encoders.dinov2 import H0Head, h0_logits  # noqa: E402

_ = _bootstrap
ROAD = 3
CV_SCHEME = "cv5_v1"


def load(tiles, key):
    """Duplicated, not imported -- see scripts/train_h0_val_like.py's own note on why."""
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def production_head(device="cuda"):
    from safetensors.torch import load_file
    sd = load_file(str(ae.BASELINE_FILE))
    head = H0Head(ae.CHANNELS)
    head.load_state_dict({n[5:]: v for n, v in sd.items() if n.startswith("head.")}, strict=True)
    return head.to(device).eval().requires_grad_(False)


@torch.no_grad()
def predict(head, feats_i, label_shape, device):
    y = h0_logits(head, feats_i.to(device).float(), label_shape)
    return torch.sigmoid(y)[0, 0].cpu().numpy() >= 0.5


def missed_and_empty_tiles(fdev, ldev, device="cuda"):
    head = production_head(device)
    missed, empty_correct = [], []
    for i in range(fdev.shape[0]):
        p = predict(head, fdev[i:i + 1], ldev.shape[-2:], device)
        gt_road_px = int((ldev[i].numpy() == ROAD).sum())
        if not p.any():
            (missed if gt_road_px > 0 else empty_correct).append(i)
    return missed, empty_correct


def recall_on_missed(head, fdev, ldev, indices, device="cuda"):
    if not indices:
        return {"n": 0, "recall": None, "mean_road_iou": None}
    non_empty, ious = 0, []
    for i in indices:
        p = predict(head, fdev[i:i + 1], ldev.shape[-2:], device)
        gt_road = ldev[i].numpy() == ROAD
        non_empty += int(p.any())
        inter, union = int((p & gt_road).sum()), int((p | gt_road).sum())
        ious.append(inter / union if union else 0.0)
    return {"n": len(indices), "recall": non_empty / len(indices), "mean_road_iou": sum(ious) / len(ious)}


def false_road_cost(head, fdev, ldev, indices, device="cuda"):
    if not indices:
        return {"n": 0, "n_now_nonempty": 0}
    n_nonempty = sum(predict(head, fdev[i:i + 1], ldev.shape[-2:], device).any() for i in indices)
    return {"n": len(indices), "n_now_nonempty": int(n_nonempty)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--held-out-fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=111)
    a = p.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, abutment_path = _bootstrap.REPO / "splits" / "roadseg_v1.csv", \
        _bootstrap.REPO / "splits" / "abutment_v1.json"

    val_components = count_val_components(csv_path, abutment_path)
    extra_ids = set(val_components["holdout_only_tile_ids"])

    key = ae.cache_key()
    tiles = data.read_split(csv_path)
    in_held_out = lambda t: data.fold_of(t, CV_SCHEME) == a.held_out_fold  # noqa: E731
    train_tiles = [t for t in tiles if t.split == "train" and not in_held_out(t)]
    extra_tiles = [t for t in tiles if data.tile_id(t) in extra_ids and not in_held_out(t)]
    combined = train_tiles + extra_tiles
    print("H0_REGION_HOLDOUT_TILES", "held_out_fold", a.held_out_fold, "train", len(train_tiles),
          "extra", len(extra_tiles), "total", len(combined))

    ftr, ltr, _ = load(combined, key)
    head = train_h0.fit(ftr, ltr, seed=a.seed, tag=f"val_like_region{a.held_out_fold}")
    del ftr, ltr

    tensors = {f"head.{n}": v.contiguous().cpu() for n, v in head.state_dict().items()}
    save_file(tensors, str(out_dir / "head_val_like_region_holdout.safetensors"),
             metadata={"held_out_fold": str(a.held_out_fold), "n_train": str(len(train_tiles)),
                       "n_extra": str(len(extra_tiles))})

    dev_tiles = [t for t in tiles if t.split == "dev"]
    held_out_dev_idx = [i for i, t in enumerate(dev_tiles) if in_held_out(t)]
    fdev, ldev, ddev = load(dev_tiles, key)

    missed, empty_correct = missed_and_empty_tiles(fdev, ldev)
    missed_held_out = [i for i in missed if i in set(held_out_dev_idx)]
    empty_correct_held_out = [i for i in empty_correct if i in set(held_out_dev_idx)]

    result = {
        "held_out_fold": a.held_out_fold, "n_train_tiles": len(train_tiles),
        "n_extra_tiles": len(extra_tiles), "n_dev_tiles_in_held_out_fold": len(held_out_dev_idx),
        "all_dev": {"recall": recall_on_missed(head, fdev, ldev, missed),
                   "false_road_cost": false_road_cost(head, fdev, ldev, empty_correct)},
        "held_out_fold_dev_only": {
            "recall": recall_on_missed(head, fdev, ldev, missed_held_out),
            "false_road_cost": false_road_cost(head, fdev, ldev, empty_correct_held_out)},
    }
    write_json(out_dir / "h0_val_like_region_holdout_result.json", result)
    print("H0_REGION_HOLDOUT_DONE", result["all_dev"], result["held_out_fold_dev_only"])


if __name__ == "__main__":
    main()
