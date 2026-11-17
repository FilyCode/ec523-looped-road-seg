#!/usr/bin/env python3
"""H1 step B (docs/H0_ENCODER_TASKS.md §2): train H0 on Train plus the 86 holdout tiles whose abutment
component contains no dev tile (scripts/count_val_components_without_dev.py), then score it on metrics
(a) recall on the 202 dev tiles the production head misses entirely, and (c) false-road cost on the 224
dev tiles the production head correctly leaves empty (KL-098 count). The D036 rule for experiment heads
applies: this never calls `ae.save_baseline` or writes `ae.BASELINE_FILE` -- the new head is saved to its
own path under $TEAM/runs/.

Because dev is no longer a clean held-out set once Val-origin tiles enter training (even non-dev-adjacent
ones share the same acquisition/region as dev), the D036 bar (b), which assumes a Train-only head, does not
apply here -- report (a)/(c)/(e) instead, per the task doc's own "how to judge" for step B.

Usage: train_h0_val_like.py --out-dir $TEAM/runs/h0_val_like_rrquiroz [--seed 101]
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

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


def load(tiles, key):
    """scripts/train_h0.py's load(), copied rather than imported: that module is a qsub-only CLI entry
    point (bare `import _bootstrap`, no try/except), never meant to be imported as scripts.train_h0."""
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def production_head(device="cuda"):
    sd = load_file(str(ae.BASELINE_FILE))
    head = H0Head(ae.CHANNELS)
    head.load_state_dict({n[5:]: v for n, v in sd.items() if n.startswith("head.")}, strict=True)
    return head.to(device).eval().requires_grad_(False)


@torch.no_grad()
def predict(head, feats_i, label_shape, device):
    y = h0_logits(head, feats_i.to(device).float(), label_shape)
    return torch.sigmoid(y)[0, 0].cpu().numpy() >= 0.5


def missed_and_empty_tiles(fdev, ldev, device="cuda"):
    """Dev road tiles the production head misses entirely (empty K0, gt_road_px > 0) and dev non-road
    tiles it correctly leaves empty (docs/H0_ENCODER_TASKS.md metrics (a)/(c))."""
    head = production_head(device)
    missed, empty_correct = [], []
    for i in range(fdev.shape[0]):
        p = predict(head, fdev[i:i + 1], ldev.shape[-2:], device)
        gt_road_px = int((ldev[i].numpy() == ROAD).sum())
        if not p.any():
            (missed if gt_road_px > 0 else empty_correct).append(i)
    return missed, empty_correct


def recall_on_missed(head, fdev, ldev, indices, device="cuda"):
    """Share of `indices` no longer empty under `head`, and their mean road IoU."""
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
    """Of dev tiles with no GT road the production head correctly leaves empty, how many `head` draws
    road on at all (KL-098-style false-road count)."""
    if not indices:
        return {"n": 0, "n_now_nonempty": 0}
    n_nonempty = sum(predict(head, fdev[i:i + 1], ldev.shape[-2:], device).any() for i in indices)
    return {"n": len(indices), "n_now_nonempty": int(n_nonempty)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=101)
    a = p.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, abutment_path = _bootstrap.REPO / "splits" / "roadseg_v1.csv", \
        _bootstrap.REPO / "splits" / "abutment_v1.json"

    val_components = count_val_components(csv_path, abutment_path)
    extra_ids = set(val_components["holdout_only_tile_ids"])

    key = ae.cache_key()
    tiles = data.read_split(csv_path)
    train_tiles = [t for t in tiles if t.split == "train"]
    extra_tiles = [t for t in tiles if data.tile_id(t) in extra_ids]
    assert len(extra_tiles) == len(extra_ids), (len(extra_tiles), len(extra_ids))
    combined = train_tiles + extra_tiles
    print("H0_VAL_LIKE_TILES", "train", len(train_tiles), "extra", len(extra_tiles), "total", len(combined))

    ftr, ltr, _ = load(combined, key)
    head = train_h0.fit(ftr, ltr, seed=a.seed, tag="val_like")
    del ftr, ltr

    tensors = {f"head.{n}": v.contiguous().cpu() for n, v in head.state_dict().items()}
    save_file(tensors, str(out_dir / "head_val_like.safetensors"),
             metadata={"n_train": str(len(train_tiles)), "n_extra": str(len(extra_tiles)),
                       "extra_source": "holdout tiles, abutment component contains no dev tile"})

    dev_tiles = [t for t in tiles if t.split == "dev"]
    fdev, ldev, ddev = load(dev_tiles, key)
    dev_score = train_h0.score(head, fdev, ldev, ddev)

    missed, empty_correct = missed_and_empty_tiles(fdev, ldev)
    recall_stats = recall_on_missed(head, fdev, ldev, missed)
    cost_stats = false_road_cost(head, fdev, ldev, empty_correct)

    result = {"val_components": {k: v for k, v in val_components.items() if k != "holdout_only_tile_ids"},
             "n_train_tiles": len(train_tiles), "n_extra_tiles": len(extra_tiles),
             "dev_score": dev_score, "metric_a_recall_on_missed": recall_stats,
             "metric_c_false_road_cost": cost_stats}
    write_json(out_dir / "h0_val_like_result.json", result)
    print("H0_VAL_LIKE_DONE", "dev_A", round(dev_score["overall"]["quality"], 4),
          "recall", recall_stats, "false_road_cost", cost_stats)


if __name__ == "__main__":
    main()
