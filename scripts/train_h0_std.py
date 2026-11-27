#!/usr/bin/env python3
"""D058 (Philipp's 25 Nov freeze-plan request, item 3): train the H4 `H0HeadStd` (D056, InstanceNorm2d
ahead of H0Head's first conv) as a genuine Train-only first-guess head, not just the K0-only w2 diagnostic
-- the id64 trio `scripts/train_h0.py` already trains for `H0Head` (full head bundled as the production
baseline; fold0/fold1, the out-of-fold heads `scripts/train_refiner.py:load_fold_heads` actually reads for
training y0 on id64/Train-only configs), reproduced here with `H0HeadStd` under new tags, never touching
the production `h0_fold0`/`h0_fold1`/`baseline_h0_v1` files (D036).

Also reports the recall/false-road breakdown (docs/H0_ENCODER_TASKS.md metrics (a)/(c)) against the
production head's own misses/correctly-empty tiles -- the caveat D056 flagged as unmeasured.

To point a refiner config at these heads: `"fold_heads": "std_fold"` (training y0, id64 scheme, unchanged
otherwise) and `--baseline <out-dir>/baseline_h0_std.safetensors` (eval K0).

Usage: train_h0_std.py --out-dir $TEAM/runs/h0_std_rrquiroz [--seed 301]
"""
import argparse
import copy
from pathlib import Path

import torch
from safetensors.torch import save_file

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import write_json  # staff

from roadseg import cache, data, paths, train_h0  # noqa: E402
from roadseg.encoder_select import active_encoder as ae  # noqa: E402
from roadseg.encoders.dinov2 import H0Head, H0HeadStd, h0_logits  # noqa: E402

_ = _bootstrap
ROAD = 3


def load(tiles, key):
    """scripts/train_h0.py's load(), copied rather than imported -- same reason as every other
    train_h0_*.py script: that module is a qsub-only CLI entry point, never meant to be imported."""
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t), key, t.image_sha256)
        labels[i] = torch.from_numpy(data.load_tile(t)[1])
    return feats, labels, [t.domain for t in tiles]


def save_head(tag, h, metadata=None):
    tensors = {f"head.{n}": v.contiguous().cpu() for n, v in h.state_dict().items()}
    save_file(tensors, str(ae.h0_file(tag)), metadata=metadata)


def production_head(device="cuda"):
    """The shipped Train-only H0Head (not std) -- recall/false-road are measured against ITS misses and
    correctly-empty tiles, same comparison basis every other train_h0_*.py script on this track uses."""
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
    p.add_argument("--seed", type=int, default=301, help="full head; fold0/fold1 use seed+1/+2")
    a = p.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths.assert_not_staff_seed(a.seed)

    key = ae.cache_key()
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    train_tiles = [t for t in tiles if t.split == "train"]
    ftr, ltr, _ = load(train_tiles, key)
    folds = torch.tensor([data.fold_of(t) for t in train_tiles])

    full_head = train_h0.fit(ftr, ltr, seed=a.seed, tag="std_full", head=H0HeadStd(ae.CHANNELS))
    save_head("std_full", full_head, {"fold_scheme": "id64", "head_class": "std"})

    fold_heads = []
    for k in (0, 1):
        h = train_h0.fit(ftr[folds == k], ltr[folds == k], seed=a.seed + 1 + k, tag=f"std_fold{k}",
                         head=H0HeadStd(ae.CHANNELS))
        fold_heads.append(h)
        save_head(f"std_fold{k}", h, {"fold_scheme": "id64", "head_class": "std"})
    del ftr, ltr

    baseline_path = out_dir / "baseline_h0_std.safetensors"
    # Not dinov2.save_baseline / ae.save_baseline: same fix as D050/D052 -- build tensors/metadata from
    # ae's own attributes so a redirected encoder's baseline carries its own patch/preprocess, and never
    # touch ae.BASELINE_FILE (D036).
    vit = ae.load_encoder("cpu")
    tensors = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    head_cpu = copy.deepcopy(full_head).cpu()
    tensors.update({f"head.{k}": v.contiguous() for k, v in head_cpu.state_dict().items()})
    meta = {"vit_name": ae.VIT_NAME, "img_size": str(ae.IMG_SIZE), "patch": str(getattr(ae, "PATCH", 14)),
            "encoder_sha256": data.sha256(ae.ENCODER_FILE), "preprocess": ae.PREPROCESS,
            "head_class": "std", "source": "scripts/train_h0_std.py",
            "note": "H4 InstanceNorm head (D056/D058), Train-only"}
    save_file(tensors, str(baseline_path), metadata=meta)

    dev_tiles = [t for t in tiles if t.split == "dev"]
    fdev, ldev, ddev = load(dev_tiles, key)
    dev_score = train_h0.score(full_head, fdev, ldev, ddev)
    missed, empty_correct = missed_and_empty_tiles(fdev, ldev)
    recall_stats = recall_on_missed(full_head, fdev, ldev, missed)
    cost_stats = false_road_cost(full_head, fdev, ldev, empty_correct)

    result = {"n_train_tiles": len(train_tiles), "dev_score": dev_score,
             "metric_a_recall_on_missed": recall_stats, "metric_c_false_road_cost": cost_stats,
             "baseline_file": str(baseline_path), "fold0_file": str(ae.h0_file("std_fold0")),
             "fold1_file": str(ae.h0_file("std_fold1"))}
    write_json(out_dir / "h0_std_result.json", result)
    print(f"H0_STD_DONE dev_A={round(dev_score['overall']['quality'], 4)} recall={recall_stats} "
          f"false_road_cost={cost_stats} baseline={baseline_path}")


if __name__ == "__main__":
    main()
