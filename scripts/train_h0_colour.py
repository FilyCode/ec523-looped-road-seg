#!/usr/bin/env python3
"""H2 (docs/H0_ENCODER_TASKS.md §2, rank 2): train H0 on Train originals + a blue-red-shifted colour copy
of the same tiles (scripts/build_cache.py --variant aug_bluered, roadseg.enrich.blue_red_shift), to test
the same suspected dev-rural colour-cast cause H1 (D042) already partly fixed with real Val tiles -- but
without touching any Val label. 3 seeds (11/12/13), matching the project's standard and D036's own bar:
K0 dev A mean must beat 0.4778 (D036 control 0.4666 + control spread 0.0112) for this to "pass", since
this head is genuinely Train-only (no real Val pixels enter training; unlike H1 step B, dev stays a clean
held-out set here). Also reports metric (a) recall on the production head's missed tiles and (c) its
false-road cost, same as H1.

D036 rule for experiment heads: never calls `ae.save_baseline` or writes `ae.BASELINE_FILE`/
`ae.h0_file("fold0"/"fold1"/"mix")` -- heads are saved to their own path under $TEAM/runs/. The dev cache
read is explicitly pinned to variant="clean" in code, never inferred from a default, since dev must stay
untouched by the colour augmentation -- the entire point of this experiment.

Usage: train_h0_colour.py --out-dir $TEAM/runs/h0_colour_rrquiroz --variant aug_bluered
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import write_json  # staff

from roadseg import cache, data, paths, train_h0  # noqa: E402
from roadseg.encoder_select import active_encoder as ae  # noqa: E402
from roadseg.encoders.dinov2 import H0Head, h0_logits  # noqa: E402

_ = _bootstrap
ROAD = 3
D036_BAR = 0.4778
SEEDS = (11, 12, 13)


def load(tiles, key, variant="clean"):
    """scripts/train_h0.py's load(), copied (not imported, same reason every train_h0_*.py script gives)
    with a variant kwarg added -- every existing copy hardcodes "clean" via cache.path_for's own default;
    this is the first script that needs to read a non-clean variant for Train tiles."""
    feats = torch.empty(len(tiles), ae.CHANNELS, ae.GRID, ae.GRID, dtype=torch.float16)
    labels = torch.empty(len(tiles), 1024, 1024, dtype=torch.uint8)
    for i, t in enumerate(tiles):
        feats[i] = cache.read(cache.path_for(paths.TEAM / "features", key, t, variant), key, t.image_sha256)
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
    p.add_argument("--variant", default="aug_bluered")
    a = p.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = _bootstrap.REPO / "splits" / "roadseg_v1.csv"

    key = ae.cache_key()
    tiles = data.read_split(csv_path)
    train_tiles = [t for t in tiles if t.split == "train"]
    dev_tiles = [t for t in tiles if t.split == "dev"]

    ftr_clean, ltr, dtr = load(train_tiles, key, variant="clean")
    ftr_colour, _, _ = load(train_tiles, key, variant=a.variant)
    feats = torch.cat([ftr_clean, ftr_colour])
    labels = torch.cat([ltr, ltr])
    print("H0_COLOUR_TILES", "train", len(train_tiles), "variant", a.variant, "total", feats.shape[0])
    del ftr_clean, ftr_colour

    fdev, ldev, ddev = load(dev_tiles, key, variant="clean")  # dev is always clean: never colour-shifted
    missed, empty_correct = missed_and_empty_tiles(fdev, ldev)

    per_seed = {}
    for seed in SEEDS:
        head = train_h0.fit(feats, labels, seed=seed, tag=f"colour_{a.variant}")
        tensors = {f"head.{n}": v.contiguous().cpu() for n, v in head.state_dict().items()}
        save_file(tensors, str(out_dir / f"head_colour_s{seed}.safetensors"),
                 metadata={"variant": a.variant, "n_train": str(len(train_tiles))})
        dev_score = train_h0.score(head, fdev, ldev, ddev)
        per_seed[seed] = {
            "dev_score": dev_score,
            "metric_a_recall_on_missed": recall_on_missed(head, fdev, ldev, missed),
            "metric_c_false_road_cost": false_road_cost(head, fdev, ldev, empty_correct),
        }
        print(f"H0_COLOUR_SEED_DONE seed={seed} dev_A={round(dev_score['overall']['quality'], 4)} "
              f"dev_A_rural={round(dev_score.get('rural', {}).get('quality', float('nan')), 4)}")

    overall_mean = sum(per_seed[s]["dev_score"]["overall"]["quality"] for s in SEEDS) / len(SEEDS)
    rural_mean = sum(per_seed[s]["dev_score"]["rural"]["quality"] for s in SEEDS) / len(SEEDS)
    result = {"variant": a.variant, "n_train_tiles": len(train_tiles), "seeds": per_seed,
             "dev_A_mean": overall_mean, "dev_A_mean_rural": rural_mean,
             "d036_bar": D036_BAR, "passes_d036_bar": overall_mean > D036_BAR}
    write_json(out_dir / "h0_colour_result.json", result)
    print("H0_COLOUR_DONE", "dev_A_mean", round(overall_mean, 4), "dev_A_mean_rural", round(rural_mean, 4),
          "bar", D036_BAR, "passes", result["passes_d036_bar"])


if __name__ == "__main__":
    main()
