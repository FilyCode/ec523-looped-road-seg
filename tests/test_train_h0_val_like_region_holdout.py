import numpy as np
import torch

from scripts import train_h0_val_like_region_holdout as rh  # noqa: E402


def _label(road_rows):
    lab = np.ones((4, 4), np.uint8)
    if road_rows is not None:
        lab[road_rows, 1:3] = rh.ROAD
    return lab


def test_missed_and_empty_tiles_separates_by_gt_road(monkeypatch):
    ldev = torch.from_numpy(np.stack([_label(slice(1, 3)), _label(None), _label(slice(1, 3))]))
    fdev = torch.zeros(3, 1, 1, 1)
    preds = iter([np.zeros((4, 4), bool), np.zeros((4, 4), bool), np.ones((4, 4), bool)])
    monkeypatch.setattr(rh, "predict", lambda head, feats_i, shape, device: next(preds))
    monkeypatch.setattr(rh, "production_head", lambda device="cuda": None)
    missed, empty_correct = rh.missed_and_empty_tiles(fdev, ldev, device="cpu")
    assert missed == [0] and empty_correct == [1]


def test_recall_on_missed_counts_non_empty_and_mean_iou(monkeypatch):
    ldev = torch.from_numpy(np.stack([_label(slice(1, 3)), _label(slice(1, 3))]))
    fdev = torch.zeros(2, 1, 1, 1)
    full_road = np.zeros((4, 4), bool)
    full_road[1:3, 1:3] = True
    empty = np.zeros((4, 4), bool)
    preds = iter([full_road, empty])
    monkeypatch.setattr(rh, "predict", lambda head, feats_i, shape, device: next(preds))
    stats = rh.recall_on_missed(head=None, fdev=fdev, ldev=ldev, indices=[0, 1], device="cpu")
    assert stats["n"] == 2 and stats["recall"] == 0.5 and stats["mean_road_iou"] == 0.5


def test_held_out_fold_subset_matches_only_the_excluded_regions_dev_tiles():
    """The main() logic (duplicated here as a minimal check, not re-running main() itself, which needs
    GPU): dev indices whose tile falls in the held-out fold must be exactly the ones carried into the
    held_out_fold_dev_only breakdown."""
    class Tile:
        def __init__(self, fold):
            self.fold = fold

    fold_of = {0: 0, 1: 2, 2: 0, 3: 1}
    dev_tiles = [Tile(fold_of[i]) for i in range(4)]
    held_out_fold = 0
    held_out_dev_idx = [i for i, t in enumerate(dev_tiles) if t.fold == held_out_fold]
    assert held_out_dev_idx == [0, 2]
    missed = [0, 1, 3]
    missed_held_out = [i for i in missed if i in set(held_out_dev_idx)]
    assert missed_held_out == [0]
