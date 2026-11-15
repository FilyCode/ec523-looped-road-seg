import numpy as np
import torch

from scripts import train_h0_val_like as hvl  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def _label(road_rows):
    lab = np.ones((4, 4), np.uint8)
    if road_rows is not None:
        lab[road_rows, 1:3] = hvl.ROAD
    return lab


def test_missed_and_empty_tiles_separates_by_gt_road(monkeypatch):
    """tile 0: road in GT, head predicts empty -> missed. tile 1: no GT road, head predicts empty ->
    empty_correct. tile 2: road in GT, head predicts non-empty -> neither list."""
    ldev = torch.from_numpy(np.stack([_label(slice(1, 3)), _label(None), _label(slice(1, 3))]))
    fdev = torch.zeros(3, 1, 1, 1)  # predict() is monkeypatched, contents unused
    preds = iter([np.zeros((4, 4), bool), np.zeros((4, 4), bool), np.ones((4, 4), bool)])
    monkeypatch.setattr(hvl, "predict", lambda head, feats_i, shape, device: next(preds))
    monkeypatch.setattr(hvl, "production_head", lambda device="cuda": None)
    missed, empty_correct = hvl.missed_and_empty_tiles(fdev, ldev, device="cpu")
    assert missed == [0] and empty_correct == [1]


def test_recall_on_missed_counts_non_empty_and_mean_iou(monkeypatch):
    ldev = torch.from_numpy(np.stack([_label(slice(1, 3)), _label(slice(1, 3))]))
    fdev = torch.zeros(2, 1, 1, 1)
    full_road = np.zeros((4, 4), bool)
    full_road[1:3, 1:3] = True  # exact GT road -> IoU 1.0
    empty = np.zeros((4, 4), bool)
    preds = iter([full_road, empty])
    monkeypatch.setattr(hvl, "predict", lambda head, feats_i, shape, device: next(preds))
    stats = hvl.recall_on_missed(head=None, fdev=fdev, ldev=ldev, indices=[0, 1], device="cpu")
    assert stats["n"] == 2 and stats["recall"] == 0.5
    assert stats["mean_road_iou"] == 0.5  # (1.0 + 0.0) / 2


def test_recall_on_missed_empty_indices():
    assert hvl.recall_on_missed(None, None, None, []) == {"n": 0, "recall": None, "mean_road_iou": None}


def test_false_road_cost_counts_newly_nonempty(monkeypatch):
    ldev = torch.from_numpy(np.stack([_label(None), _label(None)]))
    fdev = torch.zeros(2, 1, 1, 1)
    some_road = np.zeros((4, 4), bool)
    some_road[0, 0] = True
    preds = iter([some_road, np.zeros((4, 4), bool)])
    monkeypatch.setattr(hvl, "predict", lambda head, feats_i, shape, device: next(preds))
    stats = hvl.false_road_cost(head=None, fdev=fdev, ldev=ldev, indices=[0, 1], device="cpu")
    assert stats == {"n": 2, "n_now_nonempty": 1}


def test_false_road_cost_empty_indices():
    assert hvl.false_road_cost(None, None, None, []) == {"n": 0, "n_now_nonempty": 0}
