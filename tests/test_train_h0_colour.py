import numpy as np
import torch

from scripts import train_h0_colour as thc  # noqa: E402


def _label(road_rows):
    lab = np.ones((4, 4), np.uint8)
    if road_rows is not None:
        lab[road_rows, 1:3] = thc.ROAD
    return lab


def test_missed_and_empty_tiles_separates_by_gt_road(monkeypatch):
    ldev = torch.from_numpy(np.stack([_label(slice(1, 3)), _label(None), _label(slice(1, 3))]))
    fdev = torch.zeros(3, 1, 1, 1)
    preds = iter([np.zeros((4, 4), bool), np.zeros((4, 4), bool), np.ones((4, 4), bool)])
    monkeypatch.setattr(thc, "predict", lambda head, feats_i, shape, device: next(preds))
    monkeypatch.setattr(thc, "production_head", lambda device="cuda": None)
    missed, empty_correct = thc.missed_and_empty_tiles(fdev, ldev, device="cpu")
    assert missed == [0] and empty_correct == [1]


def test_recall_on_missed_counts_non_empty_and_mean_iou(monkeypatch):
    ldev = torch.from_numpy(np.stack([_label(slice(1, 3)), _label(slice(1, 3))]))
    fdev = torch.zeros(2, 1, 1, 1)
    full_road = np.zeros((4, 4), bool)
    full_road[1:3, 1:3] = True
    empty = np.zeros((4, 4), bool)
    preds = iter([full_road, empty])
    monkeypatch.setattr(thc, "predict", lambda head, feats_i, shape, device: next(preds))
    stats = thc.recall_on_missed(head=None, fdev=fdev, ldev=ldev, indices=[0, 1], device="cpu")
    assert stats["n"] == 2 and stats["recall"] == 0.5 and stats["mean_road_iou"] == 0.5


def test_recall_on_missed_empty_indices():
    assert thc.recall_on_missed(None, None, None, []) == {"n": 0, "recall": None, "mean_road_iou": None}


def test_false_road_cost_counts_newly_nonempty(monkeypatch):
    ldev = torch.from_numpy(np.stack([_label(None), _label(None)]))
    fdev = torch.zeros(2, 1, 1, 1)
    some_road = np.zeros((4, 4), bool)
    some_road[0, 0] = True
    preds = iter([some_road, np.zeros((4, 4), bool)])
    monkeypatch.setattr(thc, "predict", lambda head, feats_i, shape, device: next(preds))
    stats = thc.false_road_cost(head=None, fdev=fdev, ldev=ldev, indices=[0, 1], device="cpu")
    assert stats == {"n": 2, "n_now_nonempty": 1}


def test_false_road_cost_empty_indices():
    assert thc.false_road_cost(None, None, None, []) == {"n": 0, "n_now_nonempty": 0}


def test_load_passes_variant_through_to_cache_path_for(monkeypatch, tmp_path):
    """The one genuinely new piece vs every other train_h0_*.py load(): a non-default variant must reach
    cache.path_for, not silently fall back to "clean"."""
    seen_variants = []

    class FakeTile:
        domain = "rural"
        name = "1.png"
        image_sha256 = "sha"

    def fake_path_for(root, key, tile, variant):
        seen_variants.append(variant)
        return tmp_path / f"{variant}.safetensors"

    def fake_read(path, key, image_sha256):
        return torch.zeros(thc.ae.CHANNELS, thc.ae.GRID, thc.ae.GRID, dtype=torch.float16)

    def fake_load_tile(tile):
        return None, np.zeros((1024, 1024), dtype=np.uint8)

    monkeypatch.setattr(thc.cache, "path_for", fake_path_for)
    monkeypatch.setattr(thc.cache, "read", fake_read)
    monkeypatch.setattr(thc.data, "load_tile", fake_load_tile)

    thc.load([FakeTile()], key=None, variant="aug_bluered")
    assert seen_variants == ["aug_bluered"]
