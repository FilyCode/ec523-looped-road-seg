import sys

import torch
from safetensors import safe_open
from torch import nn

from roadseg import data
from roadseg.encoders.dinov2 import H0HeadStd
from scripts import train_h0_std as hstd


def _tile(split, domain, stem):
    return data.Tile(split, domain, f"{stem}.png", None, None, "", "")


def test_main_trains_full_fold0_fold1_under_std_tags_never_touching_production(tmp_path, monkeypatch):
    tiles = [_tile("train", "rural", 0), _tile("train", "urban", 1), _tile("train", "rural", 2),
             _tile("train", "urban", 3), _tile("dev", "rural", 4), _tile("dev", "urban", 5)]
    # folds: tiles 0,1 -> fold 0; tiles 2,3 -> fold 1 (matches data.fold_of's own id64 default scheme)
    monkeypatch.setattr(hstd.data, "read_split", lambda p: tiles)
    monkeypatch.setattr(hstd.data, "fold_of", lambda t: 0 if int(t.name.split(".")[0]) in (0, 1) else 1)
    monkeypatch.setattr(hstd.ae, "cache_key", lambda: object())

    def fake_load(ts, key):
        idx = torch.tensor([tiles.index(t) for t in ts], dtype=torch.float32)
        return idx.view(-1, 1, 1, 1), idx.view(-1, 1, 1), [t.domain for t in ts]
    monkeypatch.setattr(hstd, "load", fake_load)

    fits = []

    def fake_fit(f, lab, seed, tag, head=None, **kw):
        fits.append((tag, seed, isinstance(head, H0HeadStd), f.flatten().tolist()))
        return head
    monkeypatch.setattr(hstd.train_h0, "fit", fake_fit)
    monkeypatch.setattr(hstd.train_h0, "score", lambda head, f, lab, doms: {"overall": {"quality": 0.5}})

    saved = {}
    monkeypatch.setattr(hstd, "save_head", lambda tag, h, metadata=None: saved.setdefault(tag, metadata))
    monkeypatch.setattr(hstd, "missed_and_empty_tiles", lambda fdev, ldev: ([], []))
    monkeypatch.setattr(hstd, "recall_on_missed",
                        lambda head, fdev, ldev, idx: {"n": 0, "recall": None, "mean_road_iou": None})
    monkeypatch.setattr(hstd, "false_road_cost", lambda head, fdev, ldev, idx: {"n": 0, "n_now_nonempty": 0})

    encoder_file = tmp_path / "enc.bin"
    encoder_file.write_bytes(b"x")
    monkeypatch.setattr(hstd.ae, "ENCODER_FILE", encoder_file)
    monkeypatch.setattr(hstd.ae, "VIT_NAME", "stand-in-vit")
    monkeypatch.setattr(hstd.ae, "IMG_SIZE", 1024)
    monkeypatch.setattr(hstd.ae, "PATCH", 16, raising=False)
    monkeypatch.setattr(hstd.ae, "PREPROCESS", "stand-in-preprocess")

    class _StandInVit(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(1, 1)
    monkeypatch.setattr(hstd.ae, "load_encoder", lambda device: _StandInVit())

    # a real H0Head-shaped head.* tensor so save_file on the bundled baseline has something to write
    stand_in_head = H0HeadStd(1)
    monkeypatch.setattr(hstd, "H0HeadStd", lambda c: stand_in_head)

    out_dir = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["train_h0_std.py", "--out-dir", str(out_dir), "--seed", "301"])

    hstd.main()

    assert len(fits) == 3
    tags = {t[0] for t in fits}
    assert tags == {"std_full", "std_fold0", "std_fold1"}
    for tag, _seed, is_std, _ in fits:
        assert is_std, f"{tag} was not trained with H0HeadStd"
    seeds = {t[0]: t[1] for t in fits}
    assert seeds == {"std_full": 301, "std_fold0": 302, "std_fold1": 303}
    fold0_rows = next(f for t, s, i, f in fits if t == "std_fold0")
    fold1_rows = next(f for t, s, i, f in fits if t == "std_fold1")
    assert sorted(fold0_rows) == [0.0, 1.0]  # tiles 0,1: fold 0
    assert sorted(fold1_rows) == [2.0, 3.0]  # tiles 2,3: fold 1

    assert saved["std_full"] == {"fold_scheme": "id64", "head_class": "std"}
    assert saved["std_fold0"] == {"fold_scheme": "id64", "head_class": "std"}
    assert saved["std_fold1"] == {"fold_scheme": "id64", "head_class": "std"}

    baseline_path = out_dir / "baseline_h0_std.safetensors"
    assert baseline_path.is_file()
    with safe_open(str(baseline_path), "pt") as f:
        meta = f.metadata()
    assert meta["preprocess"] == "stand-in-preprocess"  # not dinov2's own hardcoded string
    assert meta["patch"] == "16" and meta["vit_name"] == "stand-in-vit"
    assert meta["note"] == "H4 InstanceNorm head (D056/D058), Train-only"
    assert meta["head_class"] == "std"

    result = (out_dir / "h0_std_result.json").read_text()
    assert "baseline_h0_std.safetensors" in result


def test_production_head_never_overwritten():
    """Static check: this module must never call ae.save_baseline, and no save_file() call target may
    involve ae.BASELINE_FILE (its one legitimate use is a read-only load_file() in production_head, the
    comparison basis). The shared production files are scripts/train_h0.py's to write, not this one's."""
    import inspect
    src = inspect.getsource(hstd)
    assert "save_baseline(" not in src
    assert "load_file(str(ae.BASELINE_FILE))" in src  # the one legitimate, read-only use
    assert not any("save_file(" in line and "BASELINE_FILE" in line for line in src.splitlines())
