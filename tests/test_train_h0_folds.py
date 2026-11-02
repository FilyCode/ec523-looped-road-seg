import json
import sys

import pytest
import torch

from roadseg import active_encoder as ae
from roadseg import data, paths, runlog
from roadseg import train_h0 as th


@pytest.fixture
def h0(monkeypatch):
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    monkeypatch.delitem(sys.modules, "train_h0", raising=False)
    import train_h0
    return train_h0


def test_region_scheme_trains_only_fold_heads_on_region_folds(h0, monkeypatch, tmp_path):
    tiles = [data.Tile("train", dom, f"{i}.png", None, None, "", "") for dom, i in
             (("rural", 0), ("rural", 1), ("urban", 1400), ("urban", 1401))]
    fold_file = tmp_path / "folds.json"   # id64 would put every tile in fold 0
    folds = {"rural/0": 0, "rural/1": 1, "urban/1400": 1, "urban/1401": 0}
    fold_file.write_text(json.dumps({"scheme": "region_v1", "folds": folds}))
    monkeypatch.setitem(data.FOLD_FILES, "region_v1", fold_file)
    data.region_fold_table.cache_clear()
    dev = data.Tile("dev", "rural", "9.png", None, None, "", "")
    monkeypatch.setattr(data, "read_split", lambda p: [*tiles, dev])
    monkeypatch.setattr(ae, "cache_key", lambda: type("K", (), {"__dict__": {}})())
    ids = torch.arange(4.0)
    monkeypatch.setattr(h0, "load", lambda ts, key: (ids.view(4, 1, 1, 1), ids.view(4, 1, 1),
                                                      [t.domain for t in ts]))
    fits, saved, scored = [], {}, []
    monkeypatch.setattr(th, "fit", lambda f, lab, seed, tag, **kw:
                        fits.append((tag, seed, f.flatten().tolist())) or tag)
    monkeypatch.setattr(th, "score", lambda head, f, lab, doms:
                        scored.append((head, f.flatten().tolist(), doms)) or {"overall": {"quality": 0.5}})
    monkeypatch.setattr(h0, "save_head", lambda tag, h, metadata=None: saved.setdefault(tag, metadata))
    monkeypatch.setattr(ae, "save_baseline", lambda h: pytest.fail("region scheme overwrote the baseline"))
    monkeypatch.setattr(runlog, "start", lambda d, cfg: {})
    monkeypatch.setattr(runlog, "finish", lambda d, rec, out: None)
    monkeypatch.setattr(data, "sha256", lambda p: "x")
    monkeypatch.setattr(paths, "TEAM", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_h0.py", "--fold-scheme", "region_v1"])
    h0.main()
    data.region_fold_table.cache_clear()
    assert fits == [("region_v1_fold0", 2, [0.0, 3.0]), ("region_v1_fold1", 3, [1.0, 2.0])]
    assert saved == {f"region_v1_fold{k}": {"fold_scheme": "region_v1"} for k in (0, 1)}
    assert scored == [("region_v1_fold1", [0.0, 3.0], ["rural", "urban"]),
                      ("region_v1_fold0", [1.0, 2.0], ["rural", "urban"])]
