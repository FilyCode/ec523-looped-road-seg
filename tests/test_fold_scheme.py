import json

import pytest

from roadseg import data


def _tile(domain, stem):
    return data.Tile("train", domain, f"{stem}.png", None, None, "", "")


@pytest.fixture
def region_file(tmp_path, monkeypatch):
    path = tmp_path / "folds_region_v1.json"
    path.write_text(json.dumps({"scheme": "region_v1", "folds": {"rural/0": 1, "urban/1500": 0}}))
    monkeypatch.setitem(data.FOLD_FILES, "region_v1", path)
    data.region_fold_table.cache_clear()
    yield path
    data.region_fold_table.cache_clear()


def test_default_scheme_is_the_id_blocks():
    tiles = [_tile("rural", i) for i in range(0, 256, 7)]
    assert [data.fold_of(t) for t in tiles] == [int(t.name[:-4]) // 64 % 2 for t in tiles]
    assert [data.fold_of(t, "id64") for t in tiles] == [data.fold_of(t) for t in tiles]


def test_region_scheme_reads_the_fold_file(region_file):
    assert data.fold_of(_tile("rural", 0), "region_v1") == 1     # id64 would say 0
    assert data.fold_of(_tile("urban", 1500), "region_v1") == 0  # id64 would say 1500 // 64 % 2 = 1


def test_region_scheme_rejects_a_tile_missing_from_the_fold_file(region_file):
    with pytest.raises(ValueError, match="rural/5.*not in"):
        data.fold_of(_tile("rural", 5), "region_v1")


def test_region_scheme_rejects_a_file_of_another_scheme(region_file):
    region_file.write_text(json.dumps({"scheme": "id64", "folds": {"rural/0": 1}}))
    with pytest.raises(ValueError, match="records scheme 'id64'"):
        data.fold_of(_tile("rural", 0), "region_v1")


def test_unknown_scheme_rejected():
    with pytest.raises(ValueError, match="fold scheme 'blocks' unknown"):
        data.fold_of(_tile("rural", 0), "blocks")


def test_tileset_yields_the_fold_of_its_scheme(region_file, tmp_path, monkeypatch):
    import numpy as np
    import torch
    from PIL import Image

    from roadseg import train
    region_file.write_text(json.dumps({"scheme": "region_v1", "folds": {"rural/0": 1, "rural/64": 0}}))
    tiles = []
    for stem in (0, 64):
        mask = tmp_path / f"{stem}.png"
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(mask)
        tiles.append(data.Tile("train", "rural", f"{stem}.png", None, mask, "sha", ""))
    monkeypatch.setattr(train.cache, "read", lambda *a: torch.zeros(1))
    monkeypatch.setattr(train.cache, "path_for", lambda *a: None)
    folds = {s: [train.TileSet(tiles, "k", tmp_path, **kw)[i][2] for i in (0, 1)]
             for s, kw in (("id64", {}), ("region_v1", {"fold_scheme": "region_v1"}))}
    assert folds == {"id64": [0, 1], "region_v1": [1, 0]}


def _save_heads(tmp_path, prefix, scheme):
    """Two random H0 heads saved as scripts/train_h0.py saves them; scheme None = legacy (no metadata)."""
    import torch
    from safetensors.torch import save_file

    from roadseg.encoders import dinov2
    heads = []
    for k in (0, 1):
        torch.manual_seed(k)
        h = dinov2.H0Head(8)
        save_file({f"head.{n}": v.contiguous() for n, v in h.state_dict().items()},
                  str(tmp_path / f"h0_{prefix}{k}.safetensors"),
                  metadata=None if scheme is None else {"fold_scheme": scheme})
        heads.append(h)
    return heads


@pytest.fixture
def tr(monkeypatch, tmp_path):
    import sys

    from roadseg import active_encoder as ae
    from roadseg.encoders import dinov2
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    monkeypatch.delitem(sys.modules, "train_refiner", raising=False)
    import train_refiner
    monkeypatch.setattr(ae, "h0_file", lambda tag: tmp_path / f"h0_{tag}.safetensors")
    monkeypatch.setattr(ae, "CHANNELS", 8)
    monkeypatch.setattr(dinov2.H0Head, "cuda", lambda self: self)
    return train_refiner


def test_load_fold_heads_reads_the_scheme_head_set(tr, tmp_path):
    import torch
    saved = _save_heads(tmp_path, "region_v1_fold", "region_v1")
    _save_heads(tmp_path, "fold", None)  # the legacy id64 set sits beside it
    got = tr.load_fold_heads({"fold_scheme": "region_v1"})
    for g, s in zip(got, saved, strict=True):
        pairs = zip(g.state_dict().values(), s.state_dict().values(), strict=True)
        assert all(torch.equal(a, b) for a, b in pairs)


def test_legacy_heads_without_metadata_count_as_id64(tr, tmp_path):
    _save_heads(tmp_path, "fold", None)
    assert len(tr.load_fold_heads({})) == 2


@pytest.mark.parametrize("cfg, files", [
    ({"fold_scheme": "region_v1", "fold_heads": "fold"}, ("fold", None)),           # legacy id64 heads
    ({"fold_heads": "region_v1_fold"}, ("region_v1_fold", "region_v1")),            # region heads, id64 folds
    ({"fold_scheme": "region_v1"}, ("region_v1_fold", "id64")),
])
def test_head_set_of_another_scheme_rejected(tr, tmp_path, cfg, files):
    _save_heads(tmp_path, *files)
    with pytest.raises(ValueError, match="trained on fold scheme"):
        tr.load_fold_heads(cfg)


def test_unknown_config_fold_scheme_rejected(tr):
    with pytest.raises(ValueError, match="config fold_scheme 'blocks' unknown"):
        tr.load_fold_heads({"fold_scheme": "blocks"})
