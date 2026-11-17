import inspect

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from roadseg import cache, data
from scripts import train_h0_mixfold as mf


def _fake_tile(tmp_path, stem, domain="rural", real_png=False):
    img = tmp_path / f"{stem}_i.png"
    mask = tmp_path / f"{stem}_m.png"
    if real_png:
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(img)
        Image.fromarray(np.zeros((1024, 1024), dtype=np.uint8)).save(mask)  # load() assumes 1024x1024
    else:
        img.write_bytes(b"\x89PNG\r\n")  # never opened: load() is monkeypatched below for this test
        mask.write_bytes(b"\x89PNG\r\n")
    return data.Tile("train", domain, f"{stem}.png", img, mask, "ih", "mh")


def test_run_writes_only_the_mix_fold_tags(tmp_path, monkeypatch):
    """The two new heads land at mix_fold0/mix_fold1 and nowhere else -- fold0/fold1/mix (the production
    tags) must never be touched."""
    tiles = [_fake_tile(tmp_path, str(i)) for i in range(4)]  # ids 0,1,2,3: id64 puts all in fold 0

    def fake_load(ts, key):
        n = len(ts)
        feats = torch.zeros(n, 8, 2, 2, dtype=torch.float16)
        labels = torch.zeros(n, 16, 16, dtype=torch.uint8)
        labels[:, 8:] = 3
        return feats, labels, [t.domain for t in ts]

    written = {}

    def fake_h0_file(tag):
        p = tmp_path / f"{tag}.safetensors"
        written[tag] = p
        return p

    monkeypatch.setattr(mf, "load", fake_load)
    monkeypatch.setattr(mf.data, "read_split", lambda path: tiles)
    monkeypatch.setattr(mf.data, "fold_of", lambda t, scheme="id64": int(t.name.split(".")[0]) % 2)
    monkeypatch.setattr(mf.ae, "h0_file", fake_h0_file)
    monkeypatch.setattr(mf.ae, "CHANNELS", 8)

    mf.run(device="cpu", run_dir=tmp_path / "run")

    assert set(written) == {"mix_fold0", "mix_fold1"}
    for path in written.values():
        assert path.is_file()
        sd = load_file(str(path))
        assert all(k.startswith("head.") for k in sd)
    assert (tmp_path / "run" / "run.json").is_file()


def test_never_references_the_production_tags_in_source():
    """Static check: the module must not hardcode 'fold0'/'fold1' (the two-fold id64 production tags) or
    the bare 'mix' tag (the existing full-Train H0' head) anywhere -- only the mix_fold{k} prefix."""
    src = inspect.getsource(mf)
    for forbidden in ('"fold0"', '"fold1"', 'tag="mix"', "'mix'"):
        assert forbidden not in src


def test_cache_read_path_uses_the_configured_team_root(tmp_path, monkeypatch):
    """load() must resolve cache paths under paths.TEAM, not a hardcoded path -- so a test (or a future
    config change) can redirect it without editing this file."""
    monkeypatch.setattr(mf.paths, "TEAM", tmp_path)
    key = mf.ae.cache_key()
    tile = _fake_tile(tmp_path, "100", real_png=True)
    p = cache.path_for(tmp_path / "features", key, tile)
    p.parent.mkdir(parents=True, exist_ok=True)
    cache.write(p, torch.zeros(mf.ae.CHANNELS, mf.ae.GRID, mf.ae.GRID, dtype=torch.float16), key,
               tile.image_sha256)
    feats, labels, doms = mf.load([tile], key)
    assert feats.shape == (1, mf.ae.CHANNELS, mf.ae.GRID, mf.ae.GRID)
    assert doms == ["rural"]
