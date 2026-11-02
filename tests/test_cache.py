import pytest
import torch

from roadseg import cache

KEY = cache.CacheKey("dinov2_b14_896", "a" * 64, "p1")


def test_roundtrip(tmp_path):
    f = torch.randn(8, 4, 4).half()
    p = tmp_path / "x.safetensors"
    cache.write(p, f, KEY, "img")
    assert torch.equal(cache.read(p, KEY, "img"), f)


@pytest.mark.parametrize("key,img", [
    (cache.CacheKey("other", "a" * 64, "p1"), "img"),
    (cache.CacheKey("dinov2_b14_896", "b" * 64, "p1"), "img"),
    (cache.CacheKey("dinov2_b14_896", "a" * 64, "p2"), "img"),
    (KEY, "different-image"),
])
def test_mismatch_refused(tmp_path, key, img):
    p = tmp_path / "x.safetensors"
    cache.write(p, torch.zeros(2, 2, 2).half(), KEY, "img")
    with pytest.raises(cache.CacheMismatch):
        cache.read(p, key, img)


def test_write_refuses_non_fp16(tmp_path):
    with pytest.raises(ValueError):
        cache.write(tmp_path / "x.safetensors", torch.zeros(2, 2, 2), KEY, "img")


def test_aug_variant_tags_separate_paths_and_script_accepts_them():
    from pathlib import Path

    from roadseg import data
    from roadseg.train import AUG_VARIANTS
    t = data.Tile("train", "urban", "000.png", Path("i"), Path("m"), "s", "s")
    paths = {v: cache.path_for("/r", KEY, t, v) for v in ("clean", "stress1001", *AUG_VARIANTS)}
    assert AUG_VARIANTS == {"aug_hflip": 1, "aug_vflip": 2, "aug_rot90": 3, "aug_rot180": 4, "aug_rot270": 5}
    assert len(set(paths.values())) == 7
    assert all(v in p.parts for v, p in paths.items())
    src = (Path(__file__).resolve().parents[1] / "scripts" / "build_cache.py").read_text()
    assert "*AUG_VARIANTS" in src and "signals.dihedral(rgb, AUG_VARIANTS.get(args.variant, 0))" in src
