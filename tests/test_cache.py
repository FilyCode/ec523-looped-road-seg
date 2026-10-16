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
