import torch

from roadseg.encoders import dinov2

TINY = dict(name="vit_small_patch14_dinov2", img_size=112)


def tiny_adapter():
    torch.manual_seed(0)
    vit = dinov2.build_vit(**TINY)
    head = dinov2.H0Head(vit.embed_dim)
    return dinov2.DinoAdapter(vit, head, TINY["img_size"]).eval()


def test_adapter_contract_shapes():
    ad = tiny_adapter()
    x = torch.rand(2, 3, 128, 128)
    f, y = ad(x)
    assert ad.feature_channels == 384
    assert f.shape == (2, 384, 8, 8)          # 128 / 16 = 8 = 112 / 14
    assert y.shape == (2, 1, 128, 128)
    assert f.dtype == torch.float32


def test_encode_is_fp16_roundtripped_and_deterministic():
    ad = tiny_adapter()
    x = torch.rand(1, 3, 128, 128)
    f1 = dinov2.encode(ad.vit, x, 112)
    f2 = dinov2.encode(ad.vit, x, 112)
    assert torch.equal(f1, f2)
    assert torch.equal(f1, f1.half().float())


def test_save_load_roundtrip_bit_exact(tmp_path):
    ad = tiny_adapter()
    path = tmp_path / "base.safetensors"
    dinov2.save_baseline(path, ad.vit, ad.head, {"vit_name": TINY["name"], "img_size": "112"})
    ad2 = dinov2.load_baseline_file(path, "cpu")
    x = torch.rand(1, 3, 128, 128)
    with torch.inference_mode():
        a, b = ad(x), ad2(x)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not any(p.requires_grad for p in ad2.parameters())
