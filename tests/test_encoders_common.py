import pytest
import torch

from roadseg.encoders import common as enc_common
from roadseg.encoders import dinov2


class FakeMultiLayerViT(torch.nn.Module):
    """Minimal stand-in exposing forward_intermediates: each of `depth` blocks returns a distinct constant
    feature map, already reshaped NCHW (mirrors what timm's output_fmt="NCHW" + norm does)."""

    def __init__(self, patch, dim=4, depth=6, prefix=1):
        super().__init__()
        self.patch, self.embed_dim, self.num_prefix_tokens, self.depth = patch, dim, prefix, depth
        self.patch_embed = type("pe", (), {"patch_size": (patch, patch)})()

    def forward_intermediates(self, x, indices, norm, output_fmt, intermediates_only):
        assert norm and output_fmt == "NCHW" and intermediates_only
        g = x.shape[-1] // self.patch
        n_layers = indices if isinstance(indices, int) else len(indices)
        return [torch.full((x.shape[0], self.embed_dim, g, g), float(k)) for k in range(n_layers)]


@pytest.mark.parametrize("patch,img_size", [(14, 896), (16, 1024), (16, 512)])
def test_encode_multilayer_grid_follows_the_patch_size(patch, img_size):
    vit = FakeMultiLayerViT(patch, dim=4)
    f = enc_common.encode_multilayer(vit, torch.zeros(1, 3, 64, 64), img_size, patch, n_layers=4)
    g = img_size // patch
    assert f.shape == (1, 4 * 4, g, g)


def test_encode_multilayer_concatenates_in_block_order():
    vit = FakeMultiLayerViT(16, dim=2)
    f = enc_common.encode_multilayer(vit, torch.zeros(1, 3, 64, 64), 64, 16, n_layers=3)
    assert f.shape == (1, 6, 4, 4)
    # block k fills channels [2k, 2k+1] with constant value k
    for k in range(3):
        assert torch.all(f[0, 2 * k:2 * k + 2] == float(k))


def test_encode_multilayer_n_layers_1_matches_encode_any_shape():
    """The degenerate "last layer only" case should give the same geometry as encode_any (not bit-exact --
    different code path through timm -- just the same channel count and grid)."""
    from tests.test_encoder_probe import FakeViT
    patch, img_size = 16, 64
    rgb = torch.zeros(1, 3, img_size, img_size)
    one = enc_common.encode_multilayer(FakeMultiLayerViT(patch, dim=8), rgb, img_size, patch, n_layers=1)
    last = enc_common.encode_any(FakeViT(patch, dim=8), rgb, img_size, patch)
    assert one.shape == last.shape


def test_encode_multilayer_returns_float32_after_the_half_roundtrip():
    vit = FakeMultiLayerViT(16, dim=4)
    f = enc_common.encode_multilayer(vit, torch.zeros(1, 3, 64, 64), 64, 16, n_layers=2)
    assert f.dtype == torch.float32


def test_encode_multilayer_rejects_a_grid_mismatch():
    """If forward_intermediates ever returned a grid that does not match img_size // patch, fail loudly
    instead of silently feeding H0 a misaligned feature map."""
    class WrongGrid(FakeMultiLayerViT):
        def forward_intermediates(self, x, indices, norm, output_fmt, intermediates_only):
            return [torch.zeros(x.shape[0], self.embed_dim, 1, 1)]

    with pytest.raises(ValueError):
        enc_common.encode_multilayer(WrongGrid(16, dim=4), torch.zeros(1, 3, 64, 64), 64, 16, n_layers=1)


def test_build_and_encode_any_round_trip_on_a_real_small_model(tmp_path):
    """Cheap real-model smoke (random init, ~2 s, no network): common.build + common.encode_any produce the
    documented geometry for an actual timm ViT, not just the FakeViT stand-ins above."""
    from safetensors.torch import save_file

    vit = dinov2.build_vit("vit_base_patch14_dinov2.lvd142m", 56)  # tiny img for speed
    weights = tmp_path / "e.safetensors"
    save_file(vit.state_dict(), str(weights))
    built = enc_common.build("vit_base_patch14_dinov2.lvd142m", 56, weights, "cpu")
    f = enc_common.encode_any(built, torch.rand(1, 3, 56, 56), 56, 14)
    assert f.shape == (1, built.embed_dim, 4, 4)
