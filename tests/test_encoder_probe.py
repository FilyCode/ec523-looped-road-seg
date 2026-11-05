import numpy as np
import pytest
import torch
from PIL import Image

from scripts import encoder_probe as ep  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

# --- arm spec parsing --------------------------------------------------------------------------

def test_parse_arm_without_weights():
    name, vit, img, w = ep.parse_arm("ctl=vit_base_patch14_dinov2.lvd142m@896")
    assert (name, vit, img, w) == ("ctl", "vit_base_patch14_dinov2.lvd142m", 896, None)


def test_parse_arm_with_weights_path():
    name, vit, img, w = ep.parse_arm("v3=vit_base_patch16_dinov3.lvd1689m@1024:/w/encoder.safetensors")
    assert name == "v3" and vit == "vit_base_patch16_dinov3.lvd1689m" and img == 1024
    assert str(w) == "/w/encoder.safetensors"


def test_parse_arm_rejects_a_missing_image_size():
    """An arm without @SIZE must fail loudly rather than default to the control's 896."""
    with pytest.raises(ValueError):
        ep.parse_arm("v3=vit_base_patch16_dinov3.lvd1689m")


# --- encode_any: the patch-aware replacement for the hardcoded //14 --------------------------

class FakeViT(torch.nn.Module):
    """Minimal stand-in: one prefix token, then grid*grid patch tokens of a known value."""

    def __init__(self, patch, dim=8, prefix=1):
        super().__init__()
        self.patch, self.embed_dim, self.num_prefix_tokens = patch, dim, prefix
        self.patch_embed = type("pe", (), {"patch_size": (patch, patch)})()

    def forward_features(self, x):
        g = x.shape[-1] // self.patch
        n = g * g
        tok = torch.arange(n, dtype=torch.float32).view(1, n, 1).expand(x.shape[0], n, self.embed_dim)
        prefix = torch.zeros(x.shape[0], self.num_prefix_tokens, self.embed_dim)
        return torch.cat([prefix, tok], dim=1)


@pytest.mark.parametrize("patch,img_size", [(14, 896), (16, 1024), (16, 512)])
def test_encode_any_grid_follows_the_patch_size(patch, img_size):
    vit = FakeViT(patch)
    f = ep.encode_any(vit, torch.zeros(1, 3, 1024, 1024), img_size, patch)
    g = img_size // patch
    assert f.shape == (1, 8, g, g)


def test_encode_any_drops_the_prefix_tokens():
    """A model with registers must not leak them into the feature grid."""
    f4 = ep.encode_any(FakeViT(16, prefix=5), torch.zeros(1, 3, 64, 64), 64, 16)
    assert f4.shape == (1, 8, 4, 4)
    assert f4[0, 0, 0, 0] == 0.0 and f4[0, 0, 3, 3] == 15.0   # token order preserved, 0..15


def test_encode_any_is_row_major_like_dinov2_encode():
    f = ep.encode_any(FakeViT(16), torch.zeros(1, 3, 64, 64), 64, 16)
    assert torch.equal(f[0, 0], torch.arange(16, dtype=torch.float32).view(4, 4))


def test_encode_any_returns_float32_after_the_half_roundtrip():
    f = ep.encode_any(FakeViT(16), torch.zeros(1, 3, 64, 64), 64, 16)
    assert f.dtype == torch.float32


def test_dinov2_encode_cannot_serve_patch16_which_is_why_encode_any_exists():
    """Pins the reason for the duplicate: the shared helper divides by 14 whatever the model is.

    Patch 14 at 896 px gives the 64x64 grid it assumes; patch 16 at 1024 px gives the same 4096 tokens
    but the helper still asks for 1024//14 = 73 per side, so the reshape fails instead of silently
    producing the wrong geometry. `encode_any` reads the patch size off the model and gets 64x64 for both.
    """
    from roadseg.encoders import dinov2
    assert dinov2.encode(FakeViT(14), torch.zeros(1, 3, 1024, 1024), 896).shape[-2:] == (64, 64)
    with pytest.raises(RuntimeError):
        dinov2.encode(FakeViT(16), torch.zeros(1, 3, 1024, 1024), 1024)
    assert ep.encode_any(FakeViT(16), torch.zeros(1, 3, 1024, 1024), 1024, 16).shape[-2:] == (64, 64)


# --- tile loading ------------------------------------------------------------------------------

def test_tile_scales_rgb_and_returns_the_raw_label(tmp_path):
    """The raw label goes to staff image_counts, which derives road and valid itself."""
    lab = np.full((8, 8), 1, np.uint8)
    lab[2:4] = 3            # road
    lab[3] = 0              # ... half of it is no-data
    Image.fromarray(lab).save(tmp_path / "l.png")
    Image.fromarray(np.full((8, 8, 3), 255, np.uint8)).save(tmp_path / "i.png")
    rgb, out = ep.tile({"image": str(tmp_path / "i.png"), "label": str(tmp_path / "l.png")}, "cpu")
    assert rgb.shape == (1, 3, 8, 8) and float(rgb.max()) == 1.0
    assert out.dtype == np.uint8 and np.array_equal(out, lab)
    assert ((out == ep.ROAD) & (out != ep.IGNORE)).sum() == 8   # row 2 only; row 3 is ignore


# --- the control check: does the harness reproduce a stored first guess? ----------------------

def _mask_pair(tmp_path, tid, stored, probe):
    for root, arr in (("eval/pred_k0/masks", stored), ("masks/ctl", probe)):
        p = tmp_path / root / f"{tid}.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((arr.astype(np.uint8) * 255)).save(p)


def test_control_check_passes_on_identical_masks(tmp_path):
    m = np.zeros((16, 16), bool)
    m[4:8] = True
    _mask_pair(tmp_path, "rural_1", m, m)
    r = ep.verify_against(tmp_path / "eval", "ctl", tmp_path / "masks", [{"tile": "rural_1"}])
    assert r["status"] == "OK" and r["pixel_agreement"] == 1.0
    assert r["tiles"][0]["differing_px"] == 0


def test_control_check_tolerates_a_few_bf16_pixels(tmp_path):
    """The stored masks come from another GPU under autocast; the gate is 0.999, not equality."""
    a = np.zeros((100, 100), bool)
    a[40:60] = True
    b = a.copy()
    b[40, :5] = False                       # 5 px of 10,000 -> 0.9995 agreement
    _mask_pair(tmp_path, "rural_1", a, b)
    r = ep.verify_against(tmp_path / "eval", "ctl", tmp_path / "masks", [{"tile": "rural_1"}])
    assert r["status"] == "OK" and r["tiles"][0]["differing_px"] == 5


def test_control_check_flags_a_real_mismatch(tmp_path):
    a = np.zeros((32, 32), bool)
    a[8:24] = True
    _mask_pair(tmp_path, "rural_1", a, ~a)
    r = ep.verify_against(tmp_path / "eval", "ctl", tmp_path / "masks", [{"tile": "rural_1"}])
    assert r["status"] == "MISMATCH" and r["pixel_agreement"] == 0.0


def test_control_check_uses_the_worst_tile_not_the_average(tmp_path):
    """One broken tile among many good ones must not be averaged away."""
    good = np.zeros((100, 100), bool)
    good[10:20] = True
    _mask_pair(tmp_path, "rural_1", good, good)
    _mask_pair(tmp_path, "rural_2", good, ~good)
    r = ep.verify_against(tmp_path / "eval", "ctl", tmp_path / "masks",
                          [{"tile": "rural_1"}, {"tile": "rural_2"}])
    assert r["pixel_agreement"] == 0.5 and r["worst_tile_agreement"] == 0.0
    assert r["status"] == "MISMATCH"


def test_staff_masks_are_not_valid_masked_which_is_the_convention_the_probe_matches():
    """Why the probe writes `prob >= 0.5` and not `prob >= 0.5 & valid`.

    The staff runner saves the raw threshold, so a mask can hold road inside no-data; the metric masks
    by valid separately. Writing the masked version made the probe read 0 road pixels on rural/3479,
    where every detected pixel lies in the tile's no-data half, against 11340 in the stored mask --
    a convention difference that looked like a numerical one.
    """
    from metrics import image_counts, summarize
    lab = np.full((64, 64), 1, np.uint8)
    lab[:32] = ep.IGNORE                    # top half is no-data
    lab[40:48] = ep.ROAD
    prob = np.zeros((64, 64), np.float32)
    prob[8:16] = 1.0                        # detection entirely inside the no-data half
    raw, masked = prob >= 0.5, (prob >= 0.5) & (lab != ep.IGNORE)
    assert raw.sum() == 512 and masked.sum() == 0
    assert summarize(image_counts(prob, lab))["road_iou"] == 0.0   # metric ignores it either way


def test_probe_scores_a_perfect_and_an_empty_prediction_the_staff_way(tmp_path):
    """Pins the metric call the probe makes: image_counts(probability, raw_label), threshold 0.5."""
    from metrics import image_counts, summarize
    lab = np.full((32, 32), 1, np.uint8)
    lab[12:16] = ep.ROAD
    perfect = (lab == ep.ROAD).astype(np.float32)
    assert summarize(image_counts(perfect, lab))["quality"] == pytest.approx(1.0)
    empty = np.zeros_like(perfect)
    assert summarize(image_counts(empty, lab))["road_iou"] == 0.0
