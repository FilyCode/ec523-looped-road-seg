"""roadseg/encoders/side_v3l_2048.py (W10): DINOv3-L/16 encoded at 2048 px, area-pooled to the 64x64 grid.
CPU only, no weights: stand-in ViTs, or the timm DINOv3 architecture shrunk with random init."""
import ast
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from roadseg import cache, data
from roadseg.encoders import common, dinov2, side_v3l
from roadseg.encoders import side_v3l_2048 as m

REPO = Path(__file__).resolve().parents[1]


class InputViT(torch.nn.Module):
    """Stand-in with 5 prefix tokens (DINOv3: cls + 4 registers) whose patch tokens depend on the input:
    token (i, j), channel c = mean of the normalised patch (i, j) times (c + 1), so pooling is checked on
    content that varies across the grid, not on a constant."""

    num_prefix_tokens = 5

    def __init__(self, dim=4):
        super().__init__()
        self.embed_dim = dim

    def forward_features(self, x):
        g = x.shape[-1] // m.PATCH
        p = F.avg_pool2d(x.mean(1, keepdim=True), m.PATCH).flatten(1)            # [B, g*g]
        tok = p[..., None] * torch.arange(1, self.embed_dim + 1, dtype=x.dtype)    # [B, g*g, C]
        assert tok.shape[1] == g * g
        return torch.cat([torch.full((x.shape[0], 5, self.embed_dim), -7.0), tok], dim=1)


def tiny_dinov3(img_size):
    import timm

    return timm.create_model(side_v3l.VIT_NAME, pretrained=False, img_size=img_size, depth=2, embed_dim=64,
                             num_heads=4).eval()


def test_constants_name_the_pooled_64_grid_and_the_shared_weights():
    assert (m.IMG_SIZE, m.PATCH, m.POOL, m.GRID) == (2048, 16, 2, 64)
    assert m.GRID == side_v3l.GRID == 1024 // 16
    assert m.VIT_NAME == side_v3l.VIT_NAME and m.CHANNELS == side_v3l.CHANNELS == 1024
    assert m.ENCODER_FILE == side_v3l.ENCODER_FILE            # the 1024 px weights, never a copy
    assert m.ENCODER_FILE.parent != m.WEIGHTS_DIR


def test_name_files_and_preprocess_never_collide_with_side_v3l():
    assert m.NAME != side_v3l.NAME and m.PREPROCESS != side_v3l.PREPROCESS
    assert m.WEIGHTS_DIR != side_v3l.WEIGHTS_DIR and m.WEIGHTS_DIR.name == m.NAME
    assert m.BASELINE_FILE != side_v3l.BASELINE_FILE and m.BASELINE_FILE.parent == m.WEIGHTS_DIR
    for tag in ("fold0", "fold1", "mix"):
        assert m.h0_file(tag) != side_v3l.h0_file(tag) and m.h0_file(tag).parent == m.WEIGHTS_DIR


def test_cache_key_and_cache_dir_differ_from_side_v3l(monkeypatch):
    """Same weights file, so the weights hash is equal: NAME alone must separate the cache directories and
    NAME + PREPROCESS the cache keys (a 1024 px feature file must fail cache.read under the 2048 key)."""
    monkeypatch.setattr(data, "sha256", lambda _path: "ab" * 32)   # no 1.2 GB read
    k2048, k1024 = m.cache_key(), side_v3l.cache_key()
    assert k2048.weights_sha256 == k1024.weights_sha256
    assert k2048 != k1024 and k2048.encoder == m.NAME and k2048.preprocess == m.PREPROCESS
    t = SimpleNamespace(domain="rural", name="1.png", split="train")
    d2048, d1024 = cache.path_for("/r", k2048, t).parts[2], cache.path_for("/r", k1024, t).parts[2]
    assert d2048 == f"{m.NAME}-{'ab' * 6}" and d1024 == f"{side_v3l.NAME}-{'ab' * 6}"


def test_cache_read_refuses_a_1024_feature_file_under_the_2048_key(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "sha256", lambda _path: "ab" * 32)
    path = tmp_path / "f.safetensors"
    cache.write(path, torch.zeros(2, 4, 4, dtype=torch.float16), side_v3l.cache_key(), "img")
    with pytest.raises(cache.CacheMismatch):
        cache.read(path, m.cache_key(), "img")


def test_encode_of_a_1024_tile_is_avg_pool_of_the_128_grid():
    vit = InputViT()
    rgb = torch.rand(2, 3, 1024, 1024, generator=torch.Generator().manual_seed(0))
    f = m.encode(vit, rgb)
    raw = common.encode_any(vit, rgb, 2048, patch=16)
    assert raw.shape == (2, 4, 128, 128)
    assert f.shape == (2, 4, 64, 64) and f.dtype == torch.float32
    assert torch.equal(f, F.avg_pool2d(raw, kernel_size=2, stride=2).half().float())
    assert f.std() > 0                                         # content varies: not a constant-map tautology
    assert torch.equal(f, f.half().float())                    # the cache stores exactly these values


def test_encode_runs_the_vit_at_2048_not_1024():
    seen = []

    class Spy(InputViT):
        def forward_features(self, x):
            seen.append(tuple(x.shape[-2:]))
            return super().forward_features(x)

    m.encode(Spy(), torch.rand(1, 3, 1024, 1024))
    assert seen == [(2048, 2048)]


def test_encode_on_the_real_dinov3_architecture_keeps_the_pooled_grid():
    """Shrunk timm DINOv3 (RoPE, 5 prefix tokens) built at twice the tile side: a 64 px tile gives the
    64 // 16 = 4 grid after pooling, equal to avg_pool2d of the raw 8x8 token grid."""
    vit = tiny_dinov3(128)
    rgb = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        f = m.encode_at(vit, rgb, 128)
        raw = common.encode_any(vit, rgb, 128, patch=16)
    assert raw.shape == (1, 64, 8, 8) and f.shape == (1, 64, 4, 4)
    assert torch.equal(f, F.avg_pool2d(raw, 2).half().float())


@pytest.mark.parametrize("img_size,ok", [(2048, True), (128, True), (2040, False), (48, False)])
def test_out_grid_needs_a_multiple_of_patch_times_pool(img_size, ok):
    if ok:
        assert m.out_grid(img_size) == img_size // 32
    else:
        with pytest.raises(ValueError):
            m.out_grid(img_size)


def test_adapter_passes_the_grid_check_for_a_1024_tile_and_rejects_others():
    """The 1024 px tile's side // 16 == 64 == pooled grid of a 2048 px encoder; side_v3l's own check
    (side // 16 == img_size // PATCH = 128) would refuse it, which is why the adapter is not reused."""
    a = m._Adapter(InputViT(), dinov2.H0Head(4), 2048)
    with torch.no_grad():
        f, y = a(torch.rand(1, 3, 1024, 1024))
    assert f.shape == (1, 4, 64, 64) and y.shape == (1, 1, 1024, 1024) and a.feature_channels == 4
    with pytest.raises(ValueError, match="pooled encoder grid 64"):
        a(torch.rand(1, 3, 2048, 2048))
    with pytest.raises(ValueError, match="square"):
        a(torch.rand(1, 3, 1024, 1008))
    with pytest.raises(ValueError):
        side_v3l._Adapter(InputViT(), dinov2.H0Head(4), 2048)(torch.rand(1, 3, 1024, 1024))


def test_adapter_passes_the_staff_runner_with_the_hand_in_refiner():
    """Staff predict.predict_tensor (logit shape, one core call per step) and cli/submission's RGB readout
    (with_rgb: tile side an integer multiple of the feature grid), on a 128 px tile -> 8x8 pooled grid."""
    import predict  # staff, unchanged
    from submission.model import build_refiner, rgb_baseline

    torch.manual_seed(0)
    base = rgb_baseline(m._Adapter(InputViT(dim=8), dinov2.H0Head(8), 256).eval())
    model = build_refiner(base.feature_channels).eval()
    trace, calls = predict.predict_tensor(base, model, torch.rand(1, 3, 128, 128), steps=2)
    assert calls == 2 and len(trace) == 3 and trace[-1].shape == (1, 1, 128, 128)


def test_baseline_round_trip_and_refusal_of_a_1024_baseline(tmp_path, monkeypatch):
    """save_baseline writes this module's preprocess / img_size / pool; load_baseline gives the pooled adapter
    with identical features, and refuses side_v3l's 1024 px baseline metadata (no silent 1024 fallback)."""
    monkeypatch.setattr(m, "IMG_SIZE", 128)
    monkeypatch.setattr(m, "WEIGHTS_DIR", tmp_path / "w")
    monkeypatch.setattr(m, "BASELINE_FILE", tmp_path / "w" / "baseline_h0_v1.safetensors")
    monkeypatch.setattr(data, "sha256", lambda _path: "cd" * 32)
    vit = tiny_dinov3(128)
    monkeypatch.setattr(m, "load_encoder", lambda _device: vit)
    monkeypatch.setattr(m.dinov2, "build_vit", lambda _name, img_size: tiny_dinov3(img_size))
    head = dinov2.H0Head(64).eval()
    m.save_baseline(head)
    assert m.BASELINE_FILE.is_file()                          # save_baseline created WEIGHTS_DIR itself
    a = m.load_baseline(m.BASELINE_FILE, "cpu")
    assert isinstance(a, m._Adapter) and a.img_size == 128 and a.grid == 4
    rgb = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        f, y = a(rgb)
        assert torch.equal(f, m.encode_at(vit, rgb, 128))
    assert y.shape == (1, 1, 64, 64)

    sd = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    sd.update({f"head.{k}": v.contiguous() for k, v in head.state_dict().items()})
    v1024 = tmp_path / "v1024.safetensors"
    save_file(sd, str(v1024), metadata={"vit_name": side_v3l.VIT_NAME, "img_size": "128", "patch": "16",
                                        "preprocess": side_v3l.PREPROCESS})
    with pytest.raises(ValueError, match="preprocess"):
        m.load_baseline(v1024, "cpu")
    wrong_size = tmp_path / "wrong_size.safetensors"
    save_file(sd, str(wrong_size), metadata={"vit_name": side_v3l.VIT_NAME, "img_size": "1024",
                                             "preprocess": m.PREPROCESS})
    with pytest.raises(ValueError, match="img_size"):
        m.load_baseline(wrong_size, "cpu")


def test_env_redirect_selects_this_module_in_a_fresh_interpreter():
    code = "from roadseg.encoder_select import active_encoder as a; print(a.NAME, a.IMG_SIZE, a.GRID)"
    env = {**os.environ, "ROADSEG_ENCODER_MODULE": "roadseg.encoders.side_v3l_2048",
           "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "cli")])}
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["dinov3_l16_2048p", "2048", "64"]


# Scripts the W10 job chain runs under ROADSEG_ENCODER_MODULE. A direct `roadseg.active_encoder` import in
# any of them silently uses the DINOv2 encoder instead (DECISIONS D050, D056: six such bugs on this track).
CHAIN_SCRIPTS = ("save_encoder", "build_cache", "train_h0", "train_refiner", "run_eval", "run_predict")


def direct_active_encoder_imports(source):
    out = []
    for n in ast.walk(ast.parse(source)):
        if isinstance(n, ast.ImportFrom) and (n.module == "roadseg.active_encoder" or (
                n.module == "roadseg" and any(a.name == "active_encoder" for a in n.names))):
            out.append(n.lineno)
        elif isinstance(n, ast.Import) and any(a.name == "roadseg.active_encoder" for a in n.names):
            out.append(n.lineno)
    return out


def test_chain_scripts_read_the_encoder_through_encoder_select():
    assert direct_active_encoder_imports("from roadseg import active_encoder as ae\n") == [1]   # can fail
    assert direct_active_encoder_imports("from roadseg.active_encoder import load_baseline\n") == [1]
    assert direct_active_encoder_imports("from roadseg.encoder_select import active_encoder\n") == []
    bad = {s: direct_active_encoder_imports((REPO / "scripts" / f"{s}.py").read_text())
           for s in CHAIN_SCRIPTS}
    assert {s: v for s, v in bad.items() if v} == {}
