"""The per-fold CV eval baseline (scripts/screen.py build_cv_baseline) follows the encoder module
roadseg.encoder_select selects (ROADSEG_ENCODER_MODULE): a DINOv3-L CV run must get a baseline that
side_v3l.load_baseline accepts (its preprocess tag and patch), and DINOv2 runs keep the old file exactly.
CPU only: tiny stand-in encoder, no weights read."""
import ast
import os
import subprocess
import sys

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from roadseg import active_encoder, data
from roadseg.encoders import dinov2, side_v3l
from scripts import screen

C = 8  # stand-in channel count of the tiny encoder and heads


class _TinyVit(torch.nn.Linear):
    def __init__(self):
        super().__init__(2, 2)
        self.embed_dim = C


def _vit(device):
    torch.manual_seed(99)
    return _TinyVit()


def _meta(path):
    with safe_open(str(path), "pt") as f:
        return f.metadata()


def _redirect(monkeypatch, tmp_path, module):
    """screen's encoder module -> `module` with its files under tmp_path and every CV head written there."""
    monkeypatch.setattr(screen, "ae", module)
    monkeypatch.setattr(module, "h0_file", lambda tag: tmp_path / f"h0_{tag}.safetensors")
    monkeypatch.setattr(module, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(module, "CHANNELS", C)
    (tmp_path / "encoder.safetensors").write_bytes(b"enc")
    monkeypatch.setattr(module, "ENCODER_FILE", tmp_path / "encoder.safetensors")
    monkeypatch.setattr(dinov2, "build_vit", lambda name, img_size, pretrained=False: _TinyVit())
    for i, ex in enumerate(data.cv_head_sets("cv5_v1")):
        torch.manual_seed(i)
        h = dinov2.H0Head(C)
        save_file({f"head.{n}": v.contiguous() for n, v in h.state_dict().items()},
                  str(module.h0_file(data.cv_head_tag("cv5_v1", ex))),
                  metadata={"fold_scheme": "cv5_v1", "excluded_folds": ",".join(map(str, ex))})
    return tmp_path


@pytest.fixture
def v3l(monkeypatch, tmp_path):
    return _redirect(monkeypatch, tmp_path, side_v3l)


@pytest.fixture
def v2(monkeypatch, tmp_path):
    return _redirect(monkeypatch, tmp_path, active_encoder)


def test_v3l_cv_baseline_has_the_v3l_preprocess_and_side_v3l_loads_it(v3l):
    path = screen.ensure_cv_baseline(3, load_encoder=_vit)
    assert path == v3l / "baseline_h0_cv5_v1_x3.safetensors"
    meta = _meta(path)
    assert meta["preprocess"] == side_v3l.PREPROCESS != dinov2.PREPROCESS
    assert (meta["patch"], meta["vit_name"], meta["img_size"]) == ("16", side_v3l.VIT_NAME, "1024")
    assert (meta["fold_scheme"], meta["excluded_folds"], meta["head_file"]) == (
        "cv5_v1", "3", "h0_cv5_v1_x3.safetensors")
    assert meta["encoder_sha256"] == data.sha256(v3l / "encoder.safetensors")
    model = side_v3l.load_baseline(path, "cpu")
    assert isinstance(model, side_v3l._Adapter)
    with pytest.raises(ValueError, match="preprocess"):  # the DINOv2 loader refuses it: the tag is v3l's
        dinov2.load_baseline_file(path, "cpu")


def test_v3l_check_refuses_a_cv_baseline_written_by_the_dinov2_writer(v3l):
    """A baseline left by the old code (DINOv2 preprocess) must fail eval-baseline before any training,
    not at load time after 60 epochs."""
    path = v3l / "baseline_h0_cv5_v1_x1.safetensors"
    head = dinov2.H0Head(C)
    head.load_state_dict({n[5:]: v for n, v in load_file(str(side_v3l.h0_file("cv5_v1_x1"))).items()})
    dinov2.save_baseline(path, _vit("cpu"), head,
                         {"vit_name": side_v3l.VIT_NAME, "img_size": "1024", "fold_scheme": "cv5_v1",
                          "excluded_folds": "1", "encoder_sha256": data.sha256(side_v3l.ENCODER_FILE)})
    with pytest.raises(ValueError, match="preprocess"):
        screen.ensure_cv_baseline(1, load_encoder=lambda d: pytest.fail("rebuilt"))


def test_dinov2_cv_baseline_metadata_is_unchanged(v2):
    path = screen.ensure_cv_baseline(0, load_encoder=_vit)
    meta = _meta(path)
    assert set(meta) == {"vit_name", "img_size", "encoder_sha256", "fold_scheme", "excluded_folds",
                         "head_file", "head_sha256", "preprocess"}
    assert meta["preprocess"] == dinov2.PREPROCESS and meta["vit_name"] == active_encoder.VIT_NAME
    assert isinstance(active_encoder.load_baseline(path, "cpu"), dinov2.DinoAdapter)
    with pytest.raises(ValueError, match="preprocess"):
        side_v3l.load_baseline(path, "cpu")


def test_side_v3l_save_baseline_file_writes_save_baselines_metadata_plus_extra(v3l, monkeypatch):
    monkeypatch.setattr(side_v3l, "BASELINE_FILE", v3l / "default.safetensors")
    monkeypatch.setattr(side_v3l, "load_encoder", _vit)
    head = dinov2.H0Head(C)
    side_v3l.save_baseline(head)
    side_v3l.save_baseline_file(v3l / "extra.safetensors", head, {"fold_scheme": "cv5_v1", "n": 3})
    assert _meta(v3l / "extra.safetensors") == {**_meta(v3l / "default.safetensors"),
                                                 "fold_scheme": "cv5_v1", "n": "3"}
    with pytest.raises(ValueError, match="preprocess"):
        side_v3l.save_baseline_file(v3l / "x.safetensors", head, {"preprocess": dinov2.PREPROCESS})


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module
            yield from (f"{node.module}.{a.name}" for a in node.names)


def test_screen_never_imports_active_encoder_directly():
    """D050/D056: a direct import bypasses ROADSEG_ENCODER_MODULE and builds DINOv2 files in a v3l run."""
    tree = ast.parse((data.REPO / "scripts" / "screen.py").read_text())
    names = set(_imports(tree))
    assert "roadseg.encoder_select.active_encoder" in names  # positive control: the parser sees imports
    assert "roadseg.active_encoder" not in names


def test_screen_encoder_module_follows_the_env_redirect():
    env = {**os.environ, "ROADSEG_ENCODER_MODULE": "roadseg.encoders.side_v3l"}
    code = "from scripts import screen; print(screen.ae.__name__)"
    unset = {k: v for k, v in env.items() if k != "ROADSEG_ENCODER_MODULE"}
    for e, want in ((env, "roadseg.encoders.side_v3l"), (unset, "roadseg.active_encoder")):
        out = subprocess.run([sys.executable, "-c", code], cwd=data.REPO, env=e, capture_output=True,
                             text=True, check=True).stdout.split()
        assert out[-1] == want
