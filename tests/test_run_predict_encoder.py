"""scripts/run_predict.py loads the E+H0 file through roadseg.encoder_select (KL-140), not a hard-wired
roadseg.active_encoder import."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from roadseg import active_encoder, encoder_select
from scripts import run_predict

REPO = Path(__file__).resolve().parents[1]


def test_unset_env_var_uses_the_active_encoder_loader(monkeypatch):
    """encoder_select.active_encoder is roadseg.active_encoder itself when the variable is unset (identity),
    and run_predict.load_baseline reaches that module's load_baseline."""
    assert "ROADSEG_ENCODER_MODULE" not in os.environ
    assert encoder_select.active_encoder is active_encoder
    calls = []
    monkeypatch.setattr(active_encoder, "load_baseline",
                        lambda path, device: calls.append((path, device)) or "dinov2")
    assert run_predict.load_baseline("f.safetensors", "cpu") == "dinov2"
    assert calls == [("f.safetensors", "cpu")]


def test_selected_module_load_baseline_is_called(monkeypatch):
    calls = []
    fake = SimpleNamespace(load_baseline=lambda path, device: calls.append((path, device)) or "fake_e_h0")
    monkeypatch.setattr(encoder_select, "active_encoder", fake)
    monkeypatch.setattr(run_predict, "rgb_baseline", lambda base: ("rgb", base))  # the real one needs an E+H0
    out = run_predict.handin_loader("x.safetensors", "cpu")
    assert calls == [("x.safetensors", "cpu")], "the selected module's load_baseline was not called"
    assert out == ("rgb", "fake_e_h0")


def test_env_var_selects_the_module_in_a_fresh_interpreter(tmp_path):
    """End to end through the real env var: a module on PYTHONPATH named by ROADSEG_ENCODER_MODULE is the one
    run_predict.load_baseline calls."""
    (tmp_path / "fake_encoder_mod.py").write_text(
        "def load_baseline(path, device):\n    return ('fake_module', path, device)\n")
    code = ("from scripts import run_predict; print(run_predict.load_baseline('p', 'cpu'))")
    env = {**os.environ, "ROADSEG_ENCODER_MODULE": "fake_encoder_mod",
           "PYTHONPATH": os.pathsep.join([str(REPO), str(REPO / "cli"), str(tmp_path)])}
    r = subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip().endswith("('fake_module', 'p', 'cpu')"), r.stdout
