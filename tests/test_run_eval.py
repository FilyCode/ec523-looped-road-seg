import json

from baseline import DemoBaseline  # staff
from make_demo import generate  # staff

from scripts import run_eval  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def demo_loader(checkpoint, device):
    return DemoBaseline()


def test_evaluate_all_on_demo(tmp_path):
    demo = generate(tmp_path / "demo")
    rep = run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors",
                                demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                                device="cpu", ks=(0, 1, 2, 4), loader=demo_loader)
    assert set(rep["ordinary"]) == {"0", "1", "2", "4"}
    assert "stress" in rep and 0 <= rep["score"] <= 100
    assert rep["official"] is False and len(rep["git_head"]) == 40 and rep["checkpoint_sha256"]
    saved = json.loads((tmp_path / "out" / "report.json").read_text())
    assert saved["score"] == rep["score"]
    assert (tmp_path / "out" / "pred_k4" / "probabilities").is_dir()
    assert not (tmp_path / "out" / "pred_k1" / "probabilities").exists()


def test_holdout_needs_flag(tmp_path):
    import pytest
    (tmp_path / "holdout.json").write_text("[]")
    with pytest.raises(ValueError, match="allow-holdout"):
        run_eval.evaluate_all(tmp_path, tmp_path, tmp_path / "holdout.json", tmp_path / "o",
                              stress_seed=1002, device="cpu")


def test_staff_seed_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        run_eval.evaluate_all(tmp_path, tmp_path, tmp_path, tmp_path / "o", stress_seed=523, device="cpu")
