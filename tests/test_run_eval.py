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
    assert (tmp_path / "out" / "pred_k1" / "probabilities").is_dir()  # default keep (0, 1, 4)
    assert not (tmp_path / "out" / "pred_k2" / "probabilities").exists()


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


def test_missing_checkpoint_creates_no_out_dir(tmp_path):
    import pytest
    demo = generate(tmp_path / "demo")
    with pytest.raises(FileNotFoundError):
        run_eval.evaluate_all(tmp_path / "nope.safetensors", demo / "model.safetensors",
                              demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)
    assert not (tmp_path / "out").exists()


def test_empty_existing_out_dir_accepted_nonempty_refused(tmp_path):
    import pytest
    demo = generate(tmp_path / "demo")
    (tmp_path / "out").mkdir()
    run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors",
                          demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                          device="cpu", ks=(0, 1, 2, 4), loader=demo_loader)
    with pytest.raises(ValueError, match="nonempty"):
        run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors",
                              demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)


def test_missing_label_creates_no_out_dir(tmp_path):
    import pytest
    demo = generate(tmp_path / "demo")
    rows = json.loads((demo / "manifest.json").read_text())
    (demo / rows[0]["label"]).unlink()
    with pytest.raises(FileNotFoundError, match="label"):
        run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors",
                              demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)
    assert not (tmp_path / "out").exists()


def test_empty_manifest_creates_no_out_dir(tmp_path):
    import pytest
    demo = generate(tmp_path / "demo")
    (tmp_path / "empty.json").write_text("[]")
    with pytest.raises(ValueError, match="nonempty"):
        run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors",
                              tmp_path / "empty.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)
    assert not (tmp_path / "out").exists()


def test_ablation_recorded_and_score_null(tmp_path):
    demo = generate(tmp_path / "demo")
    rep = run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors",
                                demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                                device="cpu", ks=(0, 1, 2, 4), loader=demo_loader,
                                ablation="no-mask-feedback")
    assert rep["ablation"] == "no-mask-feedback" and rep["score"] is None and "ablation" in rep["score_note"]
    out = tmp_path / "out"
    for f in [f"pred_k{k}/run.json" for k in (1, 2, 4)] + [f"eval_k{k}.json" for k in (1, 2, 4)] + \
            ["pred_stress_k4/run.json", "eval_stress_k4.json"]:
        assert json.loads((out / f).read_text())["ablation"] == "no-mask-feedback", f
    assert set(rep["ordinary"]) == {"0", "1", "2", "4"} and "stress" in rep
    saved = json.loads((tmp_path / "out" / "report.json").read_text())
    assert saved["ablation"] == "no-mask-feedback" and saved["score"] is None


def test_default_ablation_none_recorded(tmp_path):
    demo = generate(tmp_path / "demo")
    rep = run_eval.evaluate_all(demo / "model.safetensors", demo / "model.safetensors",
                                demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                                device="cpu", ks=(1, 2, 4), loader=demo_loader)
    assert rep["ablation"] == "none" and 0 <= rep["score"] <= 100
    assert json.loads((tmp_path / "out" / "pred_k4" / "run.json").read_text())["ablation"] == "none"


def test_unknown_ablation_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="ablation"):
        run_eval.evaluate_all(tmp_path, tmp_path, tmp_path, tmp_path / "o", stress_seed=1002, device="cpu",
                              ablation="bogus")
    assert not (tmp_path / "o").exists()
