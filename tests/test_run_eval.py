import json
from pathlib import Path

import torch
from baseline import DemoBaseline  # staff
from make_demo import generate  # staff
from safetensors.torch import save_file
from submission.refiner import LoopRefiner

from scripts import run_eval  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def demo_loader(checkpoint, device):
    return DemoBaseline()


def _demo(root):
    """The staff demo set plus v1.safetensors, an untrained refiner v1 for the default variant "looped" (the
    staff demo model.safetensors is the cli/submission model, i.e. variant "submission")."""
    demo = generate(root)
    torch.manual_seed(523)
    save_file(LoopRefiner(5).state_dict(), str(demo / "v1.safetensors"))
    return demo


def test_evaluate_all_on_demo(tmp_path):
    demo = _demo(tmp_path / "demo")
    rep = run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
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
    demo = _demo(tmp_path / "demo")
    with pytest.raises(FileNotFoundError):
        run_eval.evaluate_all(tmp_path / "nope.safetensors", demo / "model.safetensors",
                              demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)
    assert not (tmp_path / "out").exists()


def test_empty_existing_out_dir_accepted_nonempty_refused(tmp_path):
    import pytest
    demo = _demo(tmp_path / "demo")
    (tmp_path / "out").mkdir()
    run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
                          demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                          device="cpu", ks=(0, 1, 2, 4), loader=demo_loader)
    with pytest.raises(ValueError, match="nonempty"):
        run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
                              demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)


def test_missing_label_creates_no_out_dir(tmp_path):
    import pytest
    demo = _demo(tmp_path / "demo")
    rows = json.loads((demo / "manifest.json").read_text())
    (demo / rows[0]["label"]).unlink()
    with pytest.raises(FileNotFoundError, match="label"):
        run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
                              demo / "manifest.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)
    assert not (tmp_path / "out").exists()


def test_empty_manifest_creates_no_out_dir(tmp_path):
    import pytest
    demo = _demo(tmp_path / "demo")
    (tmp_path / "empty.json").write_text("[]")
    with pytest.raises(ValueError, match="nonempty"):
        run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
                              tmp_path / "empty.json", tmp_path / "out", stress_seed=1002,
                              device="cpu", ks=(0,), loader=demo_loader)
    assert not (tmp_path / "out").exists()


def test_ablation_recorded_and_score_null(tmp_path):
    demo = _demo(tmp_path / "demo")
    rep = run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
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
    demo = _demo(tmp_path / "demo")
    rep = run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors",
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


def _demo_args(tmp_path):
    demo = _demo(tmp_path / "demo")
    return demo / "v1.safetensors", demo / "model.safetensors", demo / "manifest.json"


def test_stress_ks_writes_each_k(tmp_path):
    ck, bl, mf = _demo_args(tmp_path)
    rep = run_eval.evaluate_all(ck, bl, mf, tmp_path / "out", stress_seed=1002, device="cpu",
                                ks=(1, 2, 4), stress_ks=(0, 1, 4), loader=demo_loader)
    out = tmp_path / "out"
    for k in (0, 1, 4):
        assert any((out / f"pred_stress_k{k}" / "masks").glob("*.png")), k
        assert (out / f"eval_stress_k{k}.json").is_file()
        assert not (out / f"pred_stress_k{k}" / "probabilities").exists()
        assert set(rep["stress_by_k"][str(k)]) == {"overall", "by_domain", "by_corruption"}
        assert f"stress_k{k}" in rep["runs"]
    assert not (out / "pred_stress_k2").exists() and "2" not in rep["stress_by_k"]
    assert rep["stress"]["overall"] == rep["stress_by_k"]["4"]["overall"]
    assert 0 <= rep["score"] <= 100 and "score_note" not in rep


def test_stress_only_run(tmp_path):
    ck, bl, mf = _demo_args(tmp_path)
    rep = run_eval.evaluate_all(ck, bl, mf, tmp_path / "out", stress_seed=1002, device="cpu",
                                ks=(), stress_ks=(0, 2), loader=demo_loader)
    out = tmp_path / "out"
    assert not list(out.glob("pred_k*")) and rep["ordinary"] == {}
    assert rep["score"] is None and rep["score_note"]
    assert "stress" in rep and rep["stress"] is None and set(rep["stress_by_k"]) == {"0", "2"}
    assert json.loads((out / "report.json").read_text())["score"] is None


def test_default_unchanged(tmp_path):
    ck, bl, mf = _demo_args(tmp_path)
    run_eval.evaluate_all(ck, bl, mf, tmp_path / "out", stress_seed=1002, device="cpu", loader=demo_loader)
    out = tmp_path / "out"
    assert sorted(p.name for p in out.glob("pred_*")) == sorted(
        [f"pred_k{k}" for k in (0, 1, 2, 4, 6, 8)] + ["pred_stress_k4"])
    assert sorted(p.name for p in out.glob("eval_*.json")) == sorted(
        [f"eval_k{k}.json" for k in (0, 1, 2, 4, 6, 8)] + ["eval_stress_k4.json"])
    rep = json.loads((out / "report.json").read_text())
    assert set(rep["stress_by_k"]) == {"4"} and rep["score"] is not None


def test_k0_stress_inputs_identical_across_runs(tmp_path):
    import hashlib
    ck, bl, mf = _demo_args(tmp_path)
    for name in ("a", "b"):
        run_eval.evaluate_all(ck, bl, mf, tmp_path / name, stress_seed=1002, device="cpu",
                              ks=(), stress_ks=(0,), loader=demo_loader)

    def digest(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    a, b = tmp_path / "a" / "stress_data", tmp_path / "b" / "stress_data"
    assert digest(a / "manifest.json") == digest(b / "manifest.json")
    imgs = sorted((a / "images").rglob("*.png"))
    assert imgs
    for p in imgs:
        assert digest(p) == digest(b / "images" / p.relative_to(a / "images"))


def test_untied_stress_k_over_4_refused(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="K must be"):
        run_eval.evaluate_all(tmp_path, tmp_path, tmp_path, tmp_path / "o", stress_seed=1002, device="cpu",
                              ks=(1,), stress_ks=(6,), variant="untied")
    assert not (tmp_path / "o").exists()


def test_parse_ks_empty():
    assert run_eval.parse_ks("") == () and run_eval.parse_ks("0,1") == (0, 1)


def _v2_run_json(tmp_path, v2=None):
    cfg = {"variant": "v2", "model": {"d": 48, "depth": 1, "heads": 6, "window": 8, "n_global": 4},
           "v2": v2 or {"gate": True}}
    path = tmp_path / "train" / "run.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"config": cfg}))
    return path, cfg


def test_eval_v2_requires_train_run(tmp_path):
    import pytest
    demo = _demo(tmp_path / "demo")
    with pytest.raises(ValueError, match="train_run"):
        run_eval.evaluate_all(demo / "v1.safetensors", demo / "model.safetensors", demo / "manifest.json",
                              tmp_path / "out", stress_seed=1002, device="cpu", loader=demo_loader,
                              variant="v2", train_run=None)
    assert not (tmp_path / "out").exists()


def test_eval_v2_builds_from_train_run(tmp_path):
    import torch
    from safetensors.torch import save_file

    from roadseg.v2 import build_v2
    demo = _demo(tmp_path / "demo")
    run_json, cfg = _v2_run_json(tmp_path)
    torch.manual_seed(0)
    save_file(build_v2(5, cfg["model"], cfg["v2"]).state_dict(), str(tmp_path / "m.safetensors"))
    rep = run_eval.evaluate_all(tmp_path / "m.safetensors", demo / "model.safetensors",
                                demo / "manifest.json", tmp_path / "out", stress_seed=1002, device="cpu",
                                ks=(1, 2, 4), loader=demo_loader, variant="v2", train_run=str(run_json))
    assert rep["variant"] == "v2" and rep["v2_options"] == {"gate": True}
    assert rep["variant_code_sha256"] == run_eval.sha256(run_eval._bootstrap.REPO / "roadseg" / "v2.py")
    assert set(rep["ordinary"]) == {"1", "2", "4"} and 0 <= rep["score"] <= 100
    assert run_eval.DEFAULT_KS["v2"] == run_eval.DEFAULT_KS["looped"]


def _manifest_bytes_and_images(stress_dir):
    d = Path(stress_dir)
    return (d / "manifest.json").read_bytes(), {p.relative_to(d / "images").as_posix(): p.read_bytes()
                                                for p in sorted((d / "images").rglob("*.png"))}


def test_shared_stress_equals_per_run_stress_and_is_reused(tmp_path):
    """Same seed: the shared set and the legacy per-run set have the same manifest bytes and image bytes."""
    ck, bl, mf = _demo_args(tmp_path)
    shared = tmp_path / "stress_root"
    for name, root in (("old", None), ("new1", shared), ("new2", shared)):
        run_eval.evaluate_all(ck, bl, mf, tmp_path / name, stress_seed=1002, device="cpu", ks=(),
                              stress_ks=(0,), loader=demo_loader, stress_root=root)
    old = _manifest_bytes_and_images(tmp_path / "old" / "stress_data")
    assert old[1], "legacy stress set has no images: the comparison would be vacuous"
    assert _manifest_bytes_and_images(tmp_path / "new1" / "stress_data") == old
    assert _manifest_bytes_and_images(tmp_path / "new2" / "stress_data") == old
    sets = [p for p in shared.iterdir()]
    assert len(sets) == 1 and sets[0].name.endswith("_seed1002")  # second run reused, no temp dir left
    assert (tmp_path / "new1" / "stress_data" / "images").resolve() == (sets[0] / "images").resolve()
    for name in ("old", "new1"):
        assert (json.loads((tmp_path / name / "eval_stress_k0.json").read_text())
                == json.loads((tmp_path / "old" / "eval_stress_k0.json").read_text()))


def test_shared_stress_refuses_a_tampered_set_and_loses_a_race_cleanly(tmp_path, monkeypatch):
    import pytest
    _, _, mf = _demo_args(tmp_path)
    root = tmp_path / "root"
    final = run_eval.ensure_shared_stress(mf, 1002, root)
    assert (final / ".sha256").read_text().strip() == run_eval.sha256(final / "manifest.json")
    # race: another job renames its finished set into place while ours is being built
    other = tmp_path / "other"
    real_generate = run_eval.make_stress
    state = {"n": 0}

    def racing(manifest, out, seed):
        state["n"] += 1
        return real_generate(manifest, out, seed)
    monkeypatch.setattr(run_eval, "make_stress", racing)
    import shutil
    shutil.copytree(final, other)
    shutil.rmtree(final)
    orig_rename = run_eval.os.rename

    def rename_after_winner(src, dst):
        shutil.copytree(other, dst)  # the winner got there first
        return orig_rename(src, dst)
    monkeypatch.setattr(run_eval.os, "rename", rename_after_winner)
    assert run_eval.ensure_shared_stress(mf, 1002, root) == final
    assert [p.name for p in root.iterdir()] == [final.name]  # loser's temp dir discarded
    monkeypatch.undo()
    (final / "manifest.json").write_text("[]")
    with pytest.raises(ValueError, match="sha256 recorded at creation"):
        run_eval.ensure_shared_stress(mf, 1002, root)
