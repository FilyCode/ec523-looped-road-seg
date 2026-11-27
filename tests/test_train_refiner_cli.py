import json
import sys

import pytest
import torch

from roadseg import active_encoder as ae
from roadseg import data, paths, runlog, train
from roadseg.encoders import dinov2


@pytest.fixture
def tr(monkeypatch):
    # scripts/train_refiner.py does `import _bootstrap` (script style): put scripts/ on sys.path.
    monkeypatch.syspath_prepend(str(paths.Path(__file__).resolve().parents[1] / "scripts"))
    monkeypatch.delitem(sys.modules, "train_refiner", raising=False)
    import train_refiner
    return train_refiner


def _run(tr, monkeypatch, tmp_path, extra, prior_seed=None, cfg_extra=None, prior_extra=None):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"seed": 11, "stress_fraction": 0.5, **(cfg_extra or {})}))
    seen = {}
    if prior_seed is not None:
        (tmp_path / "runs" / "r").mkdir(parents=True)
        (tmp_path / "runs" / "r" / "run.json").write_text(
            json.dumps({"config": {"seed": prior_seed, **(prior_extra or {})}}))
        monkeypatch.setattr(runlog, "resume", lambda d: seen.setdefault("resume", {}))
    monkeypatch.setattr(tr, "load_file", lambda f: seen.setdefault("heads", []).append(f) or {})
    monkeypatch.setattr(tr, "head_scheme", lambda path: (cfg_extra or {}).get("fold_scheme", "id64"))
    # D058: _head_class reads file metadata the same way head_scheme does (safe_open, not the stubbed
    # load_file) -- stub it too, same reasoning, so these CLI-wiring tests don't need a real safetensors
    # file on disk. dinov2.H0Head is itself replaced below (FakeHead); read it lazily so patch order
    # doesn't matter.
    monkeypatch.setattr(tr, "_head_class", lambda path: dinov2.H0Head)
    monkeypatch.setattr(ae, "h0_file", lambda name: name)
    monkeypatch.setattr(ae, "cache_key", lambda: "k")
    monkeypatch.setattr(data, "read_split", lambda f: [])
    monkeypatch.setattr(data, "sha256", lambda f: "x")
    monkeypatch.setattr(tr.unrolled, "builder", lambda cfg, ch: None)

    class FakeHead(torch.nn.Module):
        def __init__(self, ch):
            super().__init__()

        def load_state_dict(self, sd, strict=True):
            pass

        def cuda(self):
            return self

    monkeypatch.setattr(dinov2, "H0Head", FakeHead)

    def fake_tileset(tiles, key, feats, stress, frac, seed, fold_scheme):
        seen["tileset"] = seed
        seen["fold_scheme"] = fold_scheme
        return "ts"

    def fake_start(run_dir, config):
        seen["start"] = config["seed"]
        return {}

    def fake_fit(cfg, ts, heads, device, run_dir, **kw):
        seen["fit"] = cfg["seed"]
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "loss_log.json").write_text(json.dumps([{"loss": 1.0}, {"loss": 0.5}]))

    monkeypatch.setattr(train, "TileSet", fake_tileset)
    monkeypatch.setattr(train, "fit", fake_fit)
    monkeypatch.setattr(runlog, "start", fake_start)
    monkeypatch.setattr(runlog, "finish", lambda *a, **k: None)
    monkeypatch.setattr(paths, "TEAM", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train_refiner.py", "--config", str(cfg), "--name", "r", *extra])
    tr.main()
    return seen


def test_seed_override_reaches_training(tr, monkeypatch, tmp_path):
    seen = _run(tr, monkeypatch, tmp_path, ["--seed", "12"])
    assert seen == {"tileset": 12, "start": 12, "fit": 12, "fold_scheme": "id64", "heads": ["fold0", "fold1"]}


def test_no_seed_flag_keeps_config_seed(tr, monkeypatch, tmp_path):
    seen = _run(tr, monkeypatch, tmp_path, [])
    assert seen == {"tileset": 11, "start": 11, "fit": 11, "fold_scheme": "id64", "heads": ["fold0", "fold1"]}


def test_staff_seed_override_refused(tr, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="523"):
        _run(tr, monkeypatch, tmp_path, ["--seed", "523"])


@pytest.mark.parametrize("extra", [["--seed", "13"], []])  # explicit override, and config seed 11
def test_resume_with_different_seed_refused(tr, monkeypatch, tmp_path, extra):
    with pytest.raises(ValueError, match="12.*(13|11)"):
        _run(tr, monkeypatch, tmp_path, ["--resume", *extra], prior_seed=12)


def test_resume_with_same_seed_passes(tr, monkeypatch, tmp_path):
    seen = _run(tr, monkeypatch, tmp_path, ["--resume", "--seed", "12"], prior_seed=12)
    assert seen["fit"] == seen["tileset"] == 12 and "resume" in seen


def test_region_fold_scheme_reaches_tileset_and_head_set(tr, monkeypatch, tmp_path):
    seen = _run(tr, monkeypatch, tmp_path, [], cfg_extra={"fold_scheme": "region_v1"})
    assert seen["fold_scheme"] == "region_v1" and seen["heads"] == ["region_v1_fold0", "region_v1_fold1"]


def test_resume_with_different_fold_scheme_refused(tr, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="fold_scheme 'id64'.*'region_v1'"):
        _run(tr, monkeypatch, tmp_path, ["--resume"], prior_seed=11, cfg_extra={"fold_scheme": "region_v1"})


# --- KL-003: seed override on the control-B trainer ------------------------------------------

def test_capb_trainer_takes_a_seed_override_like_the_main_trainer(tmp_path, monkeypatch):
    """E3's 2x2 needs controls B and cap16k4 at seeds 12/13; without --seed only the config seed (11)
    can be trained, and the interaction rests on one run per cell (KL-003)."""
    import argparse
    import inspect

    from scripts import train_refiner, train_refiner_capb
    for mod in (train_refiner, train_refiner_capb):
        src = inspect.getsource(mod.main)
        assert '"--seed"' in src, mod.__name__
        # the override must land before the staff-seed guard, or seed 523 could reach a run
        assert src.index('cfg = {**cfg, "seed"') < src.index("assert_not_staff_seed"), mod.__name__
    _ = argparse


def test_capb_seed_override_cannot_smuggle_in_the_staff_seed():
    """paths.assert_not_staff_seed must see the overridden value, not the config's."""
    import inspect

    from roadseg import paths
    from scripts import train_refiner_capb
    src = inspect.getsource(train_refiner_capb.main)
    assert "assert_not_staff_seed(cfg[\"seed\"])" in src
    with pytest.raises(ValueError):
        paths.assert_not_staff_seed(523)


@pytest.mark.parametrize("key,old,new",
                         [("stop_epoch", 45, 50), ("stop_epoch", None, 45), ("epochs", 60, 30)])
def test_resume_with_a_different_schedule_or_stop_refused(tr, monkeypatch, tmp_path, key, old, new):
    prior = {} if old is None else {key: old}
    with pytest.raises(ValueError, match=f"run.json records {key} {old!r}, the config has {new!r}"):
        _run(tr, monkeypatch, tmp_path, ["--resume"], prior_seed=11, cfg_extra={key: new}, prior_extra=prior)


def test_final_round_records_the_all_data_baseline(tr, monkeypatch, tmp_path):
    """cv_round "final" ships the all-data head (D045); other runs keep ae.BASELINE_FILE; a missing all-data
    file is refused rather than silently replaced by the Train-only one."""
    monkeypatch.setattr(ae, "WEIGHTS_DIR", tmp_path)
    monkeypatch.setattr(ae, "BASELINE_FILE", tmp_path / "baseline_h0_v1.safetensors")
    final = {"fold_scheme": "cv5_v1", "cv_round": "final"}
    with pytest.raises(FileNotFoundError, match="all-data baseline"):
        tr.run_baseline_file(final)
    (tmp_path / "baseline_h0_cv5_v1_all.safetensors").write_bytes(b"x")
    assert tr.run_baseline_file(final) == tmp_path / "baseline_h0_cv5_v1_all.safetensors"
    train_only = tmp_path / "baseline_h0_v1.safetensors"
    assert tr.run_baseline_file({"fold_scheme": "cv5_v1", "cv_round": 0}) == train_only
    assert tr.run_baseline_file({}) == train_only
