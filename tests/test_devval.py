"""T9 dev validation: roadseg/devval.py, fit's val_every, scripts/plot_curve.py."""
import json

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from submission.model import build_refiner

from roadseg import data, devval, train
from roadseg.encoders.dinov2 import H0Head
from scripts import plot_curve, screen
from tests.test_train import _Toy

CFG = {"seed": 1, "ema_decay": 0.9, "lr": 1e-3, "weight_decay": 0.0, "batch_size": 2, "epochs": 4,
       "warmup_steps": 2, "grad_clip": 1.0, "cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5],
       "step_weights": [0.5, 0.5], "step_weights_k6": [0.5, 0.5], "p_k6": 0.0}  # 2 steps per epoch


class FakeVal:
    """Returns the scripted A values in order and keeps a copy of every EMA state it was handed."""

    def __init__(self, a_values):
        self.a_values, self.states = list(a_values), []

    def __call__(self, sd):
        self.states.append({k: v.clone() for k, v in sd.items()})
        return {"val_loss": 1.0 / len(self.states), "a_k4": self.a_values[len(self.states) - 1]}


def _fit(run_dir, cfg, val=None, **kw):
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    train.fit(cfg, _Toy(), heads, "cpu", run_dir, lambda: build_refiner(8), val=val, **kw)


def _epoch(run_dir, name):
    with safe_open(str(run_dir / name), "pt") as fh:
        return int(fh.metadata()["epoch"])


def test_val_every_logs_epochs_and_keeps_the_best_ema(tmp_path):
    val = FakeVal([0.9, 0.5])  # best at the first validation (epoch 2), worse at epoch 4
    _fit(tmp_path, {**CFG, "val_every": 2}, val)
    log = json.loads((tmp_path / "epoch_log.json").read_text())
    assert [e["epoch"] for e in log] == [2, 4] and [e["step"] for e in log] == [4, 8]
    assert all(np.isfinite(e["train_loss"]) and e["train_loss"] > 0 and e["val_sec"] >= 0 for e in log)
    best = load_file(tmp_path / "refiner_ema_best.safetensors")
    assert _epoch(tmp_path, "refiner_ema_best.safetensors") == 2
    assert all(torch.equal(best[k], val.states[0][k]) for k in best)  # the EMA validated at epoch 2
    final = load_file(tmp_path / "refiner_ema.safetensors")
    assert any(not torch.equal(best[k], final[k]) for k in best)  # and not the final one
    assert torch.load(tmp_path / "resume.pt", weights_only=False)["epoch_log"] == log


def test_the_last_epoch_is_validated_even_off_the_val_every_grid(tmp_path):
    _fit(tmp_path, {**CFG, "val_every": 3}, FakeVal([0.1, 0.2]))
    assert [e["epoch"] for e in json.loads((tmp_path / "epoch_log.json").read_text())] == [3, 4]
    assert _epoch(tmp_path, "refiner_ema_best.safetensors") == 4


def test_a_tie_keeps_the_earlier_best(tmp_path):
    _fit(tmp_path, {**CFG, "val_every": 2}, FakeVal([0.7, 0.7]))
    assert _epoch(tmp_path, "refiner_ema_best.safetensors") == 2


def test_without_val_every_nothing_is_written(tmp_path):
    _fit(tmp_path, CFG)
    assert not (tmp_path / "epoch_log.json").exists()
    assert not (tmp_path / "refiner_ema_best.safetensors").exists()
    assert "epoch_log" not in torch.load(tmp_path / "resume.pt", weights_only=False)


@pytest.mark.parametrize("cfg_extra,val,match", [({"val_every": 2}, None, "needs both"),
                                                 ({}, FakeVal([0.1]), "needs both"),
                                                 ({"val_every": 0}, FakeVal([0.1]), "positive integer"),
                                                 ({"val_every": 1.5}, FakeVal([0.1]), "positive integer")])
def test_val_every_and_validator_must_come_together(tmp_path, cfg_extra, val, match):
    with pytest.raises(ValueError, match=match):
        _fit(tmp_path, {**CFG, **cfg_extra}, val, max_steps=1)


def test_resume_keeps_the_best_checkpoint_and_the_epoch_log(tmp_path):
    cfg = {**CFG, "val_every": 2}
    _fit(tmp_path, cfg, FakeVal([0.9]), max_steps=4)
    first = (tmp_path / "refiner_ema_best.safetensors").read_bytes()
    _fit(tmp_path, cfg, FakeVal([0.5]), max_steps=8, resume=True)  # epoch 4 is worse
    log = json.loads((tmp_path / "epoch_log.json").read_text())
    assert [e["epoch"] for e in log] == [2, 4] and log[0]["a_k4"] == 0.9
    assert (tmp_path / "refiner_ema_best.safetensors").read_bytes() == first
    # ... and a resumed run that does beat it replaces it
    (tmp_path / "b").mkdir()
    _fit(tmp_path / "b", cfg, FakeVal([0.5]), max_steps=4)
    _fit(tmp_path / "b", cfg, FakeVal([0.8]), max_steps=8, resume=True)
    assert _epoch(tmp_path / "b", "refiner_ema_best.safetensors") == 4


def test_best_file_that_disagrees_with_the_log_is_an_error(tmp_path):
    cfg = {**CFG, "val_every": 2}
    _fit(tmp_path, cfg, FakeVal([0.9]), max_steps=4)
    train._save_weights(tmp_path / "refiner_ema_best.safetensors",
                        load_file(tmp_path / "refiner_ema.safetensors"), {"epoch": "1"})
    with pytest.raises(RuntimeError, match="holds epoch 1 but epoch_log.json says the best epoch is 2"):
        _fit(tmp_path, cfg, FakeVal([]), max_steps=4, resume=True)


def test_dev_validator_scores_a_model_without_touching_the_rng(monkeypatch):
    labels = np.ones((64, 64), dtype=np.uint8)
    labels[16:48, :] = 3
    f = torch.zeros(8, 4, 4).half()
    f[0, 1:3, :] = 1
    monkeypatch.setattr(devval.cache, "read", lambda *a: f)
    monkeypatch.setattr(devval.cache, "path_for", lambda *a, **k: None)
    monkeypatch.setattr(devval.data, "load_tile", lambda t: (np.zeros((3, 64, 64), np.float32), labels))
    tiles = [data.Tile("dev", d, f"t{i}", "i.png", "m.png", "x", "y")
             for i, d in enumerate(("urban", "rural", "urban"))]
    v = devval.DevValidator({**CFG}, lambda: build_refiner(8), tiles, None, None,
                            H0Head(8).eval().requires_grad_(False), "cpu", batch_size=2)
    sd = build_refiner(8).state_dict()
    state = torch.get_rng_state()
    out = v(sd)
    assert torch.equal(torch.get_rng_state(), state)
    assert set(out) == {"val_loss", "a_k4", "a_k4_urban", "a_k4_rural"}
    assert np.isfinite(out["val_loss"]) and all(0.0 <= out[k] <= 1.0 for k in out if k != "val_loss")
    with pytest.raises(ValueError, match="non-empty list of tiles from splits"):
        devval.DevValidator({**CFG}, lambda: build_refiner(8), [], None, None, None, "cpu")
    held = [*tiles, data.Tile("holdout", "urban", "h", "i.png", "m.png", "x", "y")]
    with pytest.raises(ValueError, match=r"splits \['dev'\], got splits \['dev', 'holdout'\]"):
        devval.DevValidator({**CFG}, lambda: build_refiner(8), held, None, None, None, "cpu")
    devval.DevValidator({**CFG}, lambda: build_refiner(8), held, None, None, None, "cpu",
                        splits={"dev", "holdout"})
    assert v(sd) == out  # eval mode, no draws: the same weights give the same numbers


def test_plot_curve_reads_epoch_log_and_old_loss_logs(tmp_path, monkeypatch):
    new = tmp_path / "new"
    new.mkdir()
    (new / "epoch_log.json").write_text(json.dumps([
        {"epoch": 1, "step": 2, "train_loss": 2.0, "val_loss": 1.5, "a_k4": 0.4},
        {"epoch": 2, "step": 4, "train_loss": 1.0, "val_loss": 1.2, "a_k4": 0.6},
        {"epoch": 3, "step": 6, "train_loss": 0.9, "val_loss": 1.3, "a_k4": 0.5}]))
    rows, best = plot_curve.curve(new)
    assert [r["epoch"] for r in rows] == [1, 2, 3] and best == 2
    old = tmp_path / "old"
    old.mkdir()
    (old / "loss_log.json").write_text(json.dumps([{"step": s, "loss": float(s)} for s in (0, 50, 100, 150)]))
    rows, best = plot_curve.curve(old, spe=100)  # steps 0, 50 -> epoch 1; 100, 150 -> epoch 2
    assert rows == [{"epoch": 1, "train_loss": 25.0}, {"epoch": 2, "train_loss": 125.0}] and best is None
    out = tmp_path / "c.png"
    monkeypatch.setattr("sys.argv", ["plot_curve", "--run", str(new), "--out", str(out)])
    plot_curve.main()
    assert out.stat().st_size > 1000


@pytest.mark.parametrize("arm,base", [("w4_rgb_e60", "w4_rgb"),
                                      ("w4_rgb_enrich_color_e60", "w4_rgb_enrich_color")])
def test_t9_long_arms_are_the_base_arm_with_60_epochs_and_validation(arm, base):
    cfg, ref = screen.make_config(arm), screen.make_config(base)
    diff = {k for k in {*cfg, *ref} if cfg.get(k) != ref.get(k)}
    assert diff == {"name", "epochs", "val_every"}, f"{arm} vs {base}: differs in {sorted(diff)}"
    assert (cfg["epochs"], cfg["val_every"], ref["epochs"]) == (60, 1, 30)
    assert "val_every" not in ref
    assert screen.ALL_KINDS[arm] == "diagnostic" and screen.ALL_KINDS[arm] not in screen.RULE_KINDS


def test_screen_run_qsub_scores_the_best_checkpoint_with_the_same_eval_call():
    text = (screen.REPO / "scripts" / "qsub" / "screen_run.qsub").read_text()
    assert text.count("scripts/run_eval.py") == 1  # one call, a function, so best and final cannot differ
    assert 'eval_ckpt "$RUN_DIR/refiner_ema.safetensors" "$EVAL_NAME"' in text
    assert 'eval_ckpt "$RUN_DIR/refiner_ema_best.safetensors" eval_dev_best' in text
    assert "BEST_DONE" in text and '--keep-probs ""' in text


# --- config stop_epoch: the schedule spans `epochs`, training ends after stop_epoch ------------------------
def _fit_same_heads(run_dir, cfg, val=None, **kw):
    """_fit with the same fold heads every call (_fit draws their init from the global RNG)."""
    torch.manual_seed(0)
    _fit(run_dir, cfg, val, **kw)


def _lr_per_epoch(monkeypatch):
    """Records (step, lr) at every epoch checkpoint fit writes."""
    seen, real = [], train._checkpoint

    def spy(run_dir, model, ema, opt, sched, gen, log, step, *a, **kw):
        seen.append((step, opt.param_groups[0]["lr"]))
        return real(run_dir, model, ema, opt, sched, gen, log, step, *a, **kw)

    monkeypatch.setattr(train, "_checkpoint", spy)
    return seen


def test_stop_epoch_stops_on_the_schedule_of_all_epochs(tmp_path, monkeypatch):
    seen = _lr_per_epoch(monkeypatch)
    for d in ("full", "stop", "short"):
        (tmp_path / d).mkdir()
    full = FakeVal([0.1, 0.2, 0.3, 0.4])
    _fit_same_heads(tmp_path / "full", {**CFG, "val_every": 1}, full)  # 4 epochs x 2 steps
    full_lr = list(seen)
    seen.clear()
    _fit_same_heads(tmp_path / "stop", {**CFG, "stop_epoch": 2})
    assert [s for s, _ in full_lr] == [2, 4, 6, 8] and seen == full_lr[:2]  # same steps, same LR
    assert torch.load(tmp_path / "stop" / "resume.pt", weights_only=False)["step"] == 4
    stop = load_file(tmp_path / "stop" / "refiner_ema.safetensors")
    assert all(torch.equal(stop[k], full.states[1][k]) for k in stop)  # the epoch-2 EMA of the full run
    seen.clear()
    _fit_same_heads(tmp_path / "short", {**CFG, "epochs": 2})  # a 2-epoch schedule decays further by step 4
    assert seen[-1][0] == 4 and seen[-1][1] < full_lr[1][1]


def test_stop_epoch_validates_and_resumes_up_to_the_stop(tmp_path, monkeypatch):
    cfg = {**CFG, "stop_epoch": 3, "val_every": 2}
    for d in ("a", "b"):
        (tmp_path / d).mkdir()
    _fit_same_heads(tmp_path / "a", cfg, FakeVal([0.1, 0.2]))
    log = json.loads((tmp_path / "a" / "epoch_log.json").read_text())
    assert [(e["epoch"], e["step"]) for e in log] == [(2, 4), (3, 6)]  # the stop epoch is validated
    real, calls = train._checkpoint, []

    def killed_after_epoch_1(*a, **kw):
        real(*a, **kw)
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(train, "_checkpoint", killed_after_epoch_1)
    with pytest.raises(KeyboardInterrupt):
        _fit_same_heads(tmp_path / "b", cfg, FakeVal([0.1, 0.2]))
    monkeypatch.setattr(train, "_checkpoint", real)
    _fit_same_heads(tmp_path / "b", cfg, FakeVal([0.1, 0.2]), resume=True)
    assert torch.load(tmp_path / "b" / "resume.pt", weights_only=False)["step"] == 6
    a, b = (load_file(tmp_path / d / "refiner_ema.safetensors") for d in ("a", "b"))
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("bad", [0, 5, 2.0, True, "2", -1])
def test_invalid_stop_epoch_refused(bad):
    with pytest.raises(ValueError, match=r"stop_epoch must be an int with 1 <= stop_epoch <= epochs \(4\)"):
        train.check_signals({**CFG, "stop_epoch": bad})


def test_stop_epoch_arm_is_the_e60_arm_stopped_at_45():
    cfg, ref = screen.make_config("w4_rgb_enrich_color_e60s45"), screen.make_config("w4_rgb_enrich_color_e60")
    diff = {k for k in {*cfg, *ref} if cfg.get(k) != ref.get(k)}
    assert diff == {"name", "stop_epoch"} and cfg["stop_epoch"] == 45 and cfg["epochs"] == 60
    assert screen.ALL_KINDS["w4_rgb_enrich_color_e60s45"] == "diagnostic"


def test_final_arm_is_the_s45_arm_stopped_at_33_without_validation():
    cfg = screen.make_config("w4_rgb_enrich_color_e60s33")
    ref = screen.make_config("w4_rgb_enrich_color_e60s45")
    diff = {k for k in {*cfg, *ref} if cfg.get(k) != ref.get(k)}
    assert diff == {"name", "stop_epoch", "val_every"}
    assert (cfg["stop_epoch"], cfg["epochs"], "val_every" in cfg) == (33, 60, False)
    assert screen.ALL_KINDS["w4_rgb_enrich_color_e60s33"] == "diagnostic"


def test_final_arm_config_for_round_final_passes_the_train_checks(tmp_path, capsys, monkeypatch):
    arm = "w4_rgb_enrich_color_e60s33"
    assert screen.main(["cv-make-configs", "--out", str(tmp_path), "--arms", arm, "--rounds", "final"]) == 0
    assert capsys.readouterr().out.split() == [str(tmp_path / f"cv5_{arm}_final.json")]
    cfg = json.loads((tmp_path / f"cv5_{arm}_final.json").read_text())
    assert (cfg["cv_round"], cfg["fold_scheme"], cfg["stop_epoch"]) == ("final", "cv5_v1", 33)
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    import train_refiner
    train.check_signals(cfg)  # raises ValueError on a config the trainer would refuse
    assert train_refiner.dev_validator(cfg, None, [], None) is None  # no val_every: no held-out tile needed
