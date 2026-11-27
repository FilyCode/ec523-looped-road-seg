"""Stopping epoch from the 5 CV rounds of an arm (scripts/cv_epoch.py)."""
import json

import pytest

from scripts import cv_epoch, screen

ARM = "w4_x"


def _write(runs, k, a_values, domain_offset=0.05, encoder="dinov2_b14_896"):
    d = runs / screen.cv_run_name(ARM, k)
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({"config": {"encoder": encoder}}))
    rows = [{"epoch": e, "step": 10 * e, "train_loss": 1.0, "val_loss": 0.5, "a_k4": a,
             "a_k4_urban": a + domain_offset, "a_k4_rural": a - domain_offset, "val_sec": 1.0}
            for e, a in enumerate(a_values, start=1)]
    (d / "epoch_log.json").write_text(json.dumps(rows))


def _folds(runs, curves):
    for k, c in enumerate(curves):
        _write(runs, k, c)


NOISY = [[0.50 + f, 0.60 + f, 0.61 + f, 0.60 + f] for f in (0.00, 0.10, 0.20, 0.30, 0.40)]


def test_argmax_and_per_epoch_mean_se(tmp_path):
    _folds(tmp_path, [[0.1, 0.3, 0.2], [0.1, 0.5, 0.2], [0.1, 0.4, 0.2], [0.1, 0.4, 0.2], [0.1, 0.4, 0.2]])
    r = cv_epoch.choose(tmp_path, ARM)
    assert r["argmax_epoch"] == 2
    assert r["n_folds"] == 5
    e2 = r["epochs"][1]
    assert e2["epoch"] == 2 and e2["mean"] == pytest.approx(0.4)
    assert e2["se"] == pytest.approx(0.0316227766, rel=1e-4)  # sd 0.0707107 / sqrt 5
    assert e2["urban"]["mean"] == pytest.approx(0.45)
    assert "1-based" in r["epoch_convention"]


def test_one_se_rule_picks_earliest_plateau_epoch(tmp_path):
    # epoch 3 is the argmax. Epoch 2 trails it by 0.01 on average with a gap that swings by fold (paired
    # SE 0.017 >= 0.01: in the plateau); epoch 4 trails it by exactly 0.01 on every fold (paired SE 0: out)
    c = [[0.5, 0.60, 0.62, 0.61], [0.5, 0.64, 0.62, 0.61], [0.5, 0.58, 0.62, 0.61],
         [0.5, 0.66, 0.62, 0.61], [0.5, 0.57, 0.62, 0.61]]
    _folds(tmp_path, c)
    r = cv_epoch.choose(tmp_path, ARM)
    means = {e["epoch"]: e["mean"] for e in r["epochs"]}
    assert max(means, key=means.get) == r["argmax_epoch"] == 3
    assert r["plateau_epochs"] == [2, 3]
    assert r["recommended_epoch"] == 2


def test_one_se_rule_keeps_argmax_when_gap_is_consistent(tmp_path):
    _folds(tmp_path, [[0.5 + f, 0.6 + f, 0.7 + f] for f in (0.0, 0.1, 0.2, 0.3, 0.4)])
    r = cv_epoch.choose(tmp_path, ARM)
    assert r["argmax_epoch"] == 3 and r["plateau_epochs"] == [3] and r["recommended_epoch"] == 3


def test_missing_round_refused_naming_it(tmp_path):
    for k in (0, 1, 3):
        _write(tmp_path, k, [0.1, 0.2])
    with pytest.raises(ValueError, match=r"missing rounds \[2, 4\]"):
        cv_epoch.choose(tmp_path, ARM)


def test_mismatched_lengths_refused(tmp_path):
    _folds(tmp_path, [[0.1, 0.2, 0.3]] * 4 + [[0.1, 0.2]])
    with pytest.raises(ValueError, match="different numbers of epoch rows"):
        cv_epoch.choose(tmp_path, ARM)


def test_epochs_not_lining_up_refused(tmp_path):
    _folds(tmp_path, [[0.1, 0.2, 0.3]] * 5)
    p = tmp_path / screen.cv_run_name(ARM, 2) / "epoch_log.json"
    rows = json.loads(p.read_text())
    rows[2]["epoch"] = 7
    p.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="epoch numbers differ"):
        cv_epoch.choose(tmp_path, ARM)


def test_cli_writes_json_and_png(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    _folds(runs, NOISY)
    out = tmp_path / "o" / "epoch.json"
    cv_epoch.main(["--arm", ARM, "--runs", str(runs), "--out", str(out)])
    assert json.loads(out.read_text())["arm"] == ARM
    assert (tmp_path / "o" / "epoch.png").stat().st_size > 0


def test_mixed_encoders_refused(tmp_path):
    for k in range(5):
        _write(tmp_path, k, [0.1, 0.2], encoder="dinov3_l16_1024" if k == 3 else "dinov2_b14_896")
    with pytest.raises(ValueError, match="not all trained on one recorded encoder"):
        cv_epoch.choose(tmp_path, ARM)


def test_round_without_recorded_encoder_refused(tmp_path):
    _folds(tmp_path, [[0.1, 0.2]] * 5)
    (tmp_path / screen.cv_run_name(ARM, 1) / "run.json").unlink()
    with pytest.raises(ValueError, match="not all trained on one recorded encoder"):
        cv_epoch.choose(tmp_path, ARM)


def test_encoder_is_reported(tmp_path):
    for k in range(5):
        _write(tmp_path, k, [0.1, 0.2], encoder="dinov3_l16_1024")
    assert cv_epoch.choose(tmp_path, ARM)["encoder"] == "dinov3_l16_1024"
