"""T10 CV aggregation (scripts/cv_table.py): fold scores, CV mean, paired differences on the same folds."""
import json
import math

import pytest

from scripts import cv_table, screen


def _report(runs, arm, k, score, urban=0.5, rural=0.4, stress=0.45, fold=None):
    d = runs / screen.cv_run_name(arm, k) / screen.CV_EVAL
    d.mkdir(parents=True)
    f = k if fold is None else fold
    (d / "report.json").write_text(json.dumps({
        "score": score, "manifest": f"splits/manifests/cv5_v1_fold{f}.json",
        "baseline": f"/w/baseline_h0_cv5_v1_x{f}.safetensors",
        "ordinary": {"4": {"by_domain": {"urban": {"quality": urban}, "rural": {"quality": rural}}}},
        "stress": {"overall": {"quality": stress}}}))


A, B = "w4_rgb", "w4_rgb_enrich_color"


def test_missing_round_stays_missing_and_blocks_the_cv_mean(tmp_path):
    for k in (0, 1, 2, 4):
        _report(tmp_path, A, k, 50.0 + k)
    res = cv_table.aggregate(tmp_path, [A])
    c = res["candidates"][A]
    assert c["score"][3] is cv_table.MISSING and c["state"][3] == "missing"
    assert c["score"][4] == 54.0 and c["n_folds"] == 4
    assert c["cv_score"] is cv_table.MISSING and c["stress_k4_mean"] is cv_table.MISSING
    js = cv_table.to_json(res)
    assert js["candidates"][A]["score"]["3"] is None and js["candidates"][A]["cv_score"] is None
    assert json.loads(json.dumps(js))["candidates"][A]["state"]["3"] == "missing"


def test_cv_score_and_domain_means_when_all_folds_present(tmp_path):
    for k in range(5):
        _report(tmp_path, A, k, 50.0 + k, urban=0.5 + k / 100, stress=0.4)
    c = cv_table.aggregate(tmp_path, [A])["candidates"][A]
    assert c["cv_score"] == pytest.approx(52.0) and c["n_folds"] == 5
    assert c["k4_quality_mean"]["urban"] == pytest.approx(0.52)
    assert c["k4_quality_mean"]["rural"] == pytest.approx(0.4) and c["stress_k4_mean"] == pytest.approx(0.4)


def test_paired_difference_uses_only_folds_both_candidates_have(tmp_path):
    a = {0: 51.0, 1: 52.0, 2: 50.0, 4: 53.0}         # A lacks fold 3
    b = {0: 50.0, 2: 50.5, 3: 49.0, 4: 52.0}         # B lacks fold 1
    for k, s in a.items():
        _report(tmp_path, A, k, s)
    for k, s in b.items():
        _report(tmp_path, B, k, s)
    p = cv_table.aggregate(tmp_path, [A, B])["pairs"][f"{A} - {B}"]
    assert p["d"] == {0: 1.0, 1: cv_table.MISSING, 2: -0.5, 3: cv_table.MISSING, 4: 1.0}
    assert p["folds"] == [0, 2, 4] and p["n"] == 3 and p["complete"] is False
    assert p["mean"] == pytest.approx(0.5)
    assert p["se"] == pytest.approx(math.sqrt(0.75) / math.sqrt(3))  # sd of (1, -0.5, 1) is sqrt(0.75)


def test_paired_difference_with_one_shared_fold_has_no_se(tmp_path):
    _report(tmp_path, A, 0, 51.0)
    _report(tmp_path, B, 0, 50.0)
    p = cv_table.aggregate(tmp_path, [A, B])["pairs"][f"{A} - {B}"]
    assert p["mean"] == pytest.approx(1.0) and p["se"] is cv_table.MISSING and p["n"] == 1


def test_a_report_of_another_fold_is_not_counted(tmp_path):
    _report(tmp_path, A, 3, 60.0, fold=2)   # round 3's directory holds an eval of fold 2
    c = cv_table.aggregate(tmp_path, [A])["candidates"][A]
    assert c["score"][3] is cv_table.MISSING and c["state"][3] == "wrong_fold"


def test_a_null_score_is_missing_not_zero(tmp_path):
    _report(tmp_path, A, 0, None)
    c = cv_table.aggregate(tmp_path, [A])["candidates"][A]
    assert c["score"][0] is cv_table.MISSING and c["state"][0] == "no_score"


def test_cli_prints_table_and_writes_json(tmp_path, capsys):
    for k in range(5):
        _report(tmp_path, A, k, 50.0)
        if k != 2:
            _report(tmp_path, B, k, 49.0)
    out = tmp_path / "cv.json"
    assert cv_table.main(["--runs", str(tmp_path), "--arms", f"{A},{B}", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "missing" in text and f"{A} - {B}" in text
    js = json.loads(out.read_text())
    assert js["pairs"][f"{A} - {B}"]["n"] == 4 and js["pairs"][f"{A} - {B}"]["d"]["2"] is None
