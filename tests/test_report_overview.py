"""scripts/report_overview.py on tiny synthetic run folders (tmp_path); no team data is read."""

import json

import pytest

from scripts import report_overview as ro

BASE = {"epochs": 30, "lr": 3e-4, "model": {"d": 192, "depth": 3}, "seed": 0, "name": "x"}


def make_run(runs, name, cfg, score=None, a1=0.50, a4=0.52, t=1000.0, eval_dir=None):
    d = runs / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(
        json.dumps({"config": cfg, "gpu_hours": 1.0, "peak_cuda_gib": 20.0, "segments": [{"t_start": t}]})
    )
    if score is not None:
        rep = {
            "score": score,
            "train_run": str(d / "run.json"),
            "ordinary": {"1": {"overall": {"quality": a1}}, "4": {"overall": {"quality": a4}}},
        }
        target = d / "eval_dev" if eval_dir is None else runs / eval_dir
        target.mkdir(parents=True)
        (target / "report.json").write_text(json.dumps(rep))
    return d


def cfg(**over):
    c = json.loads(json.dumps(BASE))
    for k, v in over.items():
        c[k] = v
    return c


@pytest.fixture(autouse=True)
def roles(monkeypatch):
    monkeypatch.setattr(ro, "MILESTONES", (("v2s_m0", "m0"),))
    monkeypatch.setattr(ro, "REF_ARMS", ("v2s_refA", "v2s_refB", "v2s_refC"))
    monkeypatch.setattr(ro, "EXTRA_CANDIDATES", ())


def rows_by_arm(runs, text=""):
    rows, _, skipped = ro.build_rows(runs, text)
    return {r["arm"]: r for r in rows}, skipped


def test_seeds_grouped_into_one_row(tmp_path):
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0)
    for s, v in ((11, 50.0), (12, 51.0), (13, 52.0)):
        make_run(tmp_path, f"v2s_arm_s{s}", cfg(lr=1e-4), v)
    rows, _ = rows_by_arm(tmp_path)
    r = rows["v2s_arm"]
    assert (r["n"], r["mean"], r["sd"]) == (3, 51.0, 1.0)
    assert r["per_seed"] == {11: 50.0, 12: 51.0, 13: 52.0}
    assert r["G"] == pytest.approx(2.0)  # (0.52 - 0.50) x 100


def test_control_is_fewest_keys_with_same_schedule(tmp_path):
    make_run(tmp_path, "v2s_m0_s11", cfg(lr=9e-4, model={"d": 96, "depth": 1}), 50.0)  # 3 keys away
    make_run(tmp_path, "v2s_refA_s11", cfg(), 50.0)  # 1 key away
    make_run(tmp_path, "v2s_refC_s11", cfg(epochs=10, lr=1e-4), 50.0)  # 0 keys but other schedule
    make_run(tmp_path, "v2s_arm_s11", cfg(lr=1e-4), 51.0)
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_arm"]["control"] == "v2s_refA"
    assert rows["v2s_arm"]["change"] == "lr: 0.0003→0.0001"


def test_control_started_after_arm_is_excluded(tmp_path):
    make_run(tmp_path, "v2s_m0_s11", cfg(lr=9e-4, model={"d": 96, "depth": 1}), 50.0, t=0.0)
    make_run(tmp_path, "v2s_refA_s11", cfg(), 50.0, t=1000.0 + 2 * ro.CHRONO_SLACK_S)
    make_run(tmp_path, "v2s_arm_s11", cfg(lr=1e-4), 51.0, t=1000.0)
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_arm"]["control"] == "v2s_m0"


def test_delta_mean_difference_and_paired_seeds(tmp_path):
    for s in (11, 12, 13):
        make_run(tmp_path, f"v2s_refA_s{s}", cfg(), 50.0 + (s == 13))
    make_run(tmp_path, "v2s_arm_s11", cfg(lr=1e-4), 51.0)
    make_run(tmp_path, "v2s_arm_s12", cfg(lr=1e-4), 52.0)
    rows, _ = rows_by_arm(tmp_path)
    r = rows["v2s_arm"]
    assert r["delta"] == pytest.approx(51.5 - 151.0 / 3)
    assert r["paired"] == {11: 1.0, 12: 2.0}


def test_pending_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "MILESTONES", (("v2s_m0", "m0"), ("v2s_m1", "m1")))
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0)
    make_run(tmp_path, "v2s_m1_s11", cfg(lr=1e-4))  # pending milestone: no report
    make_run(tmp_path, "v2s_arm_s11", cfg(lr=1e-4), 51.0)
    make_run(tmp_path, "v2s_wait_s11", cfg(lr=2e-4))
    rows, _ = rows_by_arm(tmp_path)
    assert (rows["v2s_m1"]["verdict"], rows["v2s_m1"]["n"]) == ("pending", 0)
    assert rows["v2s_wait"]["group"].startswith("D.") and rows["v2s_wait"]["mean"] is None
    assert ro.cells(rows["v2s_wait"])["score"] == "pending"
    assert rows["v2s_arm"]["verdict"] == "not adopted"  # a pending milestone adopts nothing yet


def test_change_adopted_only_while_live(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "MILESTONES", (("v2s_m0", "m0"), ("v2s_m1", "m1"), ("v2s_m2", "m2")))
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0)
    make_run(tmp_path, "v2s_m1_s11", cfg(lr=1e-4, grad_clip=1.0, model={"d": 128, "depth": 3}), 51.0)
    make_run(tmp_path, "v2s_m2_s11", cfg(lr=1e-4, grad_clip=1.0, model={"d": 256, "depth": 3}), 52.0)
    make_run(tmp_path, "v2s_old_s11", cfg(model={"d": 128, "depth": 3}), 50.0)
    make_run(tmp_path, "v2s_live_s11", cfg(model={"d": 256, "depth": 3}), 50.0)
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_m2"]["control"] == "v2s_m1"
    assert (rows["v2s_live"]["control"], rows["v2s_old"]["control"]) == ("v2s_m0", "v2s_m0")
    assert rows["v2s_live"]["verdict"] == "change adopted"  # model.d 256: introduced by m2, still live
    assert rows["v2s_old"]["verdict"] == "not adopted"  # model.d 128: introduced by m1, overwritten by m2


def test_missing_and_broken_files_skipped(tmp_path):
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0)
    (tmp_path / "v2s_norun_s11").mkdir()  # no run.json: not a run
    (tmp_path / "v2s_bad_s11").mkdir()
    (tmp_path / "v2s_bad_s11" / "run.json").write_text("{not json")
    make_run(tmp_path, "v2smoke_m0_j1", cfg(), 49.0)  # not an <arm>_s<seed> name
    rows, skipped = rows_by_arm(tmp_path)
    assert set(rows) == {"v2s_m0"}
    assert [(p.split("/")[-2], why) for p, why in skipped] == [
        ("v2s_bad_s11", "error"),
        ("v2s_norun_s11", "missing"),
    ]


def test_separate_eval_folder_found_via_train_run(tmp_path):
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0, eval_dir="eval_m0_s11")
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_m0"]["per_seed"] == {11: 50.0}
    assert rows["v2s_m0"]["sources"] == [str(tmp_path / "eval_m0_s11" / "report.json")]


def test_decision_ref_word_bounded():
    text = (
        "## D001 — First (2026-10-01)\nw4_rgb_enrich_color was run.\n"
        "## D002 — Second (2026-10-02)\nw4_rgb readout.\n## D003 — Third\nalso w4_rgb.\n"
    )
    secs = ro.decision_sections(text)
    assert ro.decision_ref("v2s_w4_rgb", secs) == "D002 — Second (2026-10-02) (also D003)"
    assert ro.decision_ref("v2s_w4_rgb_enrich_color", secs) == "D001 — First (2026-10-01)"
    assert ro.decision_ref("v2s_absent", secs) == ""


def test_tick_label_wraps_long_arm_names_under_the_stage():
    from scripts.report_overview import _tick_label
    lines = _tick_label("v1", "v2s_w4_rgb_enrich_color_e60s33", width=14).split("\n")
    assert lines[0] == "v1"
    assert "".join(lines[1:]) == "w4_rgb_enrich_color_e60s33", "wrapping must not drop or reorder characters"
    assert all(len(line) <= 15 for line in lines[1:]), "each wrapped line stays within width + trailing '_'"
    assert len(lines) > 2, "a long name must be wrapped onto several lines"
