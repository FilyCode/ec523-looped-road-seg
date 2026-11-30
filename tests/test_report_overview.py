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
    monkeypatch.setattr(ro, "PLANNED_ARMS", ())  # the live queue must not leak a pending row into unit tests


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


def test_delta_is_mean_of_paired_differences_on_shared_seeds(tmp_path):
    for s in (11, 12, 13):
        make_run(tmp_path, f"v2s_refA_s{s}", cfg(), 50.0 + (s == 13))
    make_run(tmp_path, "v2s_arm_s11", cfg(lr=1e-4), 51.0)
    make_run(tmp_path, "v2s_arm_s12", cfg(lr=1e-4), 52.0)
    rows, _ = rows_by_arm(tmp_path)
    r = rows["v2s_arm"]
    assert r["paired"] == {11: 1.0, 12: 2.0}
    assert r["delta"] == pytest.approx(1.5)  # not 51.5 - 151/3 = 1.167 over different seed sets
    assert ro.cells(r)["delta_basis"] == "2/2 seeds shared"


def test_single_seed_arm_is_not_credited_with_its_seeds_deviation(tmp_path):
    for s, v in ((11, 52.0), (12, 50.0), (13, 50.0)):  # s11 sits 1.33 above the control mean
        make_run(tmp_path, f"v2s_refA_s{s}", cfg(), v)
    make_run(tmp_path, "v2s_arm_s11", cfg(lr=1e-4), 52.0)  # identical to the control on s11
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_arm"]["delta"] == pytest.approx(0.0)  # unpaired mean difference would be +1.333


def test_delta_without_shared_seed_is_flagged_unpaired(tmp_path):
    make_run(tmp_path, "v2s_refA_s11", cfg(), 50.0)
    make_run(tmp_path, "v2s_arm_s12", cfg(lr=1e-4), 53.0)
    rows, _ = rows_by_arm(tmp_path)
    r = rows["v2s_arm"]
    assert r["delta"] == pytest.approx(3.0) and r["paired"] == {}
    assert ro.cells(r)["delta_basis"] == "UNPAIRED (no shared seed)"


def test_delta_vs_adopted_then_uses_shared_seeds_and_flags_basis(tmp_path):
    for s, v in ((11, 52.0), (12, 50.0), (13, 50.0)):
        make_run(tmp_path, f"v2s_m0_s{s}", cfg(), v, t=1000.0)
    make_run(tmp_path, "v2s_arm_s11", cfg(lr=1e-4), 53.0, t=2000.0)
    make_run(tmp_path, "v2s_other_s14", cfg(lr=2e-4), 53.0, t=2000.0)
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_arm"]["ref"] == "v2s_m0"
    assert rows["v2s_arm"]["delta_ref"] == pytest.approx(1.0)  # unpaired would be +2.333
    assert ro.cells(rows["v2s_arm"])["delta_ref_basis"] == "1/1 seeds shared"
    assert ro.cells(rows["v2s_other"])["delta_ref_basis"] == "UNPAIRED (no shared seed)"


def test_w7_arms_get_wave_7_stage_and_chapter_4():
    for arm in ("v2s_w7_arch_win4", "v2s_w7_clip3", "v2s_w7_stress50"):
        assert ro.stage_of(arm) == "wave 7"
        assert ro.chapter_of(arm) == "ch4"
    assert ro.stage_of("v2s_w6b_vl_prog16") == "wave 6b"


def test_final_wave_controls_get_their_own_stage_not_wave_2():
    assert ro.stage_of("v2s_w11_nofb_tversky_lr5e4_hole2_v3l") == "wave 11 (controls on final recipe)"
    assert ro.stage_of("v2s_w11_untied_tversky_lr5e4_hole2_v3l") == "wave 11 (controls on final recipe)"
    assert ro.stage_of("v2s_w10_final_tversky_e60s33") == "wave 10 (final model)"


def test_recipe_ranking_is_labelled_highest_dev_mean_not_final(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "FINAL_CANDIDATES", ("v2s_c1", "v2s_c2", "v2s_c3"))
    for arm, vals in (("v2s_c1", (50.0, 50.2)), ("v2s_c2", (50.1, 50.3)), ("v2s_c3", (60.0,))):
        for s, v in zip((11, 12), vals, strict=False):
            make_run(tmp_path, f"{arm}_s{s}", cfg(lr=len(arm) * 1e-5 + int(arm[-1]) * 1e-5), v)
    rows, _ = rows_by_arm(tmp_path)
    rec = ro.recipe_arms(list(rows.values()))
    assert rec["highest dev mean"] == "v2s_c2"  # c3 has n=1: not eligible
    assert "final" not in rec


def test_planned_arm_is_pending_row_until_runs_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "PLANNED_ARMS", (("v2s_plan", "ablation of x"),))
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0)
    rows, _ = rows_by_arm(tmp_path)
    r = rows["v2s_plan"]
    assert (r["verdict"], r["n"], r["group"][:2]) == ("pending", 0, "D.")
    assert ro.cells(r)["score"] == "pending" and r["change"] == "ablation of x"
    make_run(tmp_path, "v2s_plan_s11", cfg(lr=1e-4))  # training started: real row replaces it
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_plan"]["change"] != "ablation of x" and rows["v2s_plan"]["verdict"] == "pending"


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


def test_removal_adopted_and_addition_stays_change_adopted(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "MILESTONES", (("v2s_m0", "m0"), ("v2s_m1", "m1")))
    make_run(tmp_path, "v2s_m0_s11", cfg(edge_w=30.0), 50.0, t=1000.0)
    make_run(tmp_path, "v2s_m1_s11", cfg(grad_clip=1.0, lr=1e-4), 51.0, t=3000.0)  # edge_w gone
    make_run(tmp_path, "v2s_noedge_s11", cfg(), 50.5, t=2000.0)  # removes edge_w (m0 -> arm)
    make_run(tmp_path, "v2s_clip_s11", cfg(edge_w=30.0, grad_clip=1.0), 50.5, t=2000.0)  # adds grad_clip
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_noedge"]["control"] == "v2s_m0"
    assert rows["v2s_noedge"]["verdict"] == "removal adopted"
    assert rows["v2s_clip"]["verdict"] == "change adopted"


def test_removal_not_adopted_when_component_back_in_later_milestone(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "MILESTONES", (("v2s_m0", "m0"), ("v2s_m1", "m1")))
    make_run(tmp_path, "v2s_m0_s11", cfg(edge_w=30.0), 50.0, t=1000.0)
    make_run(tmp_path, "v2s_m1_s11", cfg(edge_w=30.0, grad_clip=1.0, lr=1e-4), 51.0, t=3000.0)  # edge_w kept
    make_run(tmp_path, "v2s_noedge_s11", cfg(), 50.5, t=2000.0)
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_noedge"]["verdict"] == "not adopted"


def test_adopted_recipe_then_same_schedule_else_current(tmp_path, monkeypatch):
    monkeypatch.setattr(ro, "MILESTONES", (("v2s_m0", "m0"), ("v2s_m1", "m1"), ("v2s_m2", "m2")))
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0, t=1000.0)  # 30 ep
    make_run(tmp_path, "v2s_m1_s11", cfg(epochs=60, lr=1e-4), 52.0, t=3000.0)
    make_run(tmp_path, "v2s_m2_s11", cfg(epochs=60, lr=2e-4), 53.0, t=9000.0)  # later than the arms
    make_run(tmp_path, "v2s_a30_s11", cfg(grad_clip=1.0), 51.0, t=4000.0)  # 30 ep: m0 same schedule
    make_run(tmp_path, "v2s_a15_s11", cfg(epochs=15), 51.5, t=4000.0)  # no 15-ep milestone: current = m1
    make_run(tmp_path, "v2s_a60_s11", cfg(epochs=60, lr=1e-4, grad_clip=1.0), 52.5, t=4000.0)
    rows, _ = rows_by_arm(tmp_path)
    assert (rows["v2s_a30"]["ref"], rows["v2s_a30"]["ref_same_schedule"]) == ("v2s_m0", True)
    assert rows["v2s_a30"]["delta_ref"] == pytest.approx(1.0)
    assert (rows["v2s_a15"]["ref"], rows["v2s_a15"]["ref_same_schedule"]) == ("v2s_m1", False)
    assert rows["v2s_a15"]["delta_ref"] == pytest.approx(-0.5)
    assert ro.cells(rows["v2s_a15"])["ref"] == "v2s_m1 (other schedule)"
    assert rows["v2s_a60"]["ref"] == "v2s_m1"  # m2 started after the arm


def test_steps_confound_from_copies_and_epochs(tmp_path):
    make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0, t=1000.0)
    make_run(tmp_path, "v2s_dup_s11", cfg(copies={"n": 2}), 50.5, t=1000.0)
    make_run(tmp_path, "v2s_short_s11", cfg(epochs=15, copies={"n": 2}), 50.5, t=1000.0)  # same 30 units
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_m0"]["steps"] == 30 and rows["v2s_m0"]["confound"] == ""
    assert rows["v2s_dup"]["steps"] == 60
    assert "vs control 2.0x steps" in rows["v2s_dup"]["confound"]
    assert rows["v2s_short"]["confound"] == ""


def test_steps_taken_from_loss_log(tmp_path):
    d = make_run(tmp_path, "v2s_m0_s11", cfg(), 50.0)
    (d / "loss_log.json").write_text(json.dumps([{"step": 50}, {"step": 9400}]))
    rows, _ = rows_by_arm(tmp_path)
    assert rows["v2s_m0"]["steps"] == 9400


@pytest.mark.parametrize(
    ("arm", "expected"),
    [
        ("v2s_w9_tversky_lr5e4_hole2_k1_v3l", True),
        ("refiner_v1_k1", True),
        ("refiner_v1_capb", True),
        ("v2s_w9_tversky_lr5e4_hole2_v3l", False),
        ("v2s_w5g_prog16_k16", False),
        ("v2s_w5k_k8", False),
    ],
)
def test_k1_only_rule_matches_k1_trained_controls_only(arm, expected):
    assert bool(ro.K1_ONLY_ARM.search(arm)) is expected


def test_split_k1_only_removes_them_from_tests_panel_rows():
    rows = [{"arm": "refiner_v1_k1"}, {"arm": "v2s_a"}, {"arm": "refiner_v1_capb"}]
    kept, dropped = ro.split_k1_only(rows)
    assert [r["arm"] for r in kept] == ["v2s_a"]
    assert [r["arm"] for r in dropped] == ["refiner_v1_k1", "refiner_v1_capb"]


def test_change_adopted_is_hollow_and_distinct_from_adopted_and_legend_lists_pending():
    assert ro.verdict_face("adopted") == ro.VERDICT_COLOUR["adopted"]
    assert ro.verdict_face("change adopted") == "none"
    handles = ro.verdict_handles(v for v in ["adopted", "change adopted", "pending", "not adopted"])
    labels = [h.get_label() for h in handles]
    assert labels == ["adopted", "change adopted", "not adopted", "pending"]
    by = dict(zip(labels, handles, strict=True))
    assert by["change adopted"].get_markerfacecolor() == "none"
    assert by["adopted"].get_markerfacecolor() != "none"


def test_final_label_replaces_highest_only_for_the_frozen_arm():
    assert ro.stage_label(ro.HIGHEST, ro.FROZEN_ARM) == ro.FROZEN_LABEL
    assert ro.stage_label(ro.HIGHEST, "v2s_other") == ro.HIGHEST
    assert ro.stage_label("v1", ro.FROZEN_ARM) == "v1"
