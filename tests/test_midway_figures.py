"""scripts/midway_figures.py and the default output of scripts/method_diagram.py on synthetic run dirs.

The plotted numbers are checked through the `data` the plot functions return (the arrays given to matplotlib),
against the values written into the fixtures; no pixels are compared.
"""
import json

import pytest
from PIL import Image

from scripts import method_diagram, screen_table
from scripts import midway_figures as mf

QS = {0: 0.40, 1: 0.45, 2: 0.46, 4: 0.47, 8: 0.48}


def make_run(root, name, score, q_shift=0.0, ks=QS, tiles=3):
    ev = root / name / "eval_dev"
    (ev / "pred_k4").mkdir(parents=True)
    ordinary = {str(k): {"overall": {"quality": q + q_shift, "road_iou": 0.5, "cldice": 0.5,
                                     "boundary_iou": 0.1}} for k, q in ks.items()}
    (ev / "report.json").write_text(json.dumps({"ordinary": ordinary, "score": score,
                                                "checkpoint_sha256": name}))
    (ev / "pred_k4" / "run.json").write_text(json.dumps({"images": [{}] * tiles}))


BASE = {11: 49.0, 12: 49.5, 13: 49.2}
STRIP = {11: 50.0, 12: 50.3, 13: 50.1}
KITCHEN = {11: 50.5, 12: 50.6, 13: 50.2}
PLACEBO = {11: 48.5, 12: 49.9, 13: 49.0}


@pytest.fixture
def runs(tmp_path):
    for s in (11, 12, 13):
        make_run(tmp_path, f"v2s_base_s{s}", BASE[s], q_shift=-0.01 * (s - 10))
        make_run(tmp_path, f"v2s_strip_s{s}", STRIP[s], q_shift=0.01 * (s - 10))
        make_run(tmp_path, f"v2s_kitchen_s{s}", KITCHEN[s], q_shift=0.02)
        make_run(tmp_path, f"v2s_placebo_draw_s{s}", PLACEBO[s])
    make_run(tmp_path, "v2s_depth1_s11", 40.0)  # s11 score far below base mean - margin: dropped, no s12/s13
    return tmp_path


def test_kcurve_data_is_mean_and_minmax_of_the_report_json(runs):
    d = mf.kcurve_data(runs)
    b = d["curves"]["strip"]
    want = [QS[4] + 0.01 * (s - 10) for s in (11, 12, 13)]
    assert b[4]["mean"] == pytest.approx(sum(want) / 3)
    assert (b[4]["lo"], b[4]["hi"], b[4]["n"]) == (pytest.approx(min(want)), pytest.approx(max(want)), 3)
    assert sorted(b) == sorted(QS)
    assert d["submitted"][2] == pytest.approx(QS[2] + 0.03)  # strip s13 only
    assert d["scores"]["v1"] == BASE and d["scores"]["kitchen"] == KITCHEN
    assert d["missing"] == []


def test_kcurve_names_a_missing_run(runs):
    (runs / "v2s_kitchen_s12" / "eval_dev" / "report.json").unlink()
    d = mf.kcurve_data(runs)
    assert d["missing"] == ["v2s_kitchen_s12"]
    assert d["curves"]["kitchen"][4]["n"] == 2
    assert 12 not in d["scores"]["kitchen"]


def test_screen_data_uses_build_rows_d_s_and_verdicts(runs):
    d = mf.screen_data(runs)
    rows = {r["arm"]: r for r in d["rows"]}
    assert rows["strip"]["d"] == {s: pytest.approx(STRIP[s] - BASE[s]) for s in (11, 12, 13)}
    assert rows["strip"]["complete"] and rows["strip"]["verdict"] is screen_table.Verdict.NOT_EXCLUDED
    # placebo band = min..max of the placebo arm's d_s
    dp = [PLACEBO[s] - BASE[s] for s in (11, 12, 13)]
    assert d["placebo_band"] == (pytest.approx(min(dp)), pytest.approx(max(dp)))
    assert rows["depth1"]["d"] == {11: pytest.approx(40.0 - BASE[11])}
    assert not rows["depth1"]["complete"] and rows["depth1"]["label"] == "dropped at s11"
    means = [r["mean"] for r in d["rows"]]
    assert means == sorted(means)
    assert rows["kitchen"]["verdict"] is screen_table.Verdict.COMBO
    assert "axial" in d["no_d"] and not {"strip", "kitchen", "depth1"} & set(d["no_d"])  # axial: no runs


def test_screen_readout_arm_plots_the_fill16_d_s(runs):
    for s in (11, 12, 13):
        make_run(runs, f"v2s_smooth_s{s}", 60.0)  # staff d_s ~ +11
        ev = runs / f"v2s_smooth_s{s}" / "eval_dev"
        (ev / "fill16.json").write_text(json.dumps({"checkpoint_sha256": f"v2s_smooth_s{s}", "limit": None,
                                                    "score_fill16": 48.0 + s / 100,
                                                    "sets": {n: {"report_check": {"status": "ok"}}
                                                             for n in screen_table.SET_NAMES}}))
        bev = runs / f"v2s_base_s{s}" / "eval_dev"
        (bev / "fill16.json").write_text(json.dumps({"checkpoint_sha256": f"v2s_base_s{s}", "limit": None,
                                                     "score_fill16": 47.0,
                                                     "sets": {n: {"report_check": {"status": "ok"}}
                                                              for n in screen_table.SET_NAMES}}))
    row = {r["arm"]: r for r in mf.screen_data(runs)["rows"]}["smooth"]
    assert row["d"][11] == pytest.approx(48.11 - 47.0)
    assert row["d"][11] != pytest.approx(60.0 - BASE[11])


def write_transitions(path):
    def run(p_cw, p_wc, rec):
        return {"transitions": {"0->1": {"overall": {"p_correct_to_wrong": p_cw, "p_wrong_to_correct": p_wc,
                                                     "skeleton_recovery_share": rec}},
                                "1->2": {"overall": {"p_correct_to_wrong": None, "p_wrong_to_correct": 0.001,
                                                     "skeleton_recovery_share": 0.05}}}}
    path.write_text(json.dumps({"runs": {"v2s_base_s11": run(0.002, 0.004, 0.15),
                                         "v2s_base_s12": run(0.004, 0.006, 0.25),
                                         "v2s_kitchen_s11": run(0.001, 0.003, 0.30),
                                         "v2s_strip_s11": run(0.9, 0.9, 0.9),
                                         "v2s_base_s13": {"transitions": {}}}}))


def write_perturb(d):
    for name, off in (("base", 0.0), ("kitchen", 0.02)):
        a = {sg: {str(k): {"A_mean": 0.4 + off - float(sg) / 10 + k / 100, "A_sd": 0.0,
                           "A_draws": [0.3 + off, 0.5 + off, 0.4 + off - float(sg) / 10 + k / 100]
                           if sg != "0.0" else [0.4 + off + k / 100]} for k in (1, 2, 4, 8)}
             for sg in ("0.0", "0.25", "0.5", "1.0")}
        (d / f"perturb_v2s_{name}_s11.json").write_text(json.dumps({"A": a}))


def test_transitions_data_takes_seeds_per_arm_and_ignores_other_runs(tmp_path):
    f = tmp_path / "t.json"
    write_transitions(f)
    d = mf.transitions_data(f)
    assert d["arms"]["v1"]["p_wrong_to_correct"]["0->1"] == {11: 0.004, 12: 0.006}
    assert d["arms"]["kitchen"]["skeleton_recovery_share"]["0->1"] == {11: 0.30}
    assert "1->2" not in d["arms"]["v1"]["p_correct_to_wrong"]  # None value is left out, not plotted as 0
    # strip is not an arm of this panel; base s13 has no transitions
    assert d["runs"] == ["v2s_base_s11", "v2s_base_s12", "v2s_kitchen_s11"]


def test_transitions_data_without_a_file_says_so(tmp_path):
    assert "no --transitions" in mf.transitions_data(None)["missing"]
    d = mf.transitions_data(tmp_path / "absent.json")
    assert d["runs"] == [] and "missing" in d["missing"]


def test_perturb_data_reads_a_mean_and_draws(tmp_path):
    write_perturb(tmp_path)
    d = mf.perturb_data(tmp_path)
    assert d["missing"] == []
    assert d["arms"]["kitchen"]["0.5"][4]["mean"] == pytest.approx(0.4 + 0.02 - 0.05 + 0.04)
    assert d["arms"]["v1"]["0.25"][1]["draws"][0] == 0.3
    assert list(d["arms"]["v1"]) == ["0.0", "0.25", "0.5", "1.0"]
    (tmp_path / "perturb_v2s_base_s11.json").unlink()
    assert mf.perturb_data(tmp_path)["missing"] == ["perturb_v2s_base_s11.json"]


def test_main_writes_the_three_figures_as_png_and_pdf(runs, tmp_path):
    write_transitions(tmp_path / "t.json")
    write_perturb(tmp_path)
    out = tmp_path / "out"
    written = mf.main(["--runs", str(runs), "--out-dir", str(out), "--transitions", str(tmp_path / "t.json"),
                       "--perturb-dir", str(tmp_path)])
    assert {p.name for p in written} == {f"{s}.{e}" for s in ("midway_kcurve", "screen_overview",
                                                              "step_diagnostics") for e in ("png", "pdf")}
    for p in written:
        assert p.stat().st_size > 1000, p
    with Image.open(out / "step_diagnostics.png") as im:
        assert im.size[0] > im.size[1] > 400
    assert (out / "midway_kcurve.pdf").read_bytes().startswith(b"%PDF")


def test_steps_figure_works_without_transitions_file(runs, tmp_path):
    write_perturb(tmp_path)
    fig, data = mf.plot_steps(runs, tmp_path, None)
    assert data["transitions"]["runs"] == [] and len(fig.axes) == 5


# --- method_diagram: default behaviour unchanged ----------------------------------------------------

def test_method_diagram_default_output_is_the_v1_figure(tmp_path):
    cfg = json.loads((method_diagram.REPO / "configs" / "refiner_v1.json").read_text())
    assert method_diagram.labels(cfg) == method_diagram.labels(cfg, submission=False)
    assert "mix" not in method_diagram.labels(cfg)
    written = method_diagram.main(["--out-dir", str(tmp_path)])
    assert {p.name for p in written} == {"method_diagram.png", "method_diagram.pdf"}
    with Image.open(tmp_path / "method_diagram.png") as new, \
            Image.open(method_diagram.REPO / "docs" / "figures" / "method_diagram.png") as old:
        assert new.size == old.size, "default method_diagram.png has the size of the committed v1 figure"


def test_method_diagram_submission_labels_come_from_recipe_and_code(tmp_path):
    cfg = json.loads((method_diagram.REPO / "configs" / "refiner_v1.json").read_text())
    lab = method_diagram.labels(cfg, submission=True)
    for token in ("1x15", "15x1", "zero-init", "6 heads", "window 8", "4 global tokens", "d=192", "3 blocks"):
        assert token in "\n".join(lab.values()), token
    written = method_diagram.main(["--out-dir", str(tmp_path), "--model", "submission"])
    assert {p.name for p in written} == {"method_diagram_submission.png", "method_diagram_submission.pdf"}
