"""scripts/results_tables.py on synthetic run dirs; the producers' own functions make the analysis files."""
import json
import statistics

import pytest
import torch
from submission.refiner import LoopRefiner

from roadseg.variants import AvgPoolRefiner
from scripts import contrast_bootstrap, paired_bootstrap, stress_regions, width_recall
from scripts import results_tables as rt
from tests import test_stress_regions as tsr
from tests import test_width_recall as twr
from tests.test_paired_bootstrap import add_eval_dir, make_eval_dir, noisy, perfect, write_report

KS = (0, 1, 2, 4)


def overall(q, scale=1.0):
    return {"quality": q, "road_iou": 0.5 * scale, "cldice": 0.6 * scale, "boundary_iou": 0.07 * scale}


def make_run(root, name, qs=None, stress=0.3, score=40.0, variant="looped", seed=11, dirty=False,
             head="a" * 40, ablation="none", capb=False, domains=None, seconds=10.0, n_img=5, extra_cfg=None):
    """runs/<name>/{run.json, eval_dev/report.json, eval_dev/eval_k{K}.json} in the layout run_eval writes."""
    qs = qs or {0: 0.2, 1: 0.3, 2: 0.4, 4: 0.5}
    ev = root / name / "eval_dev"
    ev.mkdir(parents=True)
    ordinary = {str(k): {"overall": overall(q), "by_domain": {
        d: overall(q + off) for d, off in (domains or {"urban": 0.01, "rural": -0.01}).items()}}
        for k, q in qs.items()}
    rep = {"checkpoint_sha256": "0123456789abcdef" * 4, "git_head": head, "git_dirty": dirty,
           "ablation": ablation, "ordinary": ordinary,
           "runs": {f"ordinary_k{k}": {"seconds": seconds * (k + 1), "peak_cuda_bytes": 2**20 * (k + 1)}
                    for k in qs},
           "score": score, "gpu_hours": 0.5}
    if stress is not None:
        rep["stress"] = {"overall": overall(stress), "by_domain": {}, "by_corruption": {}}
        rep["runs"]["stress_k4"] = {"seconds": 7.0, "peak_cuda_bytes": 2**21}
    if capb:  # run_eval_capb.py: control key, no variant, no stress_by_k
        rep["control"] = "B"
    else:
        rep["variant"] = variant
        rep["stress_by_k"] = {"4": rep["stress"]} if stress is not None else {}
    if score is None:
        rep["score_note"] = "no leaderboard score: ablation"
    (ev / "report.json").write_text(json.dumps(rep))
    for k in qs:
        (ev / f"eval_k{k}.json").write_text(json.dumps({"number_of_images": n_img}))
    (ev / "eval_stress_k4.json").write_text(json.dumps({"number_of_images": 2 * n_img}))
    (root / name / "run.json").write_text(json.dumps({
        "config": {"name": name, "seed": seed, "cap": 4.0, **(extra_cfg or {})},
        "gpu_hours": 0.25, "peak_cuda_gib": 3.5, "peak_host_gib": 6.0}))
    return ev


def cell(table, key, column):
    headers, rows = table
    (row,) = [r for r in rows if r[0] == key]
    return row[headers.index(column)]


def test_missing_artifact_is_not_available_row_never_skipped(tmp_path):
    make_run(tmp_path, "refiner_v1_s11")
    t = rt.run_table(tmp_path)
    assert [r[0] for r in t[1]] == [name for name, _ in rt.RUNS]  # one row per listed run, none skipped
    assert cell(t, "refiner_v1_s12", "A@K4") == rt.NA and cell(t, "refiner_v1_s12", "score") == rt.NA
    assert cell(t, "refiner_v1_s11", "A@K4") != rt.NA  # liveness: the present run is read
    assert "refiner_v1_s12/eval_dev/report.json" in cell(t, "refiner_v1_s12", "artifact")


def test_unreadable_report_is_error_not_skipped(tmp_path):
    ev = make_run(tmp_path, "refiner_v1_s11")
    make_run(tmp_path, "refiner_v1_s12")  # a readable run supplies the K columns
    (ev / "report.json").write_text("{not json")
    t = rt.run_table(tmp_path)
    assert cell(t, "refiner_v1_s11", "A@K4").startswith("error")


def test_run_table_values(tmp_path):
    make_run(tmp_path, "refiner_v1_s11", qs={0: 0.2, 1: 0.3, 2: 0.4, 4: 0.5123}, stress=0.3456, score=41.25,
             head="abcdef1234567890" * 2 + "abcdefab")
    make_run(tmp_path, "refiner_v1_k1_s11", qs={0: 0.2, 1: 0.31}, stress=None, score=None)  # no K4, no stress
    make_run(tmp_path, "refiner_v1_capb_s11", capb=True, dirty=True)
    dirty = tmp_path / "refiner_v1_s11" / "eval_dev_dirty_123"
    dirty.mkdir()
    (dirty / "report.json").write_text(json.dumps({"ordinary": {"4": {"overall": overall(0.99)}}}))
    t = rt.run_table(tmp_path)
    assert float(cell(t, "refiner_v1_s11", "A@K4")) == pytest.approx(0.5123, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "stress A (K4)")) == pytest.approx(0.3456, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "score")) == pytest.approx(41.25, abs=5e-3)
    assert cell(t, "refiner_v1_s11", "git_head") == "abcdef1"
    assert cell(t, "refiner_v1_s11", "checkpoint_sha256") == "0123456789ab"
    assert cell(t, "refiner_v1_s11", "metric K") == "4"
    assert float(cell(t, "refiner_v1_s11", "cldice")) == pytest.approx(0.6)
    # run without K4: metrics at its own largest K, K4 and stress and score cells not available
    assert cell(t, "refiner_v1_k1_s11", "metric K") == "1"
    assert cell(t, "refiner_v1_k1_s11", "A@K4") == rt.NA
    assert cell(t, "refiner_v1_k1_s11", "stress A (K4)") == rt.NA
    assert cell(t, "refiner_v1_k1_s11", "score") == rt.NA
    assert float(cell(t, "refiner_v1_k1_s11", "A@K1")) == pytest.approx(0.31)
    # B's report (run_eval_capb.py): no variant key, stress under "stress", git_dirty kept as written
    assert cell(t, "refiner_v1_capb_s11", "variant") .startswith(rt.NA)
    assert float(cell(t, "refiner_v1_capb_s11", "stress A (K4)")) == pytest.approx(0.3)
    assert cell(t, "refiner_v1_capb_s11", "git_dirty") == "True"
    assert cell(t, "refiner_v1_s11", "git_dirty") == "False"  # False is a value, not a missing cell
    assert cell(t, "refiner_v1_s11", "A@K4") != "0.9900"  # eval_dev_dirty_* ignored


def test_seed_mean_sd(tmp_path):
    for sd, q in ((11, 0.4), (12, 0.5), (13, 0.6)):
        make_run(tmp_path, f"refiner_v1_s{sd}", qs={4: q}, score=10 * q)
    make_run(tmp_path, "refiner_v1_avgpool_s11", qs={4: 0.3}, score=3.0)
    make_run(tmp_path, "refiner_v1_avgpool_s12", qs={4: 0.5}, score=5.0)  # s13 missing
    t = rt.seed_table(tmp_path)
    assert cell_by(t, "main", "A@K4", "n") == "3"
    mean = float(cell_by(t, "main", "A@K4", "mean"))
    assert mean == pytest.approx(statistics.mean([0.4, 0.5, 0.6]), abs=5e-5)
    assert float(cell_by(t, "main", "A@K4", "sd")) == pytest.approx(0.1, abs=5e-5)  # sample sd, ddof=1
    assert cell_by(t, "avgpool", "A@K4", "n") == "2"  # states the n actually available
    assert float(cell_by(t, "avgpool", "A@K4", "mean")) == pytest.approx(0.4, abs=5e-5)
    assert float(cell_by(t, "main", "score", "mean")) == pytest.approx(5.0, abs=5e-3)


def cell_by(table, arm, metric, column):
    headers, rows = table
    (row,) = [r for r in rows if r[0] == arm and r[1] == metric]
    return row[headers.index(column)]


def test_by_domain(tmp_path):
    make_run(tmp_path, "refiner_v1_s11", qs={0: 0.2, 4: 0.5}, domains={"urban": 0.05, "rural": -0.03})
    make_run(tmp_path, "refiner_v1_k1_s11", qs={0: 0.2, 1: 0.3})
    t = rt.domain_table(tmp_path)
    assert float(cell(t, "refiner_v1_s11", "urban K4")) == pytest.approx(0.55, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "rural K0")) == pytest.approx(0.17, abs=5e-5)
    assert cell(t, "refiner_v1_k1_s11", "urban K4") == rt.NA
    assert all(r[0].endswith("_s11") for r in t[1])  # s11 runs only


def test_ablations_read_sibling_eval_json_else_not_available(tmp_path):
    ev = make_run(tmp_path, "refiner_v1_s11", qs={4: 0.5})
    for ab in ("reset-state", "no-mask-feedback"):  # the layout run_ablations.qsub leaves: masks (+ run.json)
        (ev / f"ablation_{ab}" / "masks").mkdir(parents=True)
    (ev / "eval_ablation_reset-state.json").write_text(json.dumps({
        "ablation": "reset-state", "number_of_images": 5, "overall": overall(0.42)}))
    t = rt.ablation_table(tmp_path)
    assert float(cell(t, "reset-state", "quality")) == pytest.approx(0.42)
    assert float(cell(t, "reset-state", "quality - main K4")) == pytest.approx(-0.08, abs=5e-5)
    assert cell(t, "no-mask-feedback", "quality") == rt.NA
    assert "eval_ablation_no-mask-feedback.json" in cell(t, "no-mask-feedback", "note")


def test_ablations_without_any_dir_still_lists_both(tmp_path):
    t = rt.ablation_table(tmp_path)
    assert sorted(r[0] for r in t[1]) == ["no-mask-feedback", "reset-state"]
    assert all(r[t[0].index("quality")] == rt.NA for r in t[1])


@pytest.fixture(scope="module")
def analysis_files(tmp_path_factory):
    """Real producers' outputs: paired_bootstrap, contrast_bootstrap, stress_regions, width_recall."""
    root = tmp_path_factory.mktemp("analysis")
    out = root / "runs" / "analysis_2026-10-24"
    out.mkdir(parents=True)
    (root / "pb").mkdir()
    main, manifest = make_eval_dir(root / "pb", {0: noisy, 1: noisy, 4: perfect})
    write_report(main, manifest)
    other = add_eval_dir(root / "pb" / "other", manifest, {1: noisy})
    write_report(other, manifest, ks=(1,))
    res = paired_bootstrap.bootstrap(main, manifest, n_boot=50, compare=[(other, 1, 4)])
    (out / "main_vs_controls_bootstrap.json").write_text(json.dumps(res))
    con = contrast_bootstrap.contrast([(1, main, 4), (-1, other, 1)], manifest, n_boot=50,
                                      name="e3_cap16_multistep")
    (out / "e3_cap16_multistep.json").write_text(json.dumps(con))
    (root / "sr").mkdir()
    rows = tsr.make_rows(root / "sr")
    a = root / "sr" / "a"
    tsr._write_run(a, rows, tsr.good_preds, (0, 1, 4), (0, 1, 4))
    sres = stress_regions.analyse({"a": a}, {"a": a / "clean"}, [0, 1, 4], n_boot=20)
    (out / "e2_stress_regions.json").write_text(json.dumps(sres))
    (root / "wr").mkdir()
    m, wrows = twr.make_manifest(root / "wr")
    arms = twr.two_arms(root / "wr", wrows, {"x": [40, 30, 20], "y": [0, 0, 0]})
    wres = width_recall.analyse(arms, m, [1, 4], n_boot=20)
    (root / "runs" / "e1_width_recall").mkdir()
    (root / "runs" / "e1_width_recall" / "result.json").write_text(json.dumps(wres))
    return root / "runs", {"pb": res, "con": con, "sr": sres, "wr": wres}


def test_analysis_tables_render_producer_values(analysis_files):
    runs, res = analysis_files
    t = rt.analysis_table(runs)
    h = t[0]
    n_col, lo_col, pt_col = h.index("n_tiles"), h.index("ci95_lo"), h.index("point")

    def row(artifact, contrast):
        (r,) = [r for r in t[1] if r[0].endswith(artifact) and r[1] == contrast]
        return r
    r = row("main_vs_controls_bootstrap.json", "A4_minus_A0")
    assert float(r[pt_col]) == pytest.approx(res["pb"]["A4_minus_A0"]["point"], abs=5e-5)
    assert float(r[lo_col]) == pytest.approx(res["pb"]["A4_minus_A0"]["ci95"][0], abs=5e-5)
    assert r[n_col] == str(res["pb"]["n_tiles"]) and float(r[pt_col]) > 0  # liveness
    (c,) = res["pb"]["comparisons"]
    r = row("main_vs_controls_bootstrap.json", "A4(main) - A1(other)")
    assert float(r[pt_col]) == pytest.approx(c["point"], abs=5e-5)
    r = row("e3_cap16_multistep.json", "e3_cap16_multistep [quality]")
    assert float(r[pt_col]) == pytest.approx(res["con"]["point"], abs=5e-5)
    assert r[n_col] == str(res["con"]["n_tiles"])
    key = "a/occlusion/box_iou_gain_K4_minus_K0"
    r = row("e2_stress_regions.json", key)
    assert float(r[pt_col]) == pytest.approx(res["sr"]["contrasts"][key]["point"], abs=5e-5)
    assert r[n_col] == str(res["sr"]["contrasts"][key]["n_tiles"])
    r = row("result.json", "all/s11/D_narrow_recall_K4_minus_K1")
    want = res["wr"]["contrasts"]["all/s11/D_narrow_recall_K4_minus_K1"]["point"]
    assert float(r[pt_col]) == pytest.approx(want, abs=5e-5)
    r = row("result.json", "summary all/D_narrow_recall_K4_minus_K1")
    assert float(r[pt_col]) == pytest.approx(
        res["wr"]["summary"]["all/D_narrow_recall_K4_minus_K1"]["mean_of_seeds"], abs=5e-5)
    assert "n_seeds=3" in r[h.index("note")]
    # an empty-pool contrast (point None) is a not-available cell, never 0
    r = row("e2_stress_regions.json", "a/shadow/box_iou_gain_K4_minus_K0")
    assert r[pt_col] == rt.NA


def test_analysis_missing_files_are_not_available_rows(tmp_path):
    t = rt.analysis_table(tmp_path)
    arts = [r[0] for r in t[1]]
    for f in ("main_vs_controls_bootstrap.json", "e3_interaction.json", "e3_cap16_multistep.json",
              "e2_stress_regions.json", "result.json"):
        (r,) = [r for r in t[1] if r[0].endswith(f)]
        assert rt.NA in r and "missing" in r[t[0].index("note")]
    assert len(arts) == 5


def test_param_counts_avgpool_delta_is_the_ytok_difference(tmp_path):
    ch = rt.active_encoder.CHANNELS
    loop, avg = LoopRefiner(ch), AvgPoolRefiner(ch)

    def n(m):
        return sum(p.numel() for p in m.parameters())
    # variants.py: ytok Linear(256, d) -> Linear(1, d), d = 192; everything else inherited unchanged
    hand = (256 * 192 + 192) - (1 * 192 + 192)
    assert hand == 48960 and n(loop.ytok) - n(avg.ytok) == hand
    shapes = lambda m: {k: v.shape for k, v in m.named_parameters() if not k.startswith("ytok")}  # noqa: E731
    assert shapes(loop) == shapes(avg)
    t = rt.param_table(tmp_path)
    assert int(cell(t, "looped", "trainable params").replace(",", "")) == n(loop)
    assert int(cell(t, "avgpool", "trainable params").replace(",", "")) == n(avg)
    assert int(cell(t, "avgpool", "delta vs looped").replace(",", "")) == -hand
    assert int(cell(t, "untied", "delta vs looped").replace(",", "")) > 0  # liveness: untied has 3 more cores
    assert int(cell(t, "cap16", "delta vs looped").replace(",", "")) == 0  # cap is a buffer, not a Parameter
    assert torch.is_tensor(next(iter(loop.parameters())))


def test_cap_row_names_config_differences(tmp_path):
    make_run(tmp_path, "refiner_v1_s11")
    make_run(tmp_path, "refiner_v1_cap16k4_s11", extra_cfg={"cap": 16.0})
    make_run(tmp_path, "refiner_v1_capb_s11", extra_cfg={"cap": 16.0, "step_weights": [1.0]})
    note = cell(rt.param_table(tmp_path), "cap16", "note")
    assert "refiner_v1_cap16k4_s11: cap" in note and "refiner_v1_capb_s11: cap, step_weights" in note


def test_compute_tables(tmp_path):
    make_run(tmp_path, "refiner_v1_s11", seconds=10.0, n_img=5)
    train, evals = rt.compute_tables(tmp_path)
    assert float(cell(train, "refiner_v1_s11", "train gpu_hours")) == pytest.approx(0.25)
    assert float(cell(train, "refiner_v1_s11", "peak_cuda_gib")) == pytest.approx(3.5)
    assert cell(train, "refiner_v1_s12", "train gpu_hours") == rt.NA
    (row,) = [r for r in evals[1] if r[0] == "refiner_v1_s11" and r[1] == "ordinary_k4"]
    h = evals[0]
    assert float(row[h.index("seconds")]) == pytest.approx(50.0)           # 10 * (4 + 1)
    assert float(row[h.index("peak MiB")]) == pytest.approx(5.0)
    assert float(row[h.index("seconds per tile")]) == pytest.approx(10.0)  # 50 s / 5 tiles
    (srow,) = [r for r in evals[1] if r[0] == "refiner_v1_s11" and r[1] == "stress_k4"]
    assert float(srow[h.index("seconds per tile")]) == pytest.approx(0.7)  # 7 s / 10 stress tiles


def test_main_writes_generated_doc(tmp_path):
    runs = tmp_path / "runs"
    for sd in (11, 12, 13):
        make_run(runs, f"refiner_v1_s{sd}", qs={4: 0.4 + 0.1 * (sd - 11)})
    doc = tmp_path / "out.md"
    rt.main(["--runs", str(runs), "--doc", str(doc)])
    text = doc.read_text()
    assert text.startswith("Generated by scripts/results_tables.py")
    assert "do not edit by hand" in text and "git " in text.splitlines()[0]
    assert "n = 3 seeds" in text
    assert "refiner_v1_s12/eval_dev/report.json" in text
