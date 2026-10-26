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


def overall(q):
    """Components differ from A and from each other, so a read at the wrong K or column shows."""
    return {"quality": q, "road_iou": q + 0.01, "cldice": q + 0.02, "boundary_iou": q / 10}


def make_run(root, name, qs=None, stress=0.3, score=40.0, variant="looped", seed=11, dirty=False,
             head="a" * 40, ablation="none", capb=False, domains=None, seconds=10.0, n_img=5, extra_cfg=None,
             step_weights=(0.2, 0.2, 0.1, 0.5), p_k6=0.1, latency=True):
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
    for k in qs:  # staff pred dir run.json: per-image model seconds; median != mean on purpose
        a = 0.01 * (k + 1)
        rec = {"timing_note": "staff note: no warmup",
               "images": [{"id": str(i), "seconds_with_trace_transfer": a + d}
                          for i, d in enumerate((0.0, 0.09, 0.01))] if latency else [{"id": "0"}]}
        (ev / f"pred_k{k}").mkdir()
        (ev / f"pred_k{k}" / "run.json").write_text(json.dumps(rec))
    (ev / "eval_stress_k4.json").write_text(json.dumps({"number_of_images": 2 * n_img}))
    (root / name / "run.json").write_text(json.dumps({
        "config": {"name": name, "seed": seed, "cap": 4.0, "step_weights": list(step_weights),
                   "p_k6": p_k6, **(extra_cfg or {})},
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
    # real A: trained at K=1 (step_weights [1.0]), evaluated K0..K8, collapsed outside its trained K
    make_run(tmp_path, "refiner_v1_k1_s11", qs={0: 0.2, 1: 0.31, 2: 0.2, 4: 0.12, 6: 0.1, 8: 0.1},
             stress=0.1, score=20.0, step_weights=(1.0,), p_k6=0.0)
    make_run(tmp_path, "refiner_v1_capb_s11", capb=True, dirty=True, step_weights=(1.0,), p_k6=0.0)
    dirty = tmp_path / "refiner_v1_s11" / "eval_dev_dirty_123"
    dirty.mkdir()
    (dirty / "report.json").write_text(json.dumps({"ordinary": {"4": {"overall": overall(0.99)}}}))
    t = rt.run_table(tmp_path)
    assert float(cell(t, "refiner_v1_s11", "A@K4")) == pytest.approx(0.5123, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "stress A (K4)")) == pytest.approx(0.3456, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "score")) == pytest.approx(41.25, abs=5e-3)
    assert cell(t, "refiner_v1_s11", "git_head") == "abcdef1"
    assert cell(t, "refiner_v1_s11", "checkpoint_sha256") == "0123456789ab"
    assert cell(t, "refiner_v1_s11", "trained K") == "4 (6 w.p. 0.1)"
    assert float(cell(t, "refiner_v1_s11", "cldice@K4")) == pytest.approx(0.5123 + 0.02, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "road_iou@K1")) == pytest.approx(0.31, abs=5e-5)
    assert "metric K" not in t[0]
    # A: components at K1 (its trained point) and at K4 (collapsed), both rendered, never the wrong one
    assert cell(t, "refiner_v1_k1_s11", "trained K") == "1"
    assert float(cell(t, "refiner_v1_k1_s11", "road_iou@K1")) == pytest.approx(0.32, abs=5e-5)
    assert float(cell(t, "refiner_v1_k1_s11", "cldice@K1")) == pytest.approx(0.33, abs=5e-5)
    assert float(cell(t, "refiner_v1_k1_s11", "boundary_iou@K1")) == pytest.approx(0.031, abs=5e-5)
    assert float(cell(t, "refiner_v1_k1_s11", "road_iou@K4")) == pytest.approx(0.13, abs=5e-5)
    assert float(cell(t, "refiner_v1_k1_s11", "A@K8")) == pytest.approx(0.1)
    assert cell(t, "refiner_v1_capb_s11", "trained K") == "1"
    assert cell(t, "refiner_v1_s12", "trained K") == rt.NA  # no run.json
    # B's report (run_eval_capb.py): no variant key, stress under "stress", git_dirty kept as written
    assert cell(t, "refiner_v1_capb_s11", "variant").startswith(rt.NA)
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
    make_run(tmp_path, "refiner_v1_s11", qs={0: 0.2, 1: 0.3, 4: 0.5}, domains={"urban": 0.05, "rural": -0.03})
    make_run(tmp_path, "refiner_v1_k1_s11", qs={0: 0.2, 1: 0.6, 2: 0.2, 4: 0.1, 8: 0.1},
             domains={"urban": 0.05, "rural": -0.03})
    t = rt.domain_table(tmp_path)
    assert float(cell(t, "refiner_v1_s11", "urban K4")) == pytest.approx(0.55, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "rural K0")) == pytest.approx(0.17, abs=5e-5)
    assert float(cell(t, "refiner_v1_s11", "urban K1")) == pytest.approx(0.35, abs=5e-5)
    # A (trained K=1) is shown at its own K1 as well as at K4
    assert float(cell(t, "refiner_v1_k1_s11", "rural K1")) == pytest.approx(0.57, abs=5e-5)
    assert float(cell(t, "refiner_v1_k1_s11", "urban K4")) == pytest.approx(0.15, abs=5e-5)
    assert cell(t, "refiner_v1_capb_s11", "urban K1") == rt.NA
    assert all(r[0].endswith("_s11") for r in t[1])  # s11 runs only


def test_ablations_read_sibling_eval_json_else_not_available(tmp_path):
    ev = make_run(tmp_path, "refiner_v1_s11", qs={4: 0.5})
    for ab in ("reset-state", "no-mask-feedback"):  # the layout run_ablations.qsub leaves: masks (+ run.json)
        (ev / f"ablation_{ab}" / "masks").mkdir(parents=True)
    (ev / "eval_ablation_reset-state.json").write_text(json.dumps({
        "ablation": "reset-state", "number_of_images": 5, "steps": 4,
        "checkpoint_sha256": "0123456789abcdef" * 4, "overall": overall(0.42)}))
    t = rt.ablation_table(tmp_path)
    assert float(cell(t, "reset-state", "quality")) == pytest.approx(0.42)
    assert float(cell(t, "reset-state", "quality - main K4")) == pytest.approx(-0.08, abs=5e-5)
    assert cell(t, "reset-state", "steps") == "4"
    assert cell(t, "reset-state", "checkpoint_sha256") == "0123456789ab"
    assert cell(t, "no-mask-feedback", "quality") == rt.NA
    assert "eval_ablation_no-mask-feedback.json" in cell(t, "no-mask-feedback", "note")


@pytest.mark.parametrize("steps,sha,why", [(2, "0123456789abcdef" * 4, "steps=2"),
                                           (4, "ff" * 32, "checkpoint differs")])
def test_ablation_delta_refused_on_other_steps_or_checkpoint(tmp_path, steps, sha, why):
    ev = make_run(tmp_path, "refiner_v1_s11", qs={4: 0.5})
    (ev / "eval_ablation_reset-state.json").write_text(json.dumps({
        "steps": steps, "checkpoint_sha256": sha, "number_of_images": 5, "overall": overall(0.42)}))
    t = rt.ablation_table(tmp_path)
    assert float(cell(t, "reset-state", "quality")) == pytest.approx(0.42)  # liveness: the file is read
    assert cell(t, "reset-state", "quality - main K4") == rt.NA
    assert why in cell(t, "reset-state", "note")
    assert cell(t, "reset-state", "steps") == str(steps)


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
    dirs = {n: add_eval_dir(root / "e3" / n / "eval_dev", manifest, probs)
            for n, probs in (("cap", {4: perfect}), ("capb", {1: noisy}), ("main", {4: noisy}),
                             ("a", {1: perfect}))}
    e3 = contrast_bootstrap.contrast([(1, dirs["cap"], 4), (-1, dirs["capb"], 1), (-1, dirs["main"], 4),
                                      (1, dirs["a"], 1)], manifest, n_boot=50, name="e3_interaction")
    (out / "e3_interaction.json").write_text(json.dumps(e3))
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
    return root / "runs", {"pb": res, "con": con, "e3": e3, "sr": sres, "wr": wres}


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
    assert len(arts) == 6
    (r,) = [r for r in t[1] if r[0].endswith("e2_stress_regions_B_k1.json")]
    assert rt.NA in r and r[t[0].index("note")] == "artifact missing"


def test_e2_addendum_read_with_cells_rows_when_present(analysis_files, tmp_path):
    runs, res = analysis_files
    key = "a/occlusion/box_iou_gain_K4_minus_K0"
    t = rt.analysis_table(runs)  # addendum absent from the fixture: the missing row
    (r,) = [r for r in t[1] if r[0].endswith("e2_stress_regions_B_k1.json")]
    assert r[t[0].index("note")] == "artifact missing"
    add = {"contrasts": {key: {**res["sr"]["contrasts"][key], "point": 0.123456}}}
    runs2 = tmp_path / "runs"
    (runs2 / rt.ANALYSIS_DIR).mkdir(parents=True)
    (runs2 / rt.ANALYSIS_DIR / "e2_stress_regions_B_k1.json").write_text(json.dumps(add))
    t = rt.analysis_table(runs2)
    arts = [r[0] for r in t[1]]
    i, j = (next(n for n, a in enumerate(arts) if a.endswith(f)) for f in
            ("e2_stress_regions.json", "e2_stress_regions_B_k1.json"))
    assert i < j and arts[j - 1].endswith("e2_stress_regions.json")  # right after e2_stress_regions
    assert t[1][j][1] == key and t[1][j][t[0].index("point")] == "0.1235"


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
    make_run(tmp_path, "refiner_v1_s12", seconds=10.0, n_img=5, latency=False)  # no field in pred run.json
    train, evals, notes = rt.compute_tables(tmp_path)
    assert float(cell(train, "refiner_v1_s11", "train gpu_hours")) == pytest.approx(0.25)
    assert float(cell(train, "refiner_v1_s11", "peak_cuda_gib")) == pytest.approx(3.5)
    assert cell(train, "refiner_v1_avgpool_s11", "train gpu_hours") == rt.NA
    h = evals[0]

    def row(run, key):
        (r,) = [r for r in evals[1] if r[0] == run and r[1] == key]
        return r
    r = row("refiner_v1_s11", "ordinary_k4")
    assert float(r[h.index("wall seconds")]) == pytest.approx(50.0)  # 10 * (4 + 1)
    assert float(r[h.index("peak MiB")]) == pytest.approx(5.0)
    assert float(r[h.index("wall s/tile")]) == pytest.approx(10.0)  # 50 s / 5 tiles
    # staff median of seconds_with_trace_transfer: [0.05, 0.14, 0.06] -> 0.06 (the mean would be 0.0833)
    assert float(r[h.index("median s/tile (staff)")]) == pytest.approx(0.06)
    k0 = row("refiner_v1_s11", "ordinary_k0")
    assert float(k0[h.index("median s/tile (staff)")]) == pytest.approx(0.02)
    assert row("refiner_v1_s12", "ordinary_k4")[h.index("median s/tile (staff)")] == rt.NA
    sr = row("refiner_v1_s11", "stress_k4")
    assert float(sr[h.index("wall s/tile")]) == pytest.approx(0.7)  # 7 s / 10 stress tiles
    assert sr[h.index("median s/tile (staff)")] == rt.NA  # no pred_stress_k4/run.json in the fixture
    assert notes == ["staff note: no warmup"]


def test_trained_k_variants(tmp_path):
    make_run(tmp_path, "refiner_v1_s11")
    make_run(tmp_path, "refiner_v1_untied_s11", step_weights=(0.2, 0.2, 0.1, 0.5), p_k6=0.0)
    make_run(tmp_path, "refiner_v1_k1_s11", step_weights=(1.0,), p_k6=0.0)
    assert rt.trained_k(tmp_path, "refiner_v1_s11") == "4 (6 w.p. 0.1)"
    assert rt.trained_k(tmp_path, "refiner_v1_untied_s11") == "4"
    assert rt.trained_k(tmp_path, "refiner_v1_k1_s11") == "1"
    assert rt.trained_k(tmp_path, "refiner_v1_nofb_s11") == rt.NA


def test_sign_line_from_result_variants(analysis_files, tmp_path):
    runs, res = analysis_files
    line = rt.sign_line(runs)
    (a1, v1), (a2, v2) = res["wr"]["variants"].items()
    assert f"arm1 = {a1} ({v1})" in line and f"arm2 = {a2} ({v2})" in line
    assert "D_* = arm1 gain - arm2 gain" in line
    assert rt.NA in rt.sign_line(tmp_path)


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def test_ci_columns_follow_producer_keys_and_undefined_note(tmp_path):
    """Hand-set lo != hi in each producer layout: lo/hi land in their own columns, None CI is flagged."""
    an = tmp_path / rt.ANALYSIS_DIR
    cell_ok = {"point": 0.5, "lo": 0.1, "hi": 0.9, "n_tiles": 3, "n_undefined": 0}
    cell_undef = {"point": 0.5, "lo": None, "hi": None, "n_tiles": 3, "n_undefined": 7}
    _write_json(an / "e2_stress_regions.json", {"contrasts": {"ok": cell_ok, "undef": cell_undef}})
    _write_json(tmp_path / "e1_width_recall" / "result.json", {
        "variants": {"main": "looped", "avgpool": "avgpool"},
        "contrasts": {"all/s11/ok": cell_ok, "all/s11/undef": cell_undef}, "summary": {}})
    _write_json(an / "e3_cap16_multistep.json", {
        "name": "n", "metric": "quality", "point": 0.5, "ci95": [0.1, 0.9], "n_tiles": 3, "significant": True,
        "n_undefined": 0, "terms": [{"sign": 1, "dir": "/x/A/eval_dev", "k": 4}]})
    _write_json(an / "e3_interaction.json", {
        "name": "i", "metric": "quality", "point": 0.5, "ci95": None, "n_tiles": 3, "significant": None,
        "n_undefined": 7, "terms": [{"sign": -1, "dir": "/x/B/eval_dev", "k": 1}]})
    _write_json(an / "main_vs_controls_bootstrap.json", {
        "n_tiles": 3, "A4_minus_A0": {"point": 0.5, "ci95": [0.1, 0.9]},
        "comparisons": [{"point": 0.5, "ci95": [0.1, 0.9], "k_main": 4, "k_other": 1,
                         "other_eval_dir": "/x/O/eval_dev", "same_ablation": True}]})
    h, rows = rt.analysis_table(tmp_path)
    lo, hi, note = h.index("ci95_lo"), h.index("ci95_hi"), h.index("note")
    by = {(r[0].rsplit("/", 1)[-1], r[1]): r for r in rows}
    for key in (("e2_stress_regions.json", "ok"), ("result.json", "all/s11/ok"),
                ("e3_cap16_multistep.json", "n [quality]"),
                ("main_vs_controls_bootstrap.json", "A4_minus_A0"),
                ("main_vs_controls_bootstrap.json", "A4(main) - A1(other)")):
        assert (by[key][lo], by[key][hi]) == ("0.1000", "0.9000"), key
        assert "CI undefined" not in by[key][note]
    for key in (("e2_stress_regions.json", "undef"), ("result.json", "all/s11/undef"),
                ("e3_interaction.json", "i [quality]")):
        assert (by[key][lo], by[key][hi]) == (rt.NA, rt.NA) and "CI undefined" in by[key][note], key
    # a summary row has no CI by design and must not claim one is undefined
    _write_json(tmp_path / "e1_width_recall" / "result.json", {
        "variants": {"main": "looped", "avgpool": "avgpool"}, "contrasts": {},
        "summary": {"all/x": {"mean_of_seeds": 0.2, "n_seeds": 3}}})
    (srow,) = [r for r in rt.analysis_table(tmp_path)[1] if r[1] == "summary all/x"]
    assert "CI undefined" not in srow[note] and "n_seeds=3" in srow[note]


def test_e3_interaction_terms_and_signs(analysis_files):
    runs, res = analysis_files
    h, rows = rt.analysis_table(runs)
    (r,) = [r for r in rows if r[0].endswith("e3_interaction.json")]
    assert r[1] == "e3_interaction [quality]"
    assert float(r[h.index("point")]) == pytest.approx(res["e3"]["point"], abs=5e-5)
    assert res["e3"]["point"] > 0.1  # liveness
    # terms as in analysis.qsub: +cap16k4:K4 -B:K1 -main:K4 +A:K1, rendered with their signs
    assert r[h.index("note")].startswith("+cap:K4 -capb:K1 -main:K4 +a:K1;")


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


def strata_json(ks, ks_a=None, head="b" * 40, dirty=False):
    cells = [("urban", True, 3), ("urban", False, 4), ("rural", True, 5), ("rural", False, 6)]
    a = lambda base: {str(k): base + 0.01 * k for k in (ks_a or ks)}  # noqa: E731
    return {"git_head": head, "git_dirty": dirty, "checkpoint_sha256": "fedcba9876543210" * 4,
            "ks": list(ks), "overall": {"n": 18, "A": a(0.5), "counts": {}},
            "strata": [{"domain": d, "empty_first_guess": e, "n": n, "A": a(0.1 * n), "counts": {}}
                       for d, e, n in cells],
            "empty_first_guess": {"t0": True}}


def test_strata_table(tmp_path):
    make_run(tmp_path, "refiner_v1_k1_s11")
    p = tmp_path / "refiner_v1_k1_s11" / "eval_dev" / "strata.json"
    p.write_text(json.dumps(strata_json((0, 1, 2, 4, 6, 8))))
    make_run(tmp_path, "refiner_v1_untied_s11")
    st = strata_json((0, 1, 2, 4))
    st["strata"][1]["A"] = {k: None for k in st["strata"][1]["A"]}  # an empty stratum
    (tmp_path / "refiner_v1_untied_s11" / "eval_dev" / "strata.json").write_text(json.dumps(st))
    make_run(tmp_path, "refiner_v1_s11")  # no strata.json
    h, rows = rt.strata_table(tmp_path)
    mine = [r for r in rows if r[0] == "refiner_v1_k1_s11"]
    assert [(r[1], r[2], r[3]) for r in mine] == [
        ("overall", "all", "18"), ("urban", "True", "3"), ("urban", "False", "4"),
        ("rural", "True", "5"), ("rural", "False", "6")]
    assert float(mine[3][h.index("A@K6")]) == pytest.approx(0.5 + 0.06, abs=5e-5)
    assert mine[0][h.index("git_head")] == "b" * 7 and mine[0][h.index("git_dirty")] == "False"
    assert mine[0][h.index("checkpoint_sha256")] == "fedcba987654"
    assert mine[0][h.index("artifact")] == str(p)
    un = [r for r in rows if r[0] == "refiner_v1_untied_s11"]
    assert un[0][h.index("A@K6")] == rt.NA and un[0][h.index("A@K8")] == rt.NA
    assert un[2][h.index("A@K0")] == rt.NA and un[1][h.index("A@K0")] != rt.NA
    (miss,) = [r for r in rows if r[0] == "refiner_v1_s11"]
    assert rt.NA in miss and "artifact missing" in miss and miss[h.index("artifact")].endswith("strata.json")
    assert {r[0] for r in rows} == {n for n, _ in rt.RUNS}


def test_strata_table_unreadable_is_error(tmp_path):
    make_run(tmp_path, "refiner_v1_s11")
    (tmp_path / "refiner_v1_s11" / "eval_dev" / "strata.json").write_text("{nope")
    h, rows = rt.strata_table(tmp_path)
    (r,) = [r for r in rows if r[0] == "refiner_v1_s11"]
    assert any(str(c).startswith("error:") for c in r)


def test_doc_has_strata_section_with_definition(tmp_path):
    make_run(tmp_path / "runs", "refiner_v1_s11")
    doc = tmp_path / "o.md"
    rt.main(["--runs", str(tmp_path / "runs"), "--doc", str(doc)])
    text = doc.read_text()
    assert "## 3b. Strata" in text and "scripts/strata.py" in text
    assert text.index("## 3. By domain") < text.index("## 3b. Strata") < text.index("## 4. Staff ablations")


# ---- T3: seed swap, no bare significance flag, H0' row, blur rows, NA for a missing bootstrap key ----
SWAP_DIR = "analysis_2026-10-25"
ONE_RUN = "CI excludes 0 (one training run per arm)"


def _pb(a40, a41, cmp_pt, ci=0.01, ci41=None):
    """main_vs_controls_bootstrap layout: top-level A4_minus_A0/A4_minus_A1 plus one control comparison."""
    j = lambda p: {"point": p, "ci95": [p - ci, p + ci]}  # noqa: E731
    j1 = lambda p: {"point": p, "ci95": [p - (ci41 or ci), p + (ci41 or ci)]}  # noqa: E731
    return {"n_tiles": 9, "A4_minus_A0": j(a40), "A4_minus_A1": j1(a41),
            "comparisons": [{**j(cmp_pt), "k_main": 4, "k_other": 1, "same_ablation": True,
                             "other_eval_dir": "/x/refiner_v1_capb_s11/eval_dev"}]}


def _e3(p, ci=0.002):
    return {"name": "e3_interaction", "metric": "quality", "point": p, "ci95": [p - ci, p + ci],
            "n_tiles": 9, "significant": True, "n_undefined": 0, "terms": []}


def _e2(pt, lo, hi):
    c = {"point": pt, "lo": lo, "hi": hi, "n_tiles": 56, "n_undefined": 0}
    return {"contrasts": {f"main/{fam}/{stat}_K4_minus_{k}": c
                          for fam in ("occlusion", "shadow") for stat in ("box_iou_gain", "locality_did")
                          for k in ("K0", "K1")}
                          | {f"main_K4_minus_K0__vs__{o}/{fam}/box_iou": c
                             for o in ("A_K1_minus_K0", "2c_K4_minus_K0") for fam in ("occlusion", "shadow")}}


def _seed_files(runs, seeds):
    """seeds: {seed: (pb, e3, e2)}; s11 under the 10-24 dir, s12/s13 under the 10-25 dir with _sNN."""
    for sd, (pb, e3, e2) in seeds.items():
        d, suf = (rt.ANALYSIS_DIR, "") if sd == 11 else (SWAP_DIR, f"_s{sd}")
        _write_json(runs / d / f"main_vs_controls_bootstrap{suf}.json", pb)
        _write_json(runs / d / f"e3_interaction{suf}.json", e3)
        _write_json(runs / d / f"e2_stress_regions{suf}.json", e2)


def _row(table, name):
    (r,) = [r for r in table[1] if r[0] == name]
    return dict(zip(table[0], r, strict=True))


def test_seed_swap_table_counts_sign_and_ci_across_seeds(tmp_path):
    # A4-A0: positive and CI excludes 0 on all three; A4-A1: s11 -0.004 (excl.), s12 flips, s13 CI spans 0;
    # E3 points are the reviewers' -0.0079 / -0.0041 / -0.0018 with a CI that excludes 0 only for s11, s12
    _seed_files(tmp_path, {11: (_pb(0.034, -0.004, -0.001, ci41=0.001), _e3(-0.0079), _e2(0.1, 0.05, 0.14)),
                           12: (_pb(0.030, 0.003, 0.002), _e3(-0.0041), _e2(0.09, -0.01, 0.2)),
                           13: (_pb(0.020, -0.0015, -0.002, ci=0.01), _e3(-0.0018, ci=0.0025),
                                _e2(-0.05, -0.09, -0.01))})
    t = rt.seed_swap_table(tmp_path)
    assert t[0][:7] == ["contrast", "s11 point", "s11 CI95", "s12 point", "s12 CI95", "s13 point", "s13 CI95"]
    r = _row(t, "A4_minus_A0")
    assert float(r["s12 point"]) == pytest.approx(0.030) and r["s13 CI95"] == "[0.0100, 0.0300]"
    assert r["sign holds on k/3 main seeds"] == "3/3" and r["CI excludes 0 on k/3"] == "3/3"
    r = _row(t, "A4_minus_A1")
    assert r["sign holds on k/3 main seeds"] == "2/3"  # s12 flipped (reference = s11's sign)
    assert r["CI excludes 0 on k/3"] == "1/3"  # s11 only: the s12 and s13 CIs span 0
    r = _row(t, "e3_interaction [quality]")
    assert [r[f"s{s} point"] for s in (11, 12, 13)] == ["-0.0079", "-0.0041", "-0.0018"]
    assert r["sign holds on k/3 main seeds"] == "3/3" and r["CI excludes 0 on k/3"] == "2/3"  # s13 spans 0
    (c,) = [r for r in t[1] if r[0].startswith("A4(main) - A1(other: ")]
    assert "refiner_v1_capb_s11" in c[0]  # control named from other_eval_dir


def test_seed_swap_missing_artifacts_are_not_available(tmp_path):
    _seed_files(tmp_path, {11: (_pb(0.034, -0.004, -0.001), _e3(-0.0079), _e2(0.1, 0.05, 0.14))})
    (tmp_path / SWAP_DIR / "e3_interaction_s13.json").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / SWAP_DIR / "e3_interaction_s13.json").write_text("{bad")
    t = rt.seed_swap_table(tmp_path)
    r = _row(t, "A4_minus_A0")
    assert r["s11 point"] != rt.NA  # liveness
    assert r["s12 point"] == rt.NA and r["s13 point"] == rt.NA and r["s12 CI95"] == rt.NA
    assert r["sign holds on k/3 main seeds"] == "1/3" and r["CI excludes 0 on k/3"] == "1/3"
    assert "s12: artifact missing" in r["seed artifacts"]
    assert _row(t, "e3_interaction [quality]")["seed artifacts"].count("error") == 1  # s13 unreadable
    # none of the files exist at all: the contrasts are still listed, as not available
    t0 = rt.seed_swap_table(tmp_path / "nowhere")
    assert t0[1] and all(r[1] == rt.NA for r in t0[1])


def test_e2_seed_table_k_of_3(tmp_path):
    _seed_files(tmp_path, {11: (_pb(1, 1, 1), _e3(1), _e2(0.1, 0.05, 0.14)),
                           12: (_pb(1, 1, 1), _e3(1), _e2(0.09, -0.01, 0.2)),
                           13: (_pb(1, 1, 1), _e3(1), _e2(-0.05, -0.09, -0.01))})
    t = rt.e2_seed_table(tmp_path)
    r = _row(t, "main/occlusion/box_iou_gain_K4_minus_K0")
    assert r["s12 CI95"] == "[-0.0100, 0.2000]"
    assert r["sign holds on k/3 main seeds"] == "2/3" and r["CI excludes 0 on k/3"] == "2/3"
    assert len(t[1]) == 12  # occlusion + shadow x (box_iou_gain, locality_did) x (K4-K0, K4-K1) + vs A, 2c
    assert _row(t, "main_K4_minus_K0__vs__A_K1_minus_K0/occlusion/box_iou")["CI excludes 0 on k/3"] == "2/3"
    assert _row(t, "main/shadow/locality_did_K4_minus_K1")["s11 point"] == "0.1000"


def test_no_bare_significant_flag_and_single_run_note(tmp_path):
    an = tmp_path / rt.ANALYSIS_DIR
    for sig, text in ((True, ONE_RUN), (False, "CI includes 0 (one training run per arm)")):
        _write_json(an / "e3_interaction.json", {**_e3(0.5), "significant": sig})
        (r,) = [r for r in rt.analysis_table(tmp_path)[1] if r[0].endswith("e3_interaction.json")]
        assert text in r[-1] and "significant=" not in r[-1]
    _write_json(an / "e3_interaction.json", {**_e3(0.5), "ci95": None, "significant": None})
    (r,) = [r for r in rt.analysis_table(tmp_path)[1] if r[0].endswith("e3_interaction.json")]
    assert "CI excludes 0" not in r[-1] and "CI undefined" in r[-1]  # unknown stays unknown
    doc = tmp_path / "o.md"
    make_run(tmp_path / "r", "refiner_v1_s11")
    rt.main(["--runs", str(tmp_path / "r"), "--doc", str(doc)])
    assert ("Tile-bootstrap CIs are conditional on one training run per arm; see the seed-swap section."
            in doc.read_text())


def test_bootstrap_rows_missing_key_is_na_row_not_skipped(tmp_path):
    rows = rt.bootstrap_rows("p.json", {"n_tiles": 3, "A4_minus_A0": {"point": 0.5, "ci95": [0.1, 0.9]},
                                        "comparisons": []})
    by = {r[1]: r for r in rows}
    assert by["A4_minus_A0"][2] == "0.5000"  # liveness
    assert by["A4_minus_A1"][2:5] == [rt.NA] * 3 and "missing" in by["A4_minus_A1"][-1]


def _h0_run(root, with_mix=True):
    ov = lambda q: {"road_iou": q + 0.1, "cldice": q + 0.2, "boundary_iou": q / 10,  # noqa: E731
                    "skeleton_precision": q + 0.3, "skeleton_recall": q + 0.4, "quality": q}
    m = {"dev_h0": {"overall": ov(0.4646)}}
    if with_mix:
        m["dev_h0_mix"] = {"overall": ov(0.4798)}
    _write_json(root / "h0_v1_dinov2_b14_896" / "run.json", {"metrics": m})


def test_baseline_table_h0_and_h0_prime(tmp_path):
    _h0_run(tmp_path)
    h, rows = rt.baseline_table(tmp_path)
    by = {r[0]: dict(zip(h, r, strict=True)) for r in rows}
    p = next(k for k in by if k.startswith("H0′"))
    assert ("head retrained with refiner loss; cached-feature path, not scored through the staff evaluator"
            in p)
    assert by[p]["quality"] == "0.4798" and by[p]["skeleton_recall"] == "0.8798"
    h0 = next(k for k in by if k.startswith("H0 ") or k == "H0")
    assert by[h0]["quality"] == "0.4646" and by[h0]["road_iou"] == "0.5646"
    assert "run.json" in by[p]["artifact"]
    # no artifact: both rows stay, as not available
    _, rows = rt.baseline_table(tmp_path / "nowhere")
    assert len(rows) == 2 and all(r[1] == rt.NA for r in rows)
    _h0_run(tmp_path / "b", with_mix=False)
    _, rows = rt.baseline_table(tmp_path / "b")
    assert sorted(r[1] != rt.NA for r in rows) == [False, True]


def _blur(iou, n=370):
    return {"n_tiles": n, "iou": iou, "cldice": iou + 0.1}


def test_blur_table_point_estimates(tmp_path):
    m = {}
    vals = {"main": (0.50, 0.56, 0.52, 0.55), "A": (0.50, 0.40, 0.52, 0.45)}
    for model, (sk0, sk, ck0, ck) in vals.items():
        kk = 4 if model == "main" else 1
        for cond, k0, kv in (("stress", sk0, sk), ("clean", ck0, ck)):
            m[f"{model}/{cond}/K0/blur/tile/all"] = _blur(k0)
            m[f"{model}/{cond}/K{kk}/blur/tile/all"] = _blur(kv)
    _write_json(tmp_path / rt.ANALYSIS_DIR / "e2_stress_regions.json",
                {"control_ks": {"main": 4, "A": 1}, "metrics": m})
    t = rt.blur_table(tmp_path)
    r = _row(t, "main")
    assert r["K"] == "4" and r["stress IoU K0"] == "0.5000" and r["stress IoU K"] == "0.5600"
    assert r["stress K-K0"] == "+0.0600" and r["clean K-K0"] == "+0.0300"
    assert r["diff of diffs (stress - clean)"] == "+0.0300" and r["n_tiles"] == "370"
    a = _row(t, "A")
    assert a["K"] == "1" and a["stress K-K0"] == "-0.1000"
    assert a["diff of diffs (stress - clean)"] == "-0.0300"
    assert "point estimates, no CI" in "\n".join(rt.BLUR_NOTE.splitlines())
    assert rt.NA in rt.blur_table(tmp_path / "nowhere")[1][0]


def test_doc_has_new_sections(tmp_path):
    make_run(tmp_path / "runs", "refiner_v1_s11")
    doc = tmp_path / "o.md"
    rt.main(["--runs", str(tmp_path / "runs"), "--doc", str(doc)])
    text = doc.read_text()
    for s in ("## 1b. Baselines", "## 5b. Seed swap", "## 5c. E2 blur"):
        assert s in text
    assert text.index("## 5. Analysis") < text.index("## 5b. Seed swap") < text.index("## 6. Parameters")


def _pin_block(q, holes=7, hist=None):
    def m(x):
        return {"quality": x, "road_iou": x + 0.01, "cldice": x + 0.02, "boundary_iou": x / 10,
                "skeleton_precision": x + 0.03}
    return {"n_tiles": 3, "holes_le16": holes,
            "hole_px_hist16": hist or [[0] * 16 for _ in range(16)],
            "raw": m(q), "fill16": m(q + 0.05), "fill256": m(q + 0.06)}


def _pin_file(runs, names=("s11", "avgpool_s11")):
    hist = [[0] * 16 for _ in range(16)]
    hist[4][4], hist[11][10], hist[0][0] = 30, 60, 10  # 90 of 100 px in the {4,5,10,11}^2 cells
    out = {}
    for i, n in enumerate(names):
        ks = {}
        for k, q in ((1, 0.30 + i * 0.1), (4, 0.50 + i * 0.1)):
            blk = _pin_block(q, hist=hist)
            ks[str(k)] = {"overall": blk, "urban": blk, "rural": blk,
                          "report_check": {"status": "ok", "abs_diff": 0.0}}
        out[n] = {"K": ks}
    _write_json(runs / SWAP_DIR / "pinholes.json",
                {"hole_def": "bg 4-conn component not on the border", "n_tiles": 3, "runs": out})


def test_pinhole_table_rows_and_delta(tmp_path):
    _pin_file(tmp_path)
    t = rt.pinhole_tables(tmp_path)
    r = _row(t["main"], "s11 K4")
    assert r["holes<=16 px"] == "7" and r["raw quality"] == "0.5000" and r["fill16 quality"] == "0.5500"
    assert r["fill256 quality"] == "0.5600" and r["raw cldice"] == "0.5200" and r["check"] == "ok"
    assert r["fill16 skeleton_precision"] == "0.5800"
    d = _row(t["delta"], "s11")
    assert d["raw d quality"] == "+0.2000" and d["fill16 d quality"] == "+0.2000"
    assert d["raw d boundary_iou"] == "+0.0200"
    assert _row(t["delta"], "avgpool_s11")["raw d road_iou"] == "+0.2000"
    assert _row(t["delta"], "s12")["raw d quality"] == rt.NA  # run absent from the file
    c = _row(t["offsets"], "s11 K4")
    assert c["hole px"] == "100" and c["in {4,5,10,11}^2"] == "90" and c["share"] == "0.9000"
    assert "bg 4-conn" in t["hole_def"]


def test_pinhole_table_missing_file_is_na_row(tmp_path):
    t = rt.pinhole_tables(tmp_path)
    assert t["main"][1][0][0] == rt.NA and rt.NA in t["delta"][1][0] and rt.NA in t["offsets"][1][0]
    assert rt.NA in t["hole_def"]


def test_doc_has_pinhole_section(tmp_path):
    make_run(tmp_path / "runs", "refiner_v1_s11")
    _pin_file(tmp_path / "runs")
    doc = tmp_path / "o.md"
    rt.main(["--runs", str(tmp_path / "runs"), "--doc", str(doc)])
    text = doc.read_text()
    assert "## 5d. Pinhole artefact (raw vs hole-filled masks)" in text
    assert text.index("## 5c. E2 blur") < text.index("## 5d. Pinhole") < text.index("## 6. Parameters")
    assert "fill16 = interior background components" in text
