"""scripts/k_curve.py on synthetic run dirs (tmp_path)."""
import json

import pytest

from scripts import k_curve


def make_run(root, name, qs, median_s=None, step_weights=(0.2, 0.2, 0.1, 0.5), p_k6=0.1):
    """runs/<name>/{run.json, eval_dev/report.json, eval_dev/pred_k{K}/run.json}: quality qs[K], other
    metrics derived from it; per-image staff seconds are median_s[K] x (1, 1, 5): median differs from mean."""
    ev = root / name / "eval_dev"
    ev.mkdir(parents=True)
    ordinary = {str(k): {"overall": {"quality": q, "road_iou": q + 0.05, "cldice": q + 0.1,
                                     "boundary_iou": q / 10}} for k, q in qs.items()}
    runs = {f"ordinary_k{k}": {"seconds": 100.0, "peak_cuda_bytes": 1} for k in qs}
    (ev / "report.json").write_text(json.dumps({"ordinary": ordinary, "runs": runs}))
    (root / name / "run.json").write_text(json.dumps({"config": {"step_weights": list(step_weights),
                                                                  "p_k6": p_k6}}))
    for k in qs:
        (ev / f"pred_k{k}").mkdir()
        m = (median_s or {}).get(k, 1.0)
        (ev / f"pred_k{k}" / "run.json").write_text(json.dumps({
            "timing_note": "staff note", "images": [{"seconds_with_trace_transfer": v}
                                                    for v in (m, m, 5 * m)]}))


@pytest.fixture
def runs(tmp_path):
    for sd, off in ((11, 0.0), (12, 0.1), (13, 0.2)):
        make_run(tmp_path, f"refiner_v1_s{sd}", {0: 0.2 + off, 1: 0.3 + off, 4: 0.5 + off},
                 median_s={0: 2.0, 1: 3.0, 4: 6.0})
    make_run(tmp_path, "refiner_v1_avgpool_s11", {0: 0.1, 1: 0.2, 4: 0.3})
    make_run(tmp_path, "refiner_v1_avgpool_s12", {0: 0.3, 1: 0.4})  # no K4 for this seed
    # real A: trained at K=1, evaluated K0..K8 (collapsing past K1)
    make_run(tmp_path, "refiner_v1_k1_s11", {0: 0.2, 1: 0.35, 2: 0.2, 4: 0.1, 6: 0.1, 8: 0.1},
             step_weights=(1.0,), p_k6=0.0)
    return tmp_path


def test_band_is_mean_min_max_over_seeds(runs):
    b = k_curve.band(runs, k_curve.ARMS["main"], "quality")
    assert b[4]["mean"] == pytest.approx((0.5 + 0.6 + 0.7) / 3)
    assert (b[4]["lo"], b[4]["hi"], b[4]["n"]) == (0.5, pytest.approx(0.7), 3)
    assert b[0]["mean"] == pytest.approx(0.3)
    # avgpool K4 exists for one seed only: n is stated, not padded
    a = k_curve.band(runs, k_curve.ARMS["avgpool"], "quality")
    assert a[4]["n"] == 1 and a[4]["mean"] == pytest.approx(0.3) and a[0]["n"] == 2
    assert a[0]["mean"] == pytest.approx(0.2)


def test_missing_run_gives_empty_series_not_error(runs):
    assert k_curve.band(runs, ("refiner_v1_nope",), "quality") == {}
    assert k_curve.values(runs, "refiner_v1_nofb_s11", "cldice") == {}


def test_other_metrics_read_from_report(runs):
    cl = k_curve.values(runs, "refiner_v1_k1_s11", "cldice")
    assert list(cl) == [0, 1, 2, 4, 6, 8]
    assert cl[0] == pytest.approx(0.3) and cl[1] == pytest.approx(0.45)
    assert k_curve.values(runs, "refiner_v1_k1_s11", "boundary_iou")[1] == pytest.approx(0.035)


def test_seconds_per_tile(runs):
    # staff median over tiles of [m, m, 5m] is m (the mean would be 7m/3)
    assert k_curve.seconds_per_tile(runs, "refiner_v1_s11") == {0: 2.0, 1: 3.0, 4: 6.0}
    for k in (0, 1, 4):  # a pred run.json without the field gives no point, not a wall-time fallback
        (runs / "refiner_v1_s12" / "eval_dev" / f"pred_k{k}" / "run.json").write_text("{}")
    assert k_curve.seconds_per_tile(runs, "refiner_v1_s12") == {}


def test_figures_written_and_plotted_values(runs, tmp_path):
    out = tmp_path / "figs"
    fig = k_curve.main(["--runs", str(runs), "--out-dir", str(out)])
    for f in ("k_curve.png", "k_curve.pdf", "k_curve_zoom.png", "k_time.png"):
        assert (out / f).stat().st_size > 1000
    assert (out / "k_curve.png").read_bytes()[:4] == b"\x89PNG"
    ax = fig.axes[0]  # quality panel
    assert ax.get_ylabel() == "quality A" and ax.get_xlabel() == "K (refinement steps)"
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    main = lines["main (mean of s11-13)"]
    assert list(main.get_xdata()) == [0, 1, 4]
    assert list(main.get_ydata()) == pytest.approx([0.3, 0.4, 0.6])
    a_line = lines["A (s11), trained K=1"]  # label derived from the run's training config
    assert list(a_line.get_xdata()) == [0, 1, 2, 4, 6, 8]
    assert list(a_line.get_ydata()) == pytest.approx([0.2, 0.35, 0.2, 0.1, 0.1, 0.1])
    # band = min/max over seeds: the main polygon spans 0.2 (K0 low) .. 0.7 (K4 high), K4 edge 0.5 .. 0.7
    verts = ax.collections[0].get_paths()[0].vertices
    assert verts[:, 1].min() == pytest.approx(0.2) and verts[:, 1].max() == pytest.approx(0.7)
    at4 = verts[verts[:, 0] == 4][:, 1]
    assert at4.min() == pytest.approx(0.5) and at4.max() == pytest.approx(0.7)
    assert "2c no feedback (s11)" not in lines  # no artifact: left out of the plot, not drawn empty
    assert len(ax.collections) == 2  # one min-max band for main, one for avgpool
    assert [a.get_ylabel() for a in fig.axes] == ["quality A", "road_iou", "cldice", "boundary_iou"]
    assert ax.get_legend() is not None


def test_no_data_at_all_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no main"):
        k_curve.main(["--runs", str(tmp_path), "--out-dir", str(tmp_path / "f")])


def test_zoom_has_no_controls_and_time_plots_median(runs):
    fig, _ = k_curve.plot_curves(runs, zoom=True)
    labels = {ln.get_label() for ln in fig.axes[0].get_lines()}
    assert labels == {"main (mean of s11-13)", "avgpool (mean of s11-13)"}
    assert len(fig.axes[0].collections) == 2
    tfig = k_curve.plot_time(runs)
    (line,) = tfig.axes[0].get_lines()
    assert list(line.get_ydata()) == pytest.approx([2.0, 3.0, 6.0])  # median, identical across the 3 seeds
    assert "staff note" in tfig.axes[0].get_title() and "median" in tfig.axes[0].get_ylabel()


def test_2c_line_is_labelled_as_the_no_feedback_control():
    assert ("2c no feedback (s11)", "refiner_v1_nofb_s11") in k_curve.LINES
    assert not any(label == "2c (s11)" for label, _ in k_curve.LINES)


def test_quality_time_figure_points_labelled_and_missing_k_named(runs, tmp_path, capsys):
    make_run(runs, "refiner_v1_avgpool_s13", {0: 0.1, 1: 0.2, 4: 0.3}, median_s={0: 1.0, 1: 1.5, 4: 2.5})
    fig, missing = k_curve.plot_quality_time(runs)
    ax = fig.axes[0]
    assert "seconds per tile" in ax.get_xlabel() and ax.get_ylabel() == "quality A"
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    main = lines["main (mean of s11-13)"]
    assert list(main.get_xdata()) == pytest.approx([2.0, 3.0, 6.0])  # x = staff median s/tile
    assert list(main.get_ydata()) == pytest.approx([0.3, 0.4, 0.6])
    assert sorted(t.get_text() for t in ax.texts if t.get_text().startswith("K")) == [
        "K0", "K0", "K1", "K1", "K4", "K4"]  # one K label per point, both arms
    assert len(ax.collections) >= 1  # min-max band
    # avgpool s11 has default 1.0 s for every K and s13 has 1.0/1.5/2.5; K4 exists for those but not s12
    assert "avgpool (mean of s11-13)" in lines
    out = tmp_path / "f"
    k_curve.main(["--runs", str(runs), "--out-dir", str(out)])
    assert (out / "k_quality_time.png").stat().st_size > 1000


def test_quality_time_names_k_missing_from_either_side(tmp_path):
    for sd in (11, 12, 13):
        make_run(tmp_path, f"refiner_v1_s{sd}", {0: 0.2, 1: 0.3, 4: 0.5}, median_s={0: 1.0, 1: 2.0, 4: 3.0})
    make_run(tmp_path, "refiner_v1_avgpool_s11", {0: 0.1, 1: 0.2, 2: 0.25})
    (tmp_path / "refiner_v1_avgpool_s11" / "eval_dev" / "pred_k1" / "run.json").write_text("{}")  # no seconds
    fig, missing = k_curve.plot_quality_time(tmp_path)
    assert ("avgpool", 1, "seconds") in missing  # quality exists at K1, staff seconds do not
    assert ("avgpool", 4, "quality") not in missing  # K4 absent from both sides is not 'missing from one'
    assert ("main", 2, "quality") not in missing
    assert not any(a == "main" for a, _, _ in missing)
    lines = {ln.get_label(): ln for ln in fig.axes[0].get_lines()}
    assert len(lines["avgpool (mean of s11-13)"].get_xdata()) == 2  # K0 and K2 only
