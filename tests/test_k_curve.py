"""scripts/k_curve.py on synthetic run dirs (tmp_path)."""
import json

import pytest

from scripts import k_curve


def make_run(root, name, qs, seconds_per_tile=None, n_img=4, metric_scale=1.0):
    """runs/<name>/eval_dev/{report.json, eval_k{K}.json}: quality qs[K], other metrics scaled from it."""
    ev = root / name / "eval_dev"
    ev.mkdir(parents=True)
    ordinary = {str(k): {"overall": {"quality": q, "road_iou": q * metric_scale, "cldice": q + 0.1,
                                     "boundary_iou": q / 10}} for k, q in qs.items()}
    runs = {f"ordinary_k{k}": {"seconds": (seconds_per_tile or {}).get(k, 1.0) * n_img, "peak_cuda_bytes": 1}
            for k in qs}
    (ev / "report.json").write_text(json.dumps({"ordinary": ordinary, "runs": runs}))
    for k in qs:
        (ev / f"eval_k{k}.json").write_text(json.dumps({"number_of_images": n_img}))


@pytest.fixture
def runs(tmp_path):
    for sd, off in ((11, 0.0), (12, 0.1), (13, 0.2)):
        make_run(tmp_path, f"refiner_v1_s{sd}", {0: 0.2 + off, 1: 0.3 + off, 4: 0.5 + off},
                 seconds_per_tile={0: 2.0, 1: 3.0, 4: 6.0})
    make_run(tmp_path, "refiner_v1_avgpool_s11", {0: 0.1, 1: 0.2, 4: 0.3})
    make_run(tmp_path, "refiner_v1_avgpool_s12", {0: 0.3, 1: 0.4})  # no K4 for this seed
    make_run(tmp_path, "refiner_v1_k1_s11", {0: 0.2, 1: 0.35})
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
    assert cl == {0: pytest.approx(0.3), 1: pytest.approx(0.45)}
    assert k_curve.values(runs, "refiner_v1_k1_s11", "boundary_iou")[1] == pytest.approx(0.035)


def test_seconds_per_tile(runs):
    assert k_curve.seconds_per_tile(runs, "refiner_v1_s11") == {0: 2.0, 1: 3.0, 4: 6.0}


def test_figures_written_and_plotted_values(runs, tmp_path):
    out = tmp_path / "figs"
    fig = k_curve.main(["--runs", str(runs), "--out-dir", str(out)])
    for f in ("k_curve.png", "k_curve.pdf", "k_time.png"):
        assert (out / f).stat().st_size > 1000
    assert (out / "k_curve.png").read_bytes()[:4] == b"\x89PNG"
    ax = fig.axes[0]  # quality panel
    assert ax.get_ylabel() == "quality A" and ax.get_xlabel() == "K (refinement steps)"
    lines = {ln.get_label(): ln for ln in ax.get_lines()}
    main = lines["main (mean of s11-13)"]
    assert list(main.get_xdata()) == [0, 1, 4]
    assert list(main.get_ydata()) == pytest.approx([0.3, 0.4, 0.6])
    assert list(lines["A (s11)"].get_ydata()) == pytest.approx([0.2, 0.35])
    assert "2c (s11)" not in lines  # a run with no artifact is left out of the plot, not drawn empty
    assert len(ax.collections) == 2  # one min-max band for main, one for avgpool
    assert [a.get_ylabel() for a in fig.axes] == ["quality A", "road_iou", "cldice", "boundary_iou"]
    assert ax.get_legend() is not None


def test_no_data_at_all_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="no main"):
        k_curve.main(["--runs", str(tmp_path), "--out-dir", str(tmp_path / "f")])
