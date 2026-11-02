import numpy as np

from scripts import postproc_sweep as pp


def test_remove_small_components_drops_only_below_t_and_uses_8_connectivity():
    m = np.zeros((8, 8), bool)
    m[0:2, 0:2] = True          # 4 px
    m[4, 4] = m[5, 5] = True    # diagonal pair: one 8-connected component of 2 px
    m[7, 0:6] = True            # 6 px
    out = pp.remove_small_components(m, 5)
    assert out.sum() == 6 and out[7, 0:6].all()
    assert pp.remove_small_components(m, 4)[0:2, 0:2].all()      # size == T is kept
    assert pp.remove_small_components(m, 2)[4, 4]               # 2 px == T is kept
    assert not pp.remove_small_components(m, 3)[4, 4]            # 2 px < 3
    assert (pp.remove_small_components(m, 0) == m).all()


def test_close_disk_fills_gap_and_keeps_border_road():
    m = np.zeros((9, 9), bool)
    m[:, 0:4] = True
    m[:, 5:9] = True            # one-pixel background gap in column 4, touching the border
    c = pp.close_disk(m, 1)
    assert c[1:8, 4].all()      # interior filled; rows 0, 8 stay open (outside = background)
    assert c[:, 0].all() and c[:, 8].all()
    assert (pp.close_disk(m, 0) == m).all()
    assert c.sum() >= m.sum()


def test_close_disk_does_not_erode_road_touching_border():
    m = np.zeros((6, 6), bool)
    m[0:3, 0:3] = True
    assert pp.close_disk(m, 2)[0:3, 0:3].all()


def test_disk_shape():
    assert pp.disk(1).tolist() == [[False, True, False], [True, True, True], [False, True, False]]


def test_apply_setting_raw_is_identity_and_order_close_then_remove():
    m = np.zeros((9, 9), bool)
    m[2:5, 2] = True
    m[2:5, 4] = True            # two 3 px bars one gap apart: closing joins them (r=1) into >= 7 px
    assert (pp.apply_setting(m, 0, 0) == m).all()
    assert pp.apply_setting(m, 6, 0).sum() == 0      # both bars < 6
    assert pp.apply_setting(m, 6, 1).sum() >= 7      # joined first, so it survives


def test_worst_ids_lowest_first_ties_by_id():
    assert pp.worst_ids({"b": 0.5, "a": 0.5, "c": 0.1, "d": 0.9}, 3) == ["c", "a", "b"]


def test_error_overlay_colours():
    labels = np.array([[3, 3, 1, 0]])
    mask = np.array([[True, False, True, True]])
    o = pp.error_overlay(mask, labels)
    assert tuple(o[0, 0]) == (235, 235, 235) and tuple(o[0, 1]) == (60, 120, 255)
    assert tuple(o[0, 2]) == (220, 40, 40) and tuple(o[0, 3]) == (40, 40, 100)


def test_check_raw_flags_wrong_counts(tmp_path):
    from common import write_json
    zero = {"counts": {f: 0 for f in pp.FIELDS}}
    write_json(tmp_path / "report.json", {"score": 50.0, "ordinary": {k: {"overall": zero} for k in "124"},
                                          "stress_by_k": {"4": {"overall": zero}}})
    sums = {s: {"T0_r0": {"counts": {f: 0 for f in pp.FIELDS}}} for s, *_ in pp.SETS}
    assert pp.check_raw("r", tmp_path, sums, 50.0) == []
    sums["k4"]["T0_r0"]["counts"]["valid"] = 1
    assert len(pp.check_raw("r", tmp_path, sums, 50.0 + 1e-3)) == 2
