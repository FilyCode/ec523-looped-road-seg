import numpy as np
import pytest

from scripts import empty_gates as eg

RULES = {n: fn for n, _k, fn in eg.rules()}


def square(size, y, x, shape=(40, 40)):
    m = np.zeros(shape, bool)
    m[y:y + size, x:x + size] = True
    return m


def test_small_t_drops_components_below_t_only():
    m = square(3, 0, 0) | square(5, 20, 20)          # 9 px and 25 px
    assert RULES["small_T16"](m, None, True).sum() == 25
    assert RULES["small_T64"](m, None, True).sum() == 0


def test_k0gate_empties_tile_only_when_k0_is_empty():
    m = square(5, 10, 10)
    assert not RULES["k0gate"](m, np.zeros_like(m), True).any()
    assert (RULES["k0gate"](m, square(2, 0, 0), True) == m).all()


def test_anchor_keeps_only_components_within_d_of_k0():
    near, far = square(4, 10, 10), square(4, 30, 30)
    k0 = square(2, 10, 6)                             # last column 7; near starts at column 10: 3 px away
    m = near | far
    assert (RULES["anchor_d0"](m, k0, True) == 0).all()
    assert (RULES["anchor_d8"](m, k0, True) == near).all()
    assert (RULES["anchor_d32"](m, k0, True) == m).all()
    assert not RULES["anchor_d32"](m, np.zeros_like(m), True).any()


def test_anchor_d0_keeps_component_overlapping_k0():
    m = square(4, 10, 10)
    assert (RULES["anchor_d0"](m, square(2, 12, 12), True) == m).all()


def test_k0gate_t_touches_only_empty_k0_tiles():
    m = square(40, 0, 0, (100, 100)) | square(10, 60, 60, (100, 100))      # 1600 px and 100 px
    out = RULES["k0gate_T256"](m, np.zeros_like(m), True)
    assert out.sum() == 1600
    assert (RULES["k0gate_T256"](m, square(2, 0, 0, (100, 100)), True) == m).all()


def test_area_clears_tile_below_a_and_keeps_tile_at_a():
    assert not RULES["area_A256"](square(15, 0, 0), None, True).any()        # 225 < 256
    assert RULES["area_A256"](square(16, 0, 0), None, True).sum() == 256     # 256 is kept
    assert not RULES["area_A1024"](square(30, 0, 0, (80, 80)), None, True).any()  # 900 < 1024


def test_oracle_clears_exactly_tiles_without_gt_road():
    m = square(5, 3, 3)
    assert not RULES[eg.ORACLE](m, None, False).any()
    assert (RULES[eg.ORACLE](m, None, True) == m).all()


def test_tp_fp_fn_ignores_pixels_outside_valid():
    labels = np.array([[3, 3, 1, 0]])
    mask = np.array([[True, False, True, True]])
    assert eg.tp_fp_fn(mask, labels) == [1, 1, 1]


def make_tile(domain, gt, k0e, fp, changed=False):
    z = [0] * len(eg.FIELDS)
    rule = {s: [fp] + z[1:] for s, *_ in eg.SETS}
    rule["k4_pixels"], rule["k4_changed"] = [1, fp, 2], changed
    return {"domain": domain, "gt_road": gt, "k0_empty": k0e, "rules": {"raw": rule}}


def test_strata_partition_tiles_and_sum_to_pooled():
    tiles = [make_tile("rural", False, True, 5), make_tile("rural", True, True, 7, True),
             make_tile("urban", True, False, 11), make_tile("urban", False, True, 13, True)]
    d = eg.decompose(tiles, "raw")
    for group, n in (("all", 4), ("urban", 2), ("rural", 2)):
        parts = [d[group][s] for s in eg.STRATA]
        assert d[group]["all"]["n"] == n, "group size"
        assert sum(p["n"] for p in parts) == n, "strata must partition the tiles"
        for key in ("tp", "fp", "fn", "changed"):
            assert sum(p[key] for p in parts) == d[group]["all"][key], f"strata {key} must sum to pooled"
    assert d["all"]["no_gt_road"]["fp"] == 18 and d["all"]["gt_road_empty_k0"]["changed"] == 1
    assert d["urban"]["gt_road_empty_k0"]["n"] == 0 and d["urban"]["gt_road_empty_k0"]["A_k4"] is None


def test_run_result_flags_k0_rules_for_stress_and_oracle():
    names = {n: (k, ) for n, k, _f in eg.rules()}
    assert names["k0gate"] == (True,) and names["anchor_d8"] == (True,) and names["k0gate_T1024"] == (True,)
    assert names["small_T16"] == (False,) and names["area_A256"] == (False,) and names[eg.ORACLE] == (False,)


@pytest.mark.parametrize("d", [0, 8, 32])
def test_anchor_is_monotone_in_d(d):
    m = square(4, 10, 10) | square(4, 30, 30)
    k0 = square(2, 10, 3)
    assert eg.anchor(m, k0, d).sum() <= eg.anchor(m, k0, d + 8).sum()
