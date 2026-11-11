import json

import numpy as np
import pytest
from PIL import Image

from scripts import per_tile_delta as ptd  # noqa: E402  (tests/conftest.py puts REPO on sys.path)
from scripts.paired_bootstrap import tile_counts


def _label(road_rows):
    lab = np.ones((32, 32), np.uint8)          # 1 = valid background
    lab[road_rows, 4:28] = 3                   # road band
    return lab


def _save(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _mask(rows):
    m = np.zeros((32, 32), np.uint8)
    if rows is not None:
        m[rows, 4:28] = 255
    return m


@pytest.fixture
def evalset(tmp_path):
    """3 tiles: urban/0 refiner improves, rural/1 refiner worsens (K0 perfect, K4 empty), rural/2 equal."""
    band = slice(14, 18)
    spec = {"urban/0": ("urban", slice(10, 12), band), "rural/1": ("rural", band, None),
            "rural/2": ("rural", band, band)}
    rows = []
    for tid, (dom, k0, k4) in spec.items():
        lab_path = tmp_path / "labels" / f"{tid}.png"
        _save(lab_path, _label(band))
        _save(tmp_path / "ev" / "pred_k0" / "masks" / f"{tid}.png", _mask(k0))
        _save(tmp_path / "ev" / "pred_k4" / "masks" / f"{tid}.png", _mask(k4))
        rows.append({"id": tid, "domain": dom, "condition": "ordinary", "image": str(lab_path),
                     "label": str(lab_path)})
    (tmp_path / "m.json").write_text(json.dumps(rows))
    return tmp_path


def _write_report(evalset, delta=0.0):
    rows = json.loads((evalset / "m.json").read_text())
    rep = {}
    for k in (0, 4):
        c = tile_counts(evalset / "ev", rows, k)
        by = {"overall": c.sum(axis=0)}
        for dom in ("urban", "rural"):
            by[dom] = c[[r["domain"] == dom for r in rows]].sum(axis=0)
        rep[str(k)] = {"overall": {"quality": ptd.quality(by.pop("overall")) + delta},
                       "by_domain": {d: {"quality": ptd.quality(v) + delta} for d, v in by.items()}}
    (evalset / "ev" / "report.json").write_text(json.dumps({"ordinary": rep}))


def test_per_tile_deltas_and_domain_blocks(evalset):
    _write_report(evalset)
    res = ptd.run(evalset / "ev", evalset / "m.json", 0, 4, workers=1)
    t = {x["id"]: x for x in res["tiles"]}
    assert t["urban/0"]["delta"] > 0                      # K4 is the perfect band
    assert t["rural/1"]["delta"] < 0                      # K0 perfect, K4 empty
    assert t["rural/2"]["delta"] == 0
    assert t["rural/1"]["gt_road_px"] == 4 * 24
    assert [t[i]["first_guess_empty"] for i in ("urban/0", "rural/1", "rural/2")] == [False, False, False]
    rural = res["blocks"]["rural"]
    assert (rural["n"], rural["n_worse"], rural["n_better"], rural["n_equal"]) == (2, 1, 0, 1)
    assert res["blocks"]["urban"]["n_better"] == 1
    assert rural["worst20"][0]["id"] == "rural/1"
    assert set(res["report_check"]) == {f"{d}_K{k}" for d in ("overall", "urban", "rural") for k in (0, 4)}
    assert all(v["abs_diff"] <= ptd.REPORT_TOL for v in res["report_check"].values())


def test_pooled_a_mismatch_with_report_is_raised(evalset):
    _write_report(evalset, delta=0.01)
    with pytest.raises(AssertionError, match="pooled A"):
        ptd.run(evalset / "ev", evalset / "m.json", 0, 4, workers=1)


def test_delta_stats_empty_and_quartiles():
    assert ptd.delta_stats([])["median"] is None
    s = ptd.delta_stats([-0.2, -0.1, 0.0, 0.1, 0.3])
    assert (s["n_worse"], s["n_equal"], s["n_better"]) == (2, 1, 2)
    assert s["median"] == 0.0 and s["q25"] == -0.1 and s["q75"] == 0.1
