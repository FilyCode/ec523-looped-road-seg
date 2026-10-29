import json

import numpy as np
import pytest
from PIL import Image

from scripts import empty_first_guess as efg  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

ROAD, NONROAD, IGNORE = 3, 1, 0


def label(h=64, w=64, bars=((8, 4),), ignore_cols=0):
    """Label tile with horizontal road bars (row, thickness); 0 = no-data, 1 = non-road, 3 = road."""
    lab = np.full((h, w), NONROAD, np.uint8)
    for r, t in bars:
        lab[r:r + t] = ROAD
    if ignore_cols:
        lab[:, :ignore_cols] = IGNORE
    return lab


def write_at(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)
    return path


def write(tmp_path, name, arr):
    return write_at(tmp_path / name, arr)


# --- tile_stats: the instrument itself -------------------------------------------------------

def test_tile_with_no_gt_road_is_dropped(tmp_path):
    p = write(tmp_path, "empty.png", np.full((32, 32), NONROAD, np.uint8))
    assert efg.tile_stats(p) is None


def test_ignore_pixels_are_not_road_even_when_labelled_road(tmp_path):
    """valid = label != 0 gates the road mask, so a road under no-data must not create a group member."""
    lab = label(bars=((8, 4),))
    lab[:, :] = np.where(lab == ROAD, ROAD, lab)
    lab[:, :] = IGNORE                      # whole tile is no-data
    assert efg.tile_stats(write(tmp_path, "ign.png", lab)) is None


def test_width_of_a_known_bar_lands_in_the_expected_bin(tmp_path):
    """A straight bar of thickness t has w2 = t (even t): a 4 px road is in the <=8 bin, a 20 px in 16-32."""
    s4 = efg.tile_stats(write(tmp_path, "w4.png", label(h=64, w=64, bars=((30, 4),))))
    s20 = efg.tile_stats(write(tmp_path, "w20.png", label(h=64, w=64, bars=((20, 20),))))
    assert s4["w_hist"].argmax() == 0 and s4["median_w2"] == pytest.approx(4.0)
    assert s20["w_hist"].argmax() == 2 and s20["median_w2"] == pytest.approx(20.0)
    assert efg.narrow_share(s4["w_hist"]) == 100.0
    assert efg.narrow_share(s20["w_hist"]) == 0.0


def test_road_area_counts_only_valid_road(tmp_path):
    s = efg.tile_stats(write(tmp_path, "part.png", label(h=64, w=64, bars=((30, 4),), ignore_cols=16)))
    assert s["n_road"] == 4 * (64 - 16)


def test_border_distance_hist_totals_the_road_pixels(tmp_path):
    s = efg.tile_stats(write(tmp_path, "b.png", label(h=64, w=64, bars=((30, 4),))))
    assert s["d_road_hist"].sum() == s["n_road"]
    assert s["d_skel_hist"].sum() == s["n_skel"]


# --- narrow_share ----------------------------------------------------------------------------

def test_narrow_share_splits_at_16_and_pools_a_stack():
    """NARROW_MAX = 16 must fall on a bin edge: bins 0 and 1 are narrow, 2+ are wide."""
    assert efg.W_BINS[2] == efg.NARROW_MAX
    narrow = np.array([3, 1, 0, 0, 0])      # 4 skeleton px, all narrow
    wide = np.array([0, 0, 4, 0, 0])
    assert efg.narrow_share(narrow) == 100.0
    assert efg.narrow_share(wide) == 0.0
    assert efg.narrow_share(np.stack([narrow, wide])) == 50.0
    assert efg.narrow_share(np.zeros(5, int)) is None


# --- the matched tables, which are the point of the script -----------------------------------

def _hists(narrow_flags):
    """One skeleton pixel per tile, narrow or wide."""
    return np.stack([np.array([1, 0, 0, 0, 0]) if n else np.array([0, 0, 1, 0, 0]) for n in narrow_flags])


def test_matched_removes_a_gap_that_is_only_area():
    """Missed tiles narrow AND small, found wide AND large: marginally a 100 pp gap, 0 inside each bin."""
    miss = np.array([True, True, False, False])
    area_bin = np.array([0, 0, 3, 3])
    w = _hists([True, True, False, False])
    assert efg.narrow_share(w[miss]) - efg.narrow_share(w[~miss]) == 100.0
    rows = {r["area_bin"]: r for r in efg.matched(w, area_bin, miss)}
    assert rows[efg.A_NAMES[0]]["n_missed"] == 2 and rows[efg.A_NAMES[0]]["n_found"] == 0
    assert rows[efg.A_NAMES[0]]["gap_pp"] is None      # nothing to compare against in that bin
    assert rows[efg.A_NAMES[3]]["gap_pp"] is None
    assert all(r["n_missed"] + r["n_found"] in (0, 2) for r in rows.values())


def test_matched_keeps_a_real_within_bin_gap():
    miss = np.array([True, True, False, False])
    area_bin = np.zeros(4, int)
    w = _hists([True, True, False, False])
    row = efg.matched(w, area_bin, miss)[0]
    assert row["narrow_pct_missed"] == 100.0 and row["narrow_pct_found"] == 0.0
    assert row["gap_pp"] == 100.0


def test_matched_respects_the_domain_selection():
    miss = np.array([True, False, True, False])
    area_bin = np.zeros(4, int)
    w = _hists([True, False, False, True])
    rural = np.array([True, True, False, False])
    row = efg.matched(w, area_bin, miss, rural)[0]
    assert row["n_missed"] == 1 and row["n_found"] == 1
    assert row["narrow_pct_missed"] == 100.0 and row["narrow_pct_found"] == 0.0


def test_inverted_reports_miss_rate_per_bin_and_quartile():
    area_bin = np.array([0, 0, 0, 0])
    narrow_q = np.array([0, 0, 3, 3])
    miss = np.array([False, False, True, True])
    row = efg.inverted(area_bin, narrow_q, miss)[0]
    assert row["miss_rate_pct"] == 50.0
    cells = row["quartiles_wide_to_narrow"]
    assert cells[0]["miss_rate_pct"] == 0.0 and cells[3]["miss_rate_pct"] == 100.0
    assert cells[1]["n"] == 0 and cells[1]["miss_rate_pct"] is None


# --- histogram bookkeeping -------------------------------------------------------------------

def test_hist_block_percentages_and_empty_pool():
    b = efg.hist_block(np.array([1, 3]), ["a", "b"])
    assert b["total"] == 4 and b["percent"] == {"a": 25.0, "b": 75.0}
    e = efg.hist_block(np.array([0, 0]), ["a", "b"])
    assert e["total"] == 0 and e["percent"] == {"a": None, "b": None}


def test_bin_names_cover_every_bin():
    for bins, names in ((efg.W_BINS, efg.W_NAMES), (efg.D_BINS, efg.D_NAMES), (efg.A_BINS, efg.A_NAMES)):
        assert len(names) == len(bins) - 1
        assert len(set(names)) == len(names)


# --- end to end on a tiny fake eval dir --------------------------------------------------------

def _fake_eval(tmp_path):
    """Four tiles: two with an empty K=0 mask (one of them with no GT road), two non-empty."""
    rows, masks = [], tmp_path / "eval/pred_k0/masks"
    spec = [("rural/1", True, ((30, 4),)),        # missed: narrow road, empty mask
            ("rural/2", True, ()),                # empty mask, no GT road -> dropped (KL-098)
            ("rural/3", False, ((20, 20),)),      # found: wide road
            ("urban/4", False, ((20, 20),))]
    for tid, empty, bars in spec:
        lab = label(bars=bars) if bars else np.full((64, 64), NONROAD, np.uint8)
        write(tmp_path, f"data/{tid}_label.png", lab)
        write(tmp_path, f"data/{tid}_image.png", np.zeros((64, 64, 3), np.uint8))
        m = np.zeros((64, 64), np.uint8) if empty else (lab == ROAD).astype(np.uint8) * 255
        write_at(masks / f"{tid}.png", m)
        rows.append({"id": tid, "domain": tid.split("/")[0], "condition": "ordinary",
                     "image": f"data/{tid}_image.png", "label": f"data/{tid}_label.png"})
    manifest = tmp_path / "dev.json"
    manifest.write_text(json.dumps(rows))
    return manifest


def test_run_end_to_end_groups_and_drops_tiles_without_gt_road(tmp_path):
    manifest = _fake_eval(tmp_path)
    res = efg.run(tmp_path / "eval", manifest, workers=1)
    assert res["n_tiles_in_manifest"] == 4
    assert res["n_tiles_with_gt_road"] == 3          # rural/2 dropped
    assert res["n_empty_first_guess"] == 2
    assert res["n_empty_first_guess_without_gt_road"] == 1
    assert res["groups"]["missed"]["tiles"] == 1 and res["groups"]["found"]["tiles"] == 2
    assert res["groups"]["missed"]["narrow_share_pct"] == 100.0
    assert res["groups"]["found"]["narrow_share_pct"] == 0.0
    assert res["by_domain"] == {"rural": {"missed": 1, "found": 1}, "urban": {"missed": 0, "found": 1}}
    assert res["first_guess_probabilities"]["status"] == "not_requested"
    assert "git_head" in res and res["limitation"]


def test_result_survives_staff_write_json(tmp_path):
    """Staff write_json sets allow_nan=False: no inf bin edge and no NaN may reach the output."""
    manifest = _fake_eval(tmp_path)
    res = efg.run(tmp_path / "eval", manifest, workers=1)
    json.dumps(res, allow_nan=False)
    assert res["bins"]["width_w2"][-1] is None and res["bins"]["road_area"][-1] is None
    assert res["bins"]["width_w2"][:-1] == [0.0, 8.0, 16.0, 32.0, 64.0]


def test_probs_section_is_skipped_not_failed_when_absent(tmp_path):
    manifest = _fake_eval(tmp_path)
    res = efg.run(tmp_path / "eval", manifest, probs=True, workers=1)
    assert res["first_guess_probabilities"]["status"] == "skipped"
    assert "KL-030" in res["first_guess_probabilities"]["reason"]


def test_review_sheet_is_seeded_and_covers_only_missed_tiles(tmp_path):
    manifest = _fake_eval(tmp_path)
    out = tmp_path / "review"
    res = efg.run(tmp_path / "eval", manifest, out_dir=out, workers=1, n_review=5)
    rev = res["review"]
    assert rev["n"] == 1 and rev["sample"][0]["tile"] == "rural/1"
    assert (out / "rural_1.png").exists()
    header, line = (out / "review.csv").read_text().splitlines()[:2]
    assert "verdict" in header and line.startswith("rural/1,")
    with Image.open(out / "rural_1.png") as im:
        assert im.size == (128, 64)         # image | overlay, side by side
    again = efg.run(tmp_path / "eval", manifest, out_dir=out, workers=1, n_review=5)
    assert [s["tile"] for s in again["review"]["sample"]] == [s["tile"] for s in rev["sample"]]
