"""CPU test: final_recipe_figures.py renders every figure from the committed data and its A / gap numbers
match values read independently from the raw reports' own `quality` field."""

import json
import statistics
from pathlib import Path

import pytest

from scripts import final_recipe_figures as ffig

DATA = Path(__file__).resolve().parents[1] / "docs/results/final_recipe_w9"


def raw_quality(name, seed, k):
    rep = json.loads((DATA / "eval_reports" / f"{name}_s{seed}.json").read_text())
    return rep["ordinary"][str(k)]["overall"]["quality"]


def test_script_writes_every_figure_and_numbers_match_raw_fields(tmp_path, capsys):
    assert ffig.main(["--data-dir", str(DATA), "--out-dir", str(tmp_path)]) == 0
    for stem in ffig.STEM_ORDER:
        for ext in ("png", "pdf"):
            f = tmp_path / f"{stem}.{ext}"
            assert f.is_file() and f.stat().st_size > 0, f"{f.name} was not written or is empty"
    assert "RESULT frozen A4 mean" in capsys.readouterr().out

    seeds = (11, 12, 13)
    frozen4 = statistics.fmean(raw_quality("frozen_w9", s, 4) for s in seeds)
    assert ffig.mean(ffig.a_by_k(DATA)["frozen"][4]) == pytest.approx(frozen4, abs=1e-12), \
        "frozen A4 mean from the script differs from the mean of the reports' own quality field"
    gaps = [raw_quality("frozen_w9", s, 4) - raw_quality("retrained_nofb", s, 4) for s in seeds]
    got = [r["gap"] for r in ffig.feedback_gap(DATA)]
    assert got == pytest.approx(gaps, abs=1e-12), "frozen-minus-nofb K4 gap differs from raw quality fields"
    assert frozen4 == pytest.approx(0.5483, abs=5e-5), "frozen A4 mean is not the 0.5483 of REPORT_FACTS 0.4"


def test_only_selects_stems_and_rejects_unknown(tmp_path):
    assert ffig.main(["--data-dir", str(DATA), "--out-dir", str(tmp_path), "--only", "time_per_tile"]) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["time_per_tile.pdf", "time_per_tile.png"]
    with pytest.raises(SystemExit):
        ffig.main(["--data-dir", str(DATA), "--out-dir", str(tmp_path), "--only", "nope"])


def test_holefill_gap_matches_raw_json_fields_and_panel_is_optional(tmp_path):
    hf = DATA / ffig.HOLEFILL_FILE
    runs = json.loads(hf.read_text())["runs"]
    rows = ffig.holefill_gap(hf)
    for row in rows:
        s = row["seed"]
        fz = runs[f"w9_s{s}"]["K"]["4"]["overall"]["fill16"]["quality"]
        nf = runs[f"nofb_s{s}"]["K"]["4"]["overall"]["fill16"]["quality"]
        assert row["fill16"]["gap"] == pytest.approx(fz - nf, abs=1e-12), \
            "filled gap differs from the raw quality fields"
        assert sum(row["fill16"]["contrib"].values()) == pytest.approx(fz - nf, abs=1e-9), \
            "weighted components do not sum to the filled gap"
    missing = tmp_path / "nope.json"
    with pytest.raises(SystemExit):
        ffig.main(["--data-dir", str(DATA), "--out-dir", str(tmp_path), "--holefill", str(missing)])
