import ast
import json

import numpy as np
import pytest
from metrics import Counts, image_counts, summarize  # staff
from PIL import Image

from scripts import screen  # noqa: E402  (tests/conftest.py puts REPO on sys.path)
from scripts import screen_table as st  # noqa: E402

U = st.UNKNOWN
V = st.Verdict
M = screen.margin()


# --- verdict rules (pure) ---------------------------------------------------------------------------------

@pytest.mark.parametrize("kind,d,ci,want", [
    ("addition", [0.1, 0.2, 0.05], [0.1, 0.1, 0.1], V.CONFIRMED),
    ("addition", [0.1, 0.2, 0.05], [0.1, -0.1, 0.1], V.NOT_EXCLUDED),
    ("addition", [0.1, 0.2, 0.05], [0.1, U, 0.1], V.NOT_EXCLUDED),   # M1: unknown CI never excludes 0
    ("addition", [0.1, 0.2, 0.05], [U, U, U], V.NOT_EXCLUDED),
    ("addition", [0.1, 0.2, 0.0], [0.1, 0.1, 0.1], V.FAILS),         # d_s must be > 0
    ("addition", [0.1, -0.01, 0.3], [0.1, 0.1, 0.1], V.FAILS),
    ("readout", [0.1, 0.2, 0.3], [0.1, 0.1, 0.1], V.NOT_EXCLUDED),  # ruling: never confirmed
    ("simplify", [0.0, -0.3, -0.2], [U, U, U], V.REMOVABLE),         # mean -0.167 >= -M, min -0.3 >= -2M
    ("simplify", [-0.25, -0.25, -0.25], [U, U, U], V.REMOVABLE),     # mean == -M passes
    ("simplify", [0.4, 0.4, -0.51], [U, U, U], V.FAILS),             # a seed below -2M
    ("simplify", [-0.5, 0.0, 0.0], [U, U, U], V.REMOVABLE),          # exactly -2M is not below it
    ("simplify", [-0.3, -0.3, -0.3], [U, U, U], V.FAILS),            # mean below -M
    ("diagnostic", [-1.0, 1.0, 0.0], [U, U, U], V.DIAGNOSTIC),
    ("combo", [-1.0, 1.0, 0.0], [U, U, U], V.COMBO),
    ("placebo", [-1.0, 1.0, 0.0], [U, U, U], V.PLACEBO),
])
def test_verdict_rules(kind, d, ci, want):
    assert st.verdict(kind, d, ci, M) is want


@pytest.mark.parametrize("kind", sorted(set(screen.KINDS.values())))
def test_unknown_seed_is_incomplete_never_a_pass(kind):
    assert st.verdict(kind, [1.0, 1.0, U], [1.0, 1.0, 1.0], M) is V.INCOMPLETE
    assert st.verdict(kind, [1.0, 1.0], [1.0, 1.0], M) is V.INCOMPLETE
    assert st.verdict(kind, [U, U, U], [U, U, U], M) is V.INCOMPLETE


def test_every_kind_has_a_rule():
    for kind in set(screen.KINDS.values()):
        assert isinstance(st.verdict(kind, [0.1, 0.1, 0.1], [0.1, 0.1, 0.1], M), V)


def test_verdict_enum_values():
    assert {v.value for v in V} == {"not excluded", "confirmed", "removable", "fails", "incomplete",
                                    "diagnostic", "combo", "placebo"}


# --- fixture runs -----------------------------------------------------------------------------------------

def put(runs, arm, seed, score, fill=None, ci=None, stale=False, with_boot=True):
    ev = runs / st.run_name(arm, seed) / "eval_dev"
    (ev / "pred_k4").mkdir(parents=True, exist_ok=True)
    sha = f"{arm}{seed}"
    block = {"quality": 0.5, "cldice": 0.6, "boundary_iou": 0.07, "counts": {}}
    (ev / "report.json").write_text(json.dumps({
        "score": score, "checkpoint_sha256": sha,
        "ordinary": {"1": {"overall": {**block, "quality": 0.4}}, "4": {"overall": block}},
        "stress_by_k": {"4": {"overall": {**block, "quality": 0.45}}}}))
    (ev / "pred_k4" / "run.json").write_text(json.dumps({"core_parameters": 1234, "parameters": 5678}))
    if fill is not None:
        (ev / "fill16.json").write_text(json.dumps({
            "checkpoint_sha256": "stale" if stale else sha, "score_fill16": fill, "limit": None,
            "sets": {n: {"report_check": {"status": "ok"},
                         "raw": {"skeleton_precision": 0.8, "pred_over_true_skeleton": 3.0}}
                     for n in st.SET_NAMES},
            "road_free_k4": {"predicted_px_per_tile": 12.5}}))
    if ci is not None and with_boot:
        (ev / "bootstrap.json").write_text(json.dumps({
            "checkpoint_sha256": sha,
            "comparisons": [{"k_main": 4, "k_other": 4, "ci95": [ci, ci + 0.1],
                             "other_checkpoint_sha256": f"base{seed}",
                             "other_eval_dir": str(runs / st.run_name("base", seed) / "eval_dev")}]}))
    return ev


def fixture(tmp_path, arm_scores, base=(49.0, 48.0, 47.0), ci=0.01, fills=None):
    """base scores per seed; arm_scores: {arm: [score per seed or None]}; fill16 = score - 0.3 by default."""
    for s, b in zip(st.SEEDS, base, strict=True):
        put(tmp_path, "base", s, b, fill=b - 0.3)
    for arm, scs in arm_scores.items():
        for i, (s, sc) in enumerate(zip(st.SEEDS, scs, strict=True)):
            if sc is not None:
                f = None if fills is None else fills[arm][i]
                put(tmp_path, arm, s, sc, fill=sc - 0.3 if f is None else f, ci=ci)
    return {r["arm"]: r for r in st.build_rows(tmp_path)[1]}


def test_verdicts_from_fixture_reports(tmp_path):
    base = (49.0, 48.0, 47.0)
    plus = lambda *d: [b + x for b, x in zip(base, d, strict=True)]  # noqa: E731
    rows = fixture(tmp_path, {
        "gate": plus(0.1, 0.2, 0.3),              # addition, CI > 0 -> confirmed
        "axial": plus(0.1, 0.2, -0.1),            # one seed down -> fails
        "noglobal": plus(-0.1, -0.2, -0.3),       # mean -0.2 >= -M -> removable
        "depth1": plus(-0.1, -0.2, -0.6),         # a seed < -2M -> fails
        "nostate": plus(-5.0, -5.0, -5.0),
        "kitchen": plus(1.0, 1.0, 1.0),
        "placebo_draw": plus(0.1, -0.1, 0.0),
        "dw7": [base[0] + 1, base[1] + 1, None],  # missing seed -> incomplete, never a pass
        "mixffn": [base[0] + 1, None, None],
    })
    got = {a: rows[a]["verdict"] for a in ("gate", "axial", "noglobal", "depth1", "nostate", "kitchen",
                                           "placebo_draw", "dw7", "mixffn", "strip")}
    assert got == {"gate": V.CONFIRMED, "axial": V.FAILS, "noglobal": V.REMOVABLE, "depth1": V.FAILS,
                   "nostate": V.DIAGNOSTIC, "kitchen": V.COMBO, "placebo_draw": V.PLACEBO,
                   "dw7": V.INCOMPLETE, "mixffn": V.INCOMPLETE, "strip": V.INCOMPLETE}
    assert rows["dw7"]["seeds"] == [11, 12] and rows["strip"]["seeds"] == []
    assert rows["gate"]["d_staff"] == pytest.approx([0.1, 0.2, 0.3])


def test_not_excluded_when_bootstrap_is_missing_or_stale(tmp_path):
    base = (49.0, 48.0, 47.0)
    arm = [b + 0.2 for b in base]
    rows = fixture(tmp_path / "a", {"gate": arm}, ci=-0.05)          # CI straddles / below 0
    assert rows["gate"]["verdict"] is V.NOT_EXCLUDED
    rows = fixture(tmp_path / "b", {"gate": arm}, ci=0.05)
    assert rows["gate"]["verdict"] is V.CONFIRMED
    (tmp_path / "b" / st.run_name("gate", 12) / "eval_dir_dummy").mkdir()
    (tmp_path / "b" / st.run_name("gate", 12) / "eval_dev" / "bootstrap.json").unlink()  # missing CI
    assert {r["arm"]: r for r in st.build_rows(tmp_path / "b")[1]}["gate"]["verdict"] is V.NOT_EXCLUDED
    # a bootstrap against another run than base of the same seed is unknown, not a CI
    p = tmp_path / "b" / st.run_name("gate", 11) / "eval_dev" / "bootstrap.json"
    j = json.loads(p.read_text())
    j["comparisons"][0]["other_eval_dir"] = str(tmp_path / "elsewhere")
    p.write_text(json.dumps(j))
    row = {r["arm"]: r for r in st.build_rows(tmp_path / "b")[1]}["gate"]
    assert row["ci_lo"][0] is U and row["verdict"] is V.NOT_EXCLUDED


def test_readout_verdict_uses_fill16_and_shows_both(tmp_path):
    base = (49.0, 48.0, 47.0)
    staff = [b + 0.3 for b in base]  # staff d_s +0.3 on every seed
    fills = {"smooth": [b - 0.3 - 0.1 for b in base]}  # fill16 d_s = -0.1 against base fill16 (b - 0.3)
    rows = fixture(tmp_path, {"smooth": staff}, fills=fills)
    r = rows["smooth"]
    assert r["verdict"] is V.FAILS
    assert r["d_staff"] == pytest.approx([0.3] * 3) and r["d_fill"] == pytest.approx([-0.1] * 3)
    text = st.render(tmp_path, today="2026-01-01")
    line = next(ln for ln in text.splitlines() if ln.startswith("| smooth |"))
    assert "+0.300 / +0.300 / +0.300" in line and "-0.100 / -0.100 / -0.100" in line and "| fails |" in line


def test_unreadable_fill16_makes_a_readout_incomplete(tmp_path):
    base = (49.0, 48.0, 47.0)
    rows = fixture(tmp_path / "a", {"icnr": [b + 1 for b in base]})
    assert rows["icnr"]["verdict"] is V.NOT_EXCLUDED  # readout: fill16 d_s > 0 on 3/3, never confirmed
    (tmp_path / "a" / st.run_name("icnr", 13) / "eval_dev" / "fill16.json").unlink()
    assert {r["arm"]: r for r in st.build_rows(tmp_path / "a")[1]}["icnr"]["verdict"] is V.INCOMPLETE
    # a fill16.json from another checkpoint is stale: unknown too
    put(tmp_path / "a", "icnr", 13, 48.0, fill=48.0, stale=True)
    row = {r["arm"]: r for r in st.build_rows(tmp_path / "a")[1]}["icnr"]
    assert row["d_fill"][2] is U and row["verdict"] is V.INCOMPLETE


def test_render_header_placebo_and_incomplete_rows(tmp_path):
    base = (49.0, 48.0, 47.0)
    arms = {a: [b + 0.5 for b in base] for a in ("gate", "axial", "strip")}
    arms["placebo_draw"] = [base[0] + 0.1, base[1] - 0.2, base[2] + 0.3]
    fixture(tmp_path, arms)
    text = st.render(tmp_path, today="2026-01-01")
    assert "= 0.38." in text  # 3 addition arms with 3 seeds / 8
    assert "placebo_draw: staff (+0.100 / -0.200 / +0.300), fill16 (" in text
    table1 = text.split("## 1. Verdicts")[1].split("## 2.")[0]
    lines = {ln.split("|")[1].strip(): ln for ln in table1.splitlines() if ln.startswith("| ")}
    assert "| incomplete |" in lines["dw7"] and "| unknown" in lines["dw7"].replace("none", "unknown")
    assert "| confirmed |" in lines["gate"]
    assert set(screen.ARMS) <= set(lines)  # every arm has a row, evaluated or not
    assert "| core params | total params |" in table1
    tail = lines["gate"].replace(",", "").rstrip()
    assert tail.endswith("| 1234 | 5678 |")


def test_no_reports_every_arm_incomplete(tmp_path):
    base, rows = st.build_rows(tmp_path)
    assert len(rows) == len(screen.ARMS) and all(r["verdict"] is V.INCOMPLETE for r in rows)
    assert all(r["seeds"] == [] for r in rows)
    text = st.render(tmp_path, today="2026-01-01")
    verdicts = {ln.split("|")[8].strip() for ln in text.split("## 2.")[0].splitlines() if ln.startswith("| ")
                and ln.split("|")[1].strip() in screen.ARMS}
    assert verdicts == {"incomplete"}


def test_unreadable_report_is_unknown_not_a_crash(tmp_path):
    ev = tmp_path / st.run_name("base", 11) / "eval_dev"
    ev.mkdir(parents=True)
    (ev / "report.json").write_text("{not json")
    assert st.load_run(tmp_path, "base", 11)["present"] is False
    assert st.load_run(tmp_path, "base", 11)["score"] is U


def test_null_score_is_not_present(tmp_path):
    put(tmp_path, "gate", 11, None)
    r = st.load_run(tmp_path, "gate", 11)
    assert r["present"] is False and r["score"] is U


def test_recall_on_empty_first_guess_from_strata(tmp_path):
    ev = put(tmp_path, "gate", 11, 50.0)
    cell_ = lambda dom, e, hits, true: {"domain": dom, "empty_first_guess": e,  # noqa: E731
                                        "counts": {"4": {"skeleton_recall_hits": hits,
                                                         "true_skeleton": true}}}
    (ev / "strata.json").write_text(json.dumps({"checkpoint_sha256": "gate11", "strata": [
        cell_("urban", True, 30, 100), cell_("rural", True, 10, 100), cell_("urban", False, 99, 100),
        cell_("rural", False, 99, 100)]}))
    assert st.load_run(tmp_path, "gate", 11)["recall_empty"] == pytest.approx(0.2)
    (ev / "strata.json").write_text(json.dumps({"checkpoint_sha256": "gate11", "strata": [
        cell_("urban", True, 0, 0)]}))
    assert st.load_run(tmp_path, "gate", 11)["recall_empty"] is U  # no road-bearing tile: unknown, not 0


# --- the fill16 job ---------------------------------------------------------------------------------------

def make_eval(tmp_path, with_report=True):
    """Two 64x64 tiles; every set's mask has a 2x2 interior pinhole in the road (filled by fill16)."""
    rows, ev = [], tmp_path / "ev"
    for i, (tid, road) in enumerate((("urban/1", True), ("rural/2", False))):
        lab = np.ones((64, 64), np.uint8)
        if road:
            lab[20:30, 4:60] = 3
        f = tmp_path / "lab" / f"{i}.png"
        f.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(lab).save(f)
        rows.append({"id": tid, "domain": tid.split("/")[0], "image": str(f), "label": str(f),
                     "condition": "ordinary"})
        mask = (lab == 3)
        mask[24:26, 30:32] = False
        if not road:
            mask[0:3, 0:3] = True  # predicted road on a road-free tile: 9 px
        for _name, d, _w, _k in st.SETS:
            out = ev / d / "masks" / f"{tid}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(mask.astype(np.uint8) * 255).save(out)
    (tmp_path / "man.json").write_text(json.dumps(rows))
    if with_report:
        tot = np.zeros(len(st.pinholes.FIELDS), np.int64)
        for r in rows:
            m = np.asarray(Image.open(ev / "pred_k4" / "masks" / f"{r['id']}.png")) > 0
            c = image_counts(m.astype(np.float32), np.asarray(Image.open(r["label"])))
            tot += [getattr(c, f) for f in st.pinholes.FIELDS]
        s = summarize(Counts(**dict(zip(st.pinholes.FIELDS, map(int, tot), strict=True))))
        blk = {"overall": {"quality": s["quality"], "counts": s["counts"]}}
        (ev / "report.json").write_text(json.dumps({
            "checkpoint_sha256": "x", "score": 1.0, "ordinary": {"1": blk, "2": blk, "4": blk},
            "stress_by_k": {"4": blk}}))
    return ev, tmp_path / "man.json"


def test_fill16_job(tmp_path):
    ev, man = make_eval(tmp_path)
    out, bad = st.fill16_run(ev, man)
    assert bad == []
    k4 = out["sets"]["ordinary_k4"]
    assert k4["report_check"]["status"] == "ok" and k4["report_check"]["counts_equal"]
    assert out["sets"]["stress_k4"]["report_check"]["status"] == "ok"
    assert k4["holes_le16"] == 1  # the road tile has one 2x2 hole; the road-free tile none
    assert k4["fill16"]["quality"] > k4["raw"]["quality"] and k4["fill16"]["quality"] != k4["raw"]["quality"]
    assert out["score_fill16"] > out["score_raw"]
    assert out["score_raw"] == pytest.approx(
        100 * (0.2 * k4["raw"]["quality"] * 2 + 0.4 * k4["raw"]["quality"] + 0.2 * k4["raw"]["quality"]))
    assert out["road_free_k4"] == {"n_tiles": 1, "predicted_px_total": 9, "predicted_px_per_tile": 9.0}
    assert k4["raw"]["pred_over_true_skeleton"] is not None
    assert out["checkpoint_sha256"] == "x"


def test_fill16_job_flags_a_report_mismatch(tmp_path):
    ev, man = make_eval(tmp_path)
    rep = json.loads((ev / "report.json").read_text())
    rep["ordinary"]["4"]["overall"]["counts"]["valid"] += 1
    (ev / "report.json").write_text(json.dumps(rep))
    out, bad = st.fill16_run(ev, man)
    assert bad == ["ordinary_k4"] and out["sets"]["ordinary_k4"]["report_check"]["status"] == "MISMATCH"


def test_fill16_job_needs_report_and_cli_writes_json(tmp_path):
    ev, man = make_eval(tmp_path, with_report=False)
    with pytest.raises(FileNotFoundError):
        st.fill16_run(ev, man)
    ev, man = make_eval(tmp_path / "ok")
    st.main(["fill16", "--eval-dir", str(ev), "--manifest", str(man)])
    j = json.loads((ev / "fill16.json").read_text())
    assert j["n_tiles"] == 2 and "score_fill16" in j
    # a render over it reads the same number
    put_run = tmp_path / "runs" / st.run_name("base", 11) / "eval_dev"
    put_run.parent.mkdir(parents=True)
    ev.rename(put_run)
    assert st.load_run(tmp_path / "runs", "base", 11)["fill16"] == pytest.approx(j["score_fill16"])


# --- array task mapping -----------------------------------------------------------------------------------

def test_task_mapping_manifest_then_base(tmp_path):
    cfgs = tmp_path / "cfg"
    screen.make_configs(cfgs, ["gate", "axial"])
    rows = screen.manifest_rows(cfgs, [11], ["gate", "axial"])
    man = tmp_path / "m.tsv"
    screen.write_manifest(man, rows, head=screen.git_head())
    assert st.task_of(man, 1) == ("v2s_gate_s11", 11, "gate")
    assert st.task_of(man, 2) == ("v2s_axial_s11", 11, "axial")
    assert [st.task_of(man, i) for i in (3, 4, 5)] == [(f"v2s_base_s{s}", s, "base") for s in (11, 12, 13)]
    with pytest.raises(IndexError):
        st.task_of(man, 6)


# --- no hand-typed numbers --------------------------------------------------------------------------------

def test_script_types_no_result_numbers():
    tree = ast.parse((screen.REPO / "scripts" / "screen_table.py").read_text())
    floats = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    ints = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, int)
            and not isinstance(n.value, bool)}
    assert floats == []
    assert ints <= {0, 1, 2, 3, 4, 7, 8, 16}, ints  # indices, [:7] sha, K, 1/8, fill px


def test_readout_label_and_report_only_ci(tmp_path):
    rows = fixture(tmp_path, {"icnr": [b + 1 for b in (49.0, 48.0, 47.0)]})
    text = st.render(tmp_path, today="2026-01-01")
    line = next(ln for ln in text.splitlines() if ln.startswith("| icnr |"))
    assert "| not excluded (fill16) |" in line and "3/3 report-only" in line
    assert rows["icnr"]["verdict"] is V.NOT_EXCLUDED


def test_fill16_failing_its_check_or_limited_is_unknown(tmp_path):
    base = (49.0, 48.0, 47.0)
    fixture(tmp_path, {"gate": [b + 1 for b in base]})
    p = tmp_path / st.run_name("gate", 11) / "eval_dev" / "fill16.json"
    good = json.loads(p.read_text())
    assert st.load_run(tmp_path, "gate", 11)["fill16"] == pytest.approx(49.7)
    bad = json.loads(p.read_text())
    bad["sets"]["stress_k4"]["report_check"]["status"] = "MISMATCH"
    p.write_text(json.dumps(bad))
    assert st.load_run(tmp_path, "gate", 11)["fill16"] is U
    bad = {**good, "sets": {**good["sets"]}}
    bad["sets"]["stress_k4"] = {"report_check": {"status": "skipped_limit"}}
    p.write_text(json.dumps(bad))
    assert st.load_run(tmp_path, "gate", 11)["fill16"] is U
    p.write_text(json.dumps({**good, "limit": 24}))
    assert st.load_run(tmp_path, "gate", 11)["fill16"] is U
    p.write_text(json.dumps(good))
    assert st.load_run(tmp_path, "gate", 11)["fill16"] == pytest.approx(49.7)


def test_cli_mismatch_writes_mismatch_file_not_fill16_json(tmp_path):
    ev, man = make_eval(tmp_path)
    rep = json.loads((ev / "report.json").read_text())
    rep["ordinary"]["4"]["overall"]["counts"]["valid"] += 1
    (ev / "report.json").write_text(json.dumps(rep))
    with pytest.raises(SystemExit) as e:
        st.main(["fill16", "--eval-dir", str(ev), "--manifest", str(man)])
    assert e.value.code == 1
    assert (ev / "fill16.mismatch.json").exists() and not (ev / "fill16.json").exists()


def test_bootstrap_of_another_base_checkpoint_is_unknown(tmp_path):
    fixture(tmp_path, {"gate": [b + 1 for b in (49.0, 48.0, 47.0)]})
    assert st.load_run(tmp_path, "gate", 11)["ci_lo"] == pytest.approx(0.01)
    p = tmp_path / st.run_name("gate", 11) / "eval_dev" / "bootstrap.json"
    j = json.loads(p.read_text())
    j["comparisons"][0]["other_checkpoint_sha256"] = "other"
    p.write_text(json.dumps(j))
    assert st.load_run(tmp_path, "gate", 11)["ci_lo"] is U
    del j["comparisons"][0]["other_checkpoint_sha256"]
    p.write_text(json.dumps(j))
    assert st.load_run(tmp_path, "gate", 11)["ci_lo"] is U


def test_arm_dropped_at_s11_is_labelled(tmp_path):
    base = (49.0, 48.0, 47.0)
    rows = fixture(tmp_path, {"gate": [base[0] - 5, None, None], "axial": [base[0], None, None]})
    assert rows["gate"]["gate"] is screen.Promotion.DROPPED
    assert rows["axial"]["gate"] is screen.Promotion.PROMOTED
    text = st.render(tmp_path, today="2026-01-01")
    assert "| gate | addition | 11 |" in text and "| dropped at s11 |" in next(
        ln for ln in text.splitlines() if ln.startswith("| gate |"))
    assert "| incomplete |" in next(ln for ln in text.splitlines() if ln.startswith("| axial |"))


def test_base_tasks_are_pinned_to_the_manifest_head(tmp_path):
    cfgs = tmp_path / "cfg"
    screen.make_configs(cfgs, ["gate"])
    man = tmp_path / "m.tsv"
    screen.write_manifest(man, screen.manifest_rows(cfgs, [11], ["gate"]), head="0" * 40)
    for i in (1, 2, 3, 4):  # the manifest row and all three base tasks refuse another HEAD
        with pytest.raises(ValueError, match="made at HEAD"):
            st.task_of(man, i)


# --- exploratory pooled-control column (owner ruling 2026-10-28; never a verdict) --------------------------

def test_pooled_controls_and_exploratory_delta(tmp_path):
    base = (49.0, 48.0, 47.0)
    rows = fixture(tmp_path, {"placebo_draw": [48.0, 47.0, None], "placebo_param": [47.0, 46.0, 45.0],
                              "strip": [50.0, 49.0, 48.0], "smooth": [49.0, 48.0, 47.0]},
                   fills={"placebo_draw": [47.0, 46.0, None], "placebo_param": [46.0, 45.0, 44.0],
                          "strip": [49.0, 48.0, 47.0], "smooth": [50.0, 50.0, 50.0]})
    base_runs, _ = st.build_rows(tmp_path)
    ctrl = st.pooled_controls(base_runs, list(rows.values()))
    staff = [*base, 48.0, 47.0, 47.0, 46.0, 45.0]  # 3 base + 2 placebo_draw + 3 placebo_param
    assert ctrl["staff"]["n"] == 8 and ctrl["staff"]["mean"] == pytest.approx(sum(staff) / 8)
    assert ctrl["fill16"]["n"] == 8
    d = st.exploratory_delta(rows["strip"], ctrl)
    assert d == pytest.approx(49.0 - sum(staff) / 8)  # addition: staff score
    fill = [b - 0.3 for b in base] + [47.0, 46.0, 46.0, 45.0, 44.0]
    assert st.exploratory_delta(rows["smooth"], ctrl) == pytest.approx(50.0 - sum(fill) / 8)  # readout arm
    # placebos and the arms without a scored seed get no exploratory value
    assert st.exploratory_delta(rows["placebo_param"], ctrl) is U
    assert st.exploratory_delta(rows["gate"], ctrl) is U
    # it never changes the pre-registered verdict
    assert rows["strip"]["verdict"] is V.CONFIRMED


def test_exploratory_column_rendered_and_labelled(tmp_path):
    fixture(tmp_path, {"placebo_draw": [48.0, 47.0, 46.0], "strip": [50.0, 49.0, 48.0]})
    text = st.render(tmp_path, today="2026-01-01")
    assert "**Pooled controls (exploratory, not a verdict" in text
    table1 = text.split("## 1. Verdicts")[1].split("## 2.")[0]
    head = next(ln for ln in table1.splitlines() if ln.startswith("| arm"))
    assert "| verdict | mean vs pooled controls (exploratory) |" in head
    lines = {ln.split("|")[1].strip(): ln for ln in table1.splitlines() if ln.startswith("| ")}
    assert "| confirmed | +1.500 |" in lines["strip"]  # mean(50,49,48) - mean(49,48,47,48,47,46) = 49 - 47.5


# --- wave 2 section: d vs kitchen (proposed D018 amendment 2) --------------------------------------------

W = st.Wave2Verdict


@pytest.mark.parametrize("kind,d,want", [
    ("loo", [-0.1, -0.2, -0.05], W.EARNS),          # removing lowers the score on 3/3
    ("loo", [-0.1, 0.2, -0.3], W.REMOVABLE),        # mean -0.067 >= -M, min >= -2M
    ("loo", [-0.6, 0.3, 0.3], W.UNCLEAR),           # a seed below -2M
    ("loo", [-0.45, -0.45, 0.1], W.UNCLEAR),        # mean -0.267 below -M, not 3/3
    ("loo", [-0.1, -0.1, 0.0], W.REMOVABLE),        # 0 is not < 0
    ("swap", [0.1, 0.2, 0.3], W.REPLACES),
    ("swap", [0.1, 0.2, 0.0], W.KEEP_DW7),
    ("placebo", [1.0, -1.0, 0.0], W.PLACEBO),
    ("loo", [-0.1, -0.1, U], W.INCOMPLETE),
    ("swap", [0.1, 0.1], W.INCOMPLETE),
    ("final", [-0.2, 0.1, -0.3], W.ACCEPTED),       # mean -0.133 >= -M, min >= -2M
    ("final", [-0.2, -0.2, -0.6], W.REJECTED),      # a seed below -2M
    ("final", [-0.3, -0.3, -0.3], W.REJECTED),      # mean below -M
])
def test_wave2_verdicts(kind, d, want):
    assert st.verdict_wave2(kind, d, M) is want


def test_wave2_section_rendered(tmp_path):
    base = (49.0, 48.0, 47.0)
    kit = [50.0, 49.0, 48.0]
    fixture(tmp_path, {"kitchen": kit})
    for s, k in zip(st.SEEDS, kit, strict=True):
        put(tmp_path, "k_nogate", s, k - 0.2)
        put(tmp_path, "k_strip", s, k + 0.1)
    text = st.render(tmp_path, today="2026-01-01")
    sec = text.split("## 3. Wave 2")[1]
    lines = {ln.split("|")[1].strip(): ln for ln in sec.splitlines() if ln.startswith("| ")}
    assert set(screen.WAVE2) <= set(lines)
    assert "-0.200 / -0.200 / -0.200" in lines["k_nogate"] and "| earns its place |" in lines["k_nogate"]
    assert "| replaces dw7 |" in lines["k_strip"] and "| incomplete |" in lines["k_noedge"]
    assert "kitchen (reference) score per seed 11 / 12 / 13: 50.000 / 49.000 / 48.000" in sec
    assert base  # base is only the wave-1 reference


# --- wave 3 section: pooled controls (D021, plan 2026-10-28-wave3 §3) --------------------------------------

W3 = st.Wave3Verdict
CTRL = {"n": 9, "mean": 49.0, "sd": 0.75}  # SE of an arm with s = 0 is sqrt(0.75^2 / 9) = 0.25 (exact)


@pytest.mark.parametrize("kind,vals,want", [
    ("addition", [49.4, 49.4, 49.4], W3.NOT_EXCLUDED),  # m - C 0.4 > margin, <= 2 SE (0.5)
    ("addition", [49.6, 49.6, 49.6], W3.CONFIRMED),     # m - C 0.6 > 2 SE
    ("addition", [49.5, 49.5, 49.5], W3.NOT_EXCLUDED),  # m - C == 2 SE: not strictly above
    ("addition", [49.25, 49.25, 49.25], W3.FAILS),      # m - C == margin: not strictly above
    ("addition", [49.0, 50.0, 50.0], W3.FAILS),         # a seed equal to C
    ("addition", [48.9, 51.0, 51.0], W3.FAILS),         # a seed below C although the mean is far above
    ("addition", [49.1, 49.2, 49.1], W3.FAILS),         # all seeds above C, mean gain under the margin
    ("readout", [49.4, 49.4, 49.4], W3.NOT_EXCLUDED),
    ("readout", [49.6, 49.6, 49.6], W3.CONFIRMED),
    ("readout", [49.0, 50.0, 50.0], W3.FAILS),
    ("simplify", [48.75, 48.75, 48.75], W3.REMOVABLE),  # m == C - margin
    ("simplify", [48.5, 49.5, 49.5], W3.REMOVABLE),     # a seed at exactly C - 2 margin
    ("simplify", [48.4, 49.6, 49.6], W3.FAILS),         # a seed below C - 2 margin
    ("simplify", [48.7, 48.7, 48.7], W3.FAILS),         # mean below C - margin
    ("simplify", [50.0, 51.0, 50.5], W3.REMOVABLE_GAIN),  # also clears the addition "confirmed" bar
    ("simplify", [49.4, 49.4, 49.4], W3.REMOVABLE),     # above C but m - C <= 2 SE: no gain claimed
    ("simplify", [48.9, 51.0, 51.0], W3.REMOVABLE),     # a seed below C: no gain claimed
    ("placebo", [40.0, 60.0, 50.0], W3.PLACEBO),
    ("ident", [40.0, 60.0, 50.0], W3.IDENT),
    ("addition", [51.0, 51.0, U], W3.INCOMPLETE),
    ("addition", [51.0, 51.0], W3.INCOMPLETE),
    ("placebo", [51.0, 51.0], W3.INCOMPLETE),
])
def test_wave3_verdicts(kind, vals, want):
    assert st.verdict_wave3(kind, vals, CTRL, M) is want


@pytest.mark.parametrize("kind", ["addition", "readout", "simplify"])
@pytest.mark.parametrize("ctrl", [{**CTRL, "n": 8}, {**CTRL, "n": 6}, {**CTRL, "sd": U}])
def test_wave3_partial_controls_are_never_judged_against(kind, ctrl):
    assert st.verdict_wave3(kind, [52.0, 52.0, 52.0], ctrl, M) is W3.INCOMPLETE


def test_wave3_unknown_kind_is_an_error():
    with pytest.raises(ValueError, match="unknown wave-3 kind"):
        st.verdict_wave3("loo", [50.0, 50.0, 50.0], CTRL, M)


def _w3_fixture(runs, arms, ref=(50.0, 49.0, 48.0), placebos=None, fill_gap=1.0):
    """k_final + both placebos (controls: C = 49, s_C = 0.866, n_C = 9 by default) and the wave-3 arms in
    `arms` {arm: [score per seed or None]}; fill16 of every run = score - fill_gap unless a (score, fill)
    pair."""
    placebos = placebos or {a: ref for a in st.W3_PLACEBOS}
    for arm, scs in {screen.W3_REF: ref, **placebos, **arms}.items():
        for s, sc in zip(st.SEEDS, scs, strict=True):
            if sc is None:
                continue
            score, fill = sc if isinstance(sc, tuple) else (sc, sc - fill_gap)
            put(runs, arm, s, score, fill=fill)
    return st.build_wave3(runs, M)


def test_wave3_rows_from_fixture_runs(tmp_path):
    ref, ctrl, rows = _w3_fixture(tmp_path, {
        "w3_gridflip": [50.5, 50.6, 50.4],               # confirmed
        "w3_featmask": [49.6, 49.3, 49.5],               # not excluded (m - C 0.47 < 2 SE)
        "w3_conn": [50.5, 50.6, 48.9],                   # a seed below C
        "w3_depth1": [48.5, 49.5, 49.5],                 # removable
        "w3_icnr": [(40.0, 48.4), (40.0, 48.4), (40.0, 48.4)],  # staff far below C, fill16 above C_fill 48.0
        "w3_ktrain": [47.0, 47.0, 47.0],
        "w3_d96": [49.0, 49.0, None],                    # two seeds
    })
    got = {r["arm"]: r for r in rows}
    assert ctrl["score"]["n"] == 9 and ctrl["score"]["mean"] == pytest.approx(49.0)
    assert ctrl["score"]["sd"] == pytest.approx(0.75 ** 0.5)  # sample sd of {50, 49, 48} x 3 = sqrt(6/8)
    assert ctrl["fill16"]["mean"] == pytest.approx(48.0)
    assert got["w3_gridflip"]["verdict"] is W3.CONFIRMED
    assert got["w3_featmask"]["verdict"] is W3.NOT_EXCLUDED
    assert got["w3_conn"]["verdict"] is W3.FAILS
    assert got["w3_depth1"]["verdict"] is W3.REMOVABLE
    assert got["w3_icnr"]["verdict"] is W3.NOT_EXCLUDED and got["w3_icnr"]["key"] == "fill16"
    assert got["w3_ktrain"]["verdict"] is W3.IDENT
    assert [got[a]["verdict"] for a in st.W3_PLACEBOS] == [W3.PLACEBO, W3.PLACEBO]
    assert got["w3_d96"]["verdict"] is W3.INCOMPLETE and got["w3_d96"]["m"] == 49.0
    assert got["w3_gridd4"]["verdict"] is W3.INCOMPLETE and got["w3_gridd4"]["m"] is U
    g = got["w3_gridflip"]
    assert g["m"] == pytest.approx(50.5) and g["m_minus_c"] == pytest.approx(1.5)
    assert g["sd"] == pytest.approx(0.1)
    assert g["se"] == pytest.approx((0.75 / 9 + 0.01 / 3) ** 0.5)
    assert g["d_ref"] == pytest.approx([0.5, 1.6, 2.4])  # report-only seed-paired difference to k_final
    assert got["w3_gridd4"]["d_ref"] == [U, U, U]


def test_wave3_partial_controls_make_every_judged_arm_incomplete(tmp_path):
    placebos = {"w3_placebo_draw": (50.0, 49.0, 48.0), "w3_placebo_param": (50.0, 49.0, None)}  # 8 controls
    _, ctrl, rows = _w3_fixture(tmp_path, {"w3_gridflip": [55.0, 55.0, 55.0], "w3_depth1": [55.0, 55.0, 55.0],
                                           "w3_icnr": [55.0, 55.0, 55.0], "w3_ktrain": [55.0, 55.0, 55.0]},
                                placebos=placebos)
    got = {r["arm"]: r for r in rows}
    assert ctrl["score"]["n"] == 8
    for arm in ("w3_gridflip", "w3_depth1", "w3_icnr"):
        assert got[arm]["verdict"] is W3.INCOMPLETE, arm
    assert got["w3_ktrain"]["verdict"] is W3.IDENT
    assert got["w3_placebo_param"]["verdict"] is W3.INCOMPLETE  # only two seeds


def test_wave3_section_rendered(tmp_path):
    _w3_fixture(tmp_path, {"w3_gridflip": [50.5, 50.6, 50.4]})
    text = st.render(tmp_path, today="2026-01-01")
    sec = text.split("## 4. Wave 3 (pooled controls, D021)")[1]
    assert "staff score: C 49.000, s_C 0.866, n_C 9" in sec
    assert "fill16 score (readout arms): C 48.000, s_C 0.866, n_C 9" in sec
    lines = {ln.split("|")[1].strip(): ln for ln in sec.splitlines() if ln.startswith("| w3_")}
    assert set(lines) == set(screen.WAVE3)
    assert "| confirmed |" in lines["w3_gridflip"] and "+0.500 / +1.600 / +2.400" in lines["w3_gridflip"]
    assert "| incomplete |" in lines["w3_gridd4"] and "| placebo |" in lines["w3_placebo_draw"]
    assert "unknown" in lines["w3_gridd4"]  # an unread value is shown as unknown, never as a number
