#!/usr/bin/env python3
"""v2 screen results table (DECISIONS D018 + amendment) -> docs/SCREEN_RESULTS.md; numbers from JSON.

Subcommands:
  render [--runs DIR] [--doc PATH]   read <runs>/v2s_<arm>_s<seed>/eval_dev/{report,fill16,bootstrap,
                                     strata}.json and pred_k4/run.json for every arm and the base; write
                                     the table. Only reads JSON: nothing is computed from masks here.
  fill16 --eval-dir D [--manifest M] [--workers N] [--limit N]
                                     CPU job body: staff metrics on raw and hole-filled (<= 16 px interior
                                     background components, scripts/pinholes.py) masks of ordinary K1, K2, K4
                                     and stress K4, the fill16 score (staff weights), skeleton precision, the
                                     predicted/true skeleton ratio and D9 predicted road pixels on road-free
                                     tiles -> D/fill16.json. Exits 1 if raw counts differ from report.json.
  task --manifest M --index N        print "RUN SEED ARM" of CPU array task N: manifest rows first (checked as
                                     screen.py task-line does), then base seeds 11, 12, 13.

Verdicts (typed, `Verdict`): see `verdict`. A value that cannot be read is `UNKNOWN` (never a number, never
"excludes 0"): one unknown seed makes a verdict `incomplete`; an unknown CI is not counted as excluding 0.
"""
import argparse
import datetime
import enum
import math
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from scripts import _bootstrap, pinholes, screen
    from scripts.results_tables import dig, fmt, read
except ImportError:
    import _bootstrap
    import pinholes
    import screen
    from results_tables import dig, fmt, read
from common import load_manifest, write_json  # staff
from metrics import leaderboard_score  # staff

from roadseg import runlog  # noqa: E402

_ = _bootstrap
SEEDS = screen.SEEDS
BASE = screen.BASE
FILL = 16
SETS = (("ordinary_k1", "pred_k1", "ordinary", "1"), ("ordinary_k2", "pred_k2", "ordinary", "2"),
        ("ordinary_k4", "pred_k4", "ordinary", "4"), ("stress_k4", "pred_stress_k4", "stress", "4"))
SET_NAMES = tuple(s[0] for s in SETS)
READOUT, ADDITION, SIMPLIFY = "readout", "addition", "simplify"
STAGES = (READOUT, ADDITION)  # kinds judged by the "not excluded" rule


class Unk(enum.Enum):
    """A value that could not be read (file missing, key missing, stale artifact). Never a number."""
    UNKNOWN = "unknown"


UNKNOWN = Unk.UNKNOWN


def known(v):
    return not isinstance(v, Unk)


class Verdict(enum.Enum):
    NOT_EXCLUDED = "not excluded"  # an addition's pass: d_s > 0 on 3/3 seeds
    CONFIRMED = "confirmed"        # ... and the A4 tile-bootstrap CI excludes 0 (above) on 3/3
    REMOVABLE = "removable"        # a simplification that costs nothing within the margin
    FAILS = "fails"
    INCOMPLETE = "incomplete"      # fewer than 3 seeds (or an unreadable d_s)
    DIAGNOSTIC = "diagnostic"
    COMBO = "combo"
    PLACEBO = "placebo"


FIXED = {"diagnostic": Verdict.DIAGNOSTIC, "combo": Verdict.COMBO, "placebo": Verdict.PLACEBO}


def verdict(kind, d, ci_lo, margin):
    """D018 + amendment. d: d_s per seed, ci_lo: lower end of the A4 paired-bootstrap CI vs base per seed
    (each float or UNKNOWN). Fewer than 3 known d_s -> INCOMPLETE for every kind."""
    if len(d) != len(SEEDS) or not all(known(x) for x in d):
        return Verdict.INCOMPLETE
    if kind in FIXED:
        return FIXED[kind]
    if kind == SIMPLIFY:
        ok = statistics.fmean(d) >= -margin and not any(x < -2 * margin for x in d)
        return Verdict.REMOVABLE if ok else Verdict.FAILS
    if kind in STAGES:
        if not all(x > 0 for x in d):
            return Verdict.FAILS
        if kind == READOUT:  # ruling: the tile CI is on staff masks, the verdict on fill16: never confirmed
            return Verdict.NOT_EXCLUDED
        # an unknown CI is not "excludes 0"
        return Verdict.CONFIRMED if all(known(c) and c > 0 for c in ci_lo) else Verdict.NOT_EXCLUDED
    raise ValueError(f"unknown kind {kind!r}")


class Wave2Verdict(enum.Enum):
    """Proposed D018 amendment 2 (plan 2026-10-28-wave2-loo §3); d = score(arm, s) - score(kitchen, s)."""
    EARNS = "earns its place"   # loo: removing the part lowers the score on 3/3 seeds
    REMOVABLE = "removable"     # loo: mean d >= -margin and no seed below -2 margin
    UNCLEAR = "unclear (kept)"  # loo: neither; the measured combination keeps the part
    REPLACES = "replaces dw7"   # swap: d > 0 on 3/3 seeds
    KEEP_DW7 = "dw7 stays"      # swap: otherwise
    ACCEPTED = "accepted"       # final: mean d >= -margin and no seed below -2 margin (amendment 2)
    REJECTED = "rejected"       # final: otherwise; kitchen stays the recipe
    PLACEBO = "placebo"
    INCOMPLETE = "incomplete"   # fewer than 3 seeds or an unreadable d


def verdict_wave2(kind, d, margin):
    if len(d) != len(SEEDS) or not all(known(x) for x in d):
        return Wave2Verdict.INCOMPLETE
    if kind == "placebo":
        return Wave2Verdict.PLACEBO
    if kind == "final":
        ok = statistics.fmean(d) >= -margin and not any(x < -2 * margin for x in d)
        return Wave2Verdict.ACCEPTED if ok else Wave2Verdict.REJECTED
    if kind == "swap":
        return Wave2Verdict.REPLACES if all(x > 0 for x in d) else Wave2Verdict.KEEP_DW7
    if kind == "loo":
        if all(x < 0 for x in d):
            return Wave2Verdict.EARNS
        if statistics.fmean(d) >= -margin and not any(x < -2 * margin for x in d):
            return Wave2Verdict.REMOVABLE
        return Wave2Verdict.UNCLEAR
    raise ValueError(f"unknown wave-2 kind {kind!r}")


class Wave3Verdict(enum.Enum):
    """Wave-3 verdicts against the pooled controls (plan 2026-10-28-wave3 §3, D021); C = their mean."""
    NOT_EXCLUDED = "not excluded"  # addition/readout: every seed > C and m - C > margin
    CONFIRMED = "confirmed"        # ... and m - C > 2 SE
    REMOVABLE = "removable"        # simplify: m >= C - margin and no seed below C - 2 margin
    REMOVABLE_GAIN = "removable + gain"  # simplify that also clears the CONFIRMED bar (2026-11-01)
    FAILS = "fails"
    INCOMPLETE = "incomplete"      # fewer than 3 arm seeds, an unreadable value, or fewer than 9 controls
    PLACEBO = "placebo"            # a control: no verdict
    IDENT = "ident"                # identification arm: reported, no verdict


W3_PLACEBOS = ("w3_placebo_draw", "w3_placebo_param")
N_CONTROLS = (1 + len(W3_PLACEBOS)) * len(SEEDS)  # W3_REF + both placebos, every seed


def verdict_wave3(kind, vals, ctrl, margin):
    """vals: the arm's score per seed (floats or UNKNOWN; fill16 for readout arms); ctrl: _stats of the pooled
    controls on the same score. A judged kind (addition, readout, simplify) needs all N_CONTROLS control runs:
    a partial control sample is never judged against."""
    if len(vals) != len(SEEDS) or not all(known(x) for x in vals):
        return Wave3Verdict.INCOMPLETE
    if kind == "placebo":
        return Wave3Verdict.PLACEBO
    if kind == "ident":
        return Wave3Verdict.IDENT
    if ctrl["n"] != N_CONTROLS or not known(ctrl["sd"]):
        return Wave3Verdict.INCOMPLETE
    c, m = ctrl["mean"], statistics.fmean(vals)
    above = all(x > c for x in vals) and m - c > margin
    confirmed = above and m - c > 2 * math.sqrt(ctrl["sd"] ** 2 / ctrl["n"]
                                                 + statistics.stdev(vals) ** 2 / len(vals))
    if kind == SIMPLIFY:
        if not (m >= c - margin and not any(x < c - 2 * margin for x in vals)):
            return Wave3Verdict.FAILS
        return Wave3Verdict.REMOVABLE_GAIN if confirmed else Wave3Verdict.REMOVABLE
    if kind in STAGES:
        if not above:
            return Wave3Verdict.FAILS
        return Wave3Verdict.CONFIRMED if confirmed else Wave3Verdict.NOT_EXCLUDED
    raise ValueError(f"unknown wave-3 kind {kind!r}")


# --- the fill16 job -------------------------------------------------------------------------------

def _roadfree(mask_path, label_path):
    """(is the tile road-free, predicted road pixels on valid pixels)."""
    with Image.open(mask_path) as im:
        mask = np.asarray(im) > 0
    with Image.open(label_path) as im:
        labels = np.asarray(im)
    return not (labels == 3).any(), int(np.count_nonzero(mask & (labels != 0)))


def _work(args):
    name, mask_path, label, want_roadfree = args
    res = pinholes.tile_result(mask_path, label, (FILL,))
    rf = _roadfree(mask_path, label) if want_roadfree else None
    return name, res, rf


def _block_check(report, which, k, raw):
    """Raw pooled counts (exact) and A (pinholes.REPORT_TOL) against the report.json block."""
    block = dig(report, "ordinary", k, "overall") if which == "ordinary" else dig(report, "stress_by_k", k,
                                                                                    "overall")
    if block is None:
        return {"status": "no_report"}
    same = raw["counts"] == block["counts"]
    diff = abs(raw["quality"] - block["quality"])
    return {"status": "ok" if same and diff <= pinholes.REPORT_TOL else "MISMATCH", "A": raw["quality"],
            "report_A": block["quality"], "abs_diff": diff, "counts_equal": same}


def fill16_run(eval_dir, manifest, workers=1, limit=None):
    eval_dir = Path(eval_dir)
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    if limit:
        rows = rows[:limit]
    state, report = read(eval_dir / "report.json")
    if state != "ok":
        raise FileNotFoundError(f"{eval_dir}/report.json: {state}")
    jobs = [(name, eval_dir / d / "masks" / f"{r['id']}.png", r["label"], name == "ordinary_k4")
            for name, d, _which, _k in SETS for r in rows]
    t0 = time.time()
    if workers > 1:
        with Pool(workers) as pool:
            done = list(pool.imap_unordered(_work, jobs, chunksize=4))
    else:
        done = [_work(j) for j in jobs]
    tiles = {n: [] for n in SET_NAMES}
    rf = []
    for name, res, f in done:
        tiles[name].append(res)
        if f is not None:
            rf.append(f)
    sets, bad = {}, []
    for name, _d, which, k in SETS:
        agg = pinholes.aggregate(tiles[name], [f"fill{FILL}"])
        check = ({"status": "skipped_limit"} if limit else _block_check(report, which, k, agg["raw"]))
        if check["status"] == "MISMATCH":
            bad.append(name)
        sets[name] = {"raw": agg["raw"], f"fill{FILL}": agg[f"fill{FILL}"], "holes_le16": agg["holes_le16"],
                      "report_check": check}

    def score(variant):
        return leaderboard_score(*(sets[n][variant]["quality"] for n in SET_NAMES))

    free = [px for is_free, px in rf if is_free]
    out = {**runlog.git_state(), "checkpoint_sha256": report["checkpoint_sha256"], "manifest": str(manifest),
           "eval_dir": str(eval_dir), "n_tiles": len(rows), "limit": limit, "fill_max": FILL,
           "hole_def": "background 4-connected component not touching the border",
           "score_raw": score("raw"), "score_fill16": score(f"fill{FILL}"), "score_report": report["score"],
           "sets": sets,
           "road_free_k4": {"n_tiles": len(free), "predicted_px_total": sum(free),
                            "predicted_px_per_tile": (sum(free) / len(free)) if free else None},
           "seconds": round(time.time() - t0, 1)}
    return out, bad


# --- reading --------------------------------------------------------------------------------------

def run_name(arm, seed):
    return f"v2s_{arm}_s{seed}"


def _num(v):
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else UNKNOWN


def _sha_ok(report, other):
    a, b = dig(report, "checkpoint_sha256"), dig(other, "checkpoint_sha256")
    return a is not None and a == b


def load_run(runs, arm, seed):
    """Everything the table needs from one run, each field a float or UNKNOWN; `present` = scored report."""
    ev = Path(runs) / run_name(arm, seed) / "eval_dev"
    rs, report = read(ev / "report.json")
    fs, f16 = read(ev / "fill16.json")
    bs, boot = read(ev / "bootstrap.json")
    ss, strata = read(ev / "strata.json")
    ps, p4 = read(ev / "pred_k4" / "run.json")
    ok = rs == "ok"
    # a stale artifact (other checkpoint), a --limit run or one failing its own report check is unknown
    f_ok = (fs == "ok" and ok and _sha_ok(report, f16) and f16.get("limit") is None
            and all(dig(f16, "sets", n, "report_check", "status") == "ok" for n in SET_NAMES))
    base_sha = dig(read(Path(runs) / run_name(BASE, seed) / "eval_dev" / "report.json")[1],
                   "checkpoint_sha256")
    b_ok = bs == "ok" and ok and _sha_ok(report, boot)
    s_ok = ss == "ok" and ok and _sha_ok(report, strata)
    score = _num(dig(report, "score")) if ok else UNKNOWN
    q = {k: _num(dig(report, "ordinary", k, "overall", "quality")) if ok else UNKNOWN for k in ("1", "4")}
    stress = _num(dig(report, "stress_by_k", "4", "overall", "quality")) if ok else UNKNOWN
    k4 = dig(report, "ordinary", "4", "overall") if ok else None

    def pick(src, *keys):
        return _num(dig(src, *keys)) if f_ok else UNKNOWN

    recall = UNKNOWN
    if s_ok:  # pooled over domains: skeleton recall on road-bearing tiles whose K0 mask is empty
        cells = [c for c in strata.get("strata", []) if c.get("empty_first_guess") is True]
        cnt = [dig(c, "counts", "4") for c in cells]
        true = sum(c["true_skeleton"] for c in cnt if c)
        recall = sum(c["skeleton_recall_hits"] for c in cnt if c) / true if true else UNKNOWN
    comp = UNKNOWN
    if b_ok:
        base_dir = Path(runs) / run_name(BASE, seed) / "eval_dev"
        for c in boot.get("comparisons", []):
            if ((c.get("k_main"), c.get("k_other")) == (4, 4) and _same_dir(c.get("other_eval_dir"), base_dir)
                    and base_sha is not None and c.get("other_checkpoint_sha256") == base_sha):
                comp = c
    return {"present": ok and score != UNKNOWN, "report_state": rs, "score": score,
            "fill16": pick(f16, "score_fill16"),
            "a4_minus_a1": q["4"] - q["1"] if known(q["4"]) and known(q["1"]) else UNKNOWN,
            "biou4": _num(dig(k4, "boundary_iou")), "cldice4": _num(dig(k4, "cldice")),
            "stress4": stress,
            "skel_prec4": pick(f16, "sets", "ordinary_k4", "raw", "skeleton_precision"),
            "skel_ratio4": pick(f16, "sets", "ordinary_k4", "raw", "pred_over_true_skeleton"),
            "recall_empty": recall,
            "road_free_px": pick(f16, "road_free_k4", "predicted_px_per_tile"),
            "ci_lo": _num(comp["ci95"][0]) if isinstance(comp, dict) else UNKNOWN,
            "params": _num(dig(p4, "core_parameters")) if ps == "ok" else UNKNOWN,
            "total_params": _num(dig(p4, "parameters")) if ps == "ok" else UNKNOWN}


def _same_dir(a, b):
    return a is not None and Path(a).resolve() == Path(b).resolve()


def _diff(a, b):
    return a - b if known(a) and known(b) else UNKNOWN


def _mean(vals):
    vals = [v for v in vals if known(v)]
    return statistics.fmean(vals) if vals else UNKNOWN


def arm_row(arm, kind, runs_by_seed, base_by_seed, margin, gate=None):
    """One table row (a dict of typed values) for an arm against the base runs of the same seeds."""
    d_staff = [_diff(runs_by_seed[s]["score"], base_by_seed[s]["score"]) for s in SEEDS]
    d_fill = [_diff(runs_by_seed[s]["fill16"], base_by_seed[s]["fill16"]) for s in SEEDS]
    d_rule = d_fill if kind == READOUT else d_staff  # readout arms: the fill16 score decides
    ci = [runs_by_seed[s]["ci_lo"] for s in SEEDS]
    v = verdict(kind, d_rule, ci, margin)
    mean = {k: _mean([runs_by_seed[s][k] for s in SEEDS if runs_by_seed[s]["present"]])
            for k in ("a4_minus_a1", "biou4", "cldice4", "stress4", "skel_prec4", "skel_ratio4",
                      "recall_empty", "road_free_px", "params", "total_params", "fill16")}
    return {"arm": arm, "kind": kind, "gate": gate, "seeds": [s for s in SEEDS if runs_by_seed[s]["present"]],
            "d_staff": d_staff, "d_fill": d_fill, "d_rule": d_rule, "ci_lo": ci, "verdict": v, "mean": mean,
            "staff": [runs_by_seed[s]["score"] for s in SEEDS],
            "fill16": [runs_by_seed[s]["fill16"] for s in SEEDS]}


def _stats(vals):
    vals = [v for v in vals if known(v)]
    return {"n": len(vals), "mean": statistics.fmean(vals) if vals else UNKNOWN,
            "sd": statistics.stdev(vals) if len(vals) > 1 else UNKNOWN}


def pooled_controls(base, rows):
    """Exploratory (owner ruling 2026-10-28): base and placebo runs of every seed pooled as one control
    sample, per score ("staff", "fill16"). Unpaired: a placebo changes the training draw, so its seed pairing
    with base is weak."""
    placebos = [r for r in rows if r["kind"] == "placebo"]
    return {key: _stats([base[s][key if key == "fill16" else "score"] for s in SEEDS]
                        + [v for r in placebos for v in r[key]])
            for key in ("staff", "fill16")}


def exploratory_delta(row, ctrl):
    """Mean score of the arm's scored seeds minus the pooled control mean (fill16 for readout arms).
    Report-only: never a verdict; UNKNOWN for placebos (they are controls) and arms without a value."""
    if row["kind"] == "placebo":
        return UNKNOWN
    key = "fill16" if row["kind"] == READOUT else "staff"
    return _diff(_mean(row[key]), ctrl[key]["mean"])


def build_wave2(runs, margin):
    """Wave-2 rows: each arm against kitchen of the same seed (the screen's kitchen runs)."""
    ref = {s: load_run(runs, "kitchen", s) for s in SEEDS}
    rows = []
    for a, kind in screen.KINDS2.items():
        by = {s: load_run(runs, a, s) for s in SEEDS}
        d = [_diff(by[s]["score"], ref[s]["score"]) for s in SEEDS]
        mean = {k: _mean([by[s][k] for s in SEEDS if by[s]["present"]])
                for k in ("a4_minus_a1", "biou4", "cldice4", "stress4", "params")}
        rows.append({"arm": a, "kind": kind, "seeds": [s for s in SEEDS if by[s]["present"]], "d": d,
                     "verdict": verdict_wave2(kind, d, margin), "mean": mean})
    return ref, rows


def w3_key(kind):
    """The score a wave-3 arm is judged on: fill16 for readout arms (D018), the staff score otherwise."""
    return "fill16" if kind == READOUT else "score"


def build_wave3(runs, margin):
    """(reference runs, control stats per score key, rows) of wave 3. Controls = screen.W3_REF + both
    placebos, every seed, unpaired; a run that cannot be read is left out of n, never counted as a number."""
    ref = {s: load_run(runs, screen.W3_REF, s) for s in SEEDS}
    by = {a: {s: load_run(runs, a, s) for s in SEEDS} for a in screen.WAVE3}
    ctrl = {key: _stats([r[key] for r in ref.values()]
                        + [by[a][s][key] for a in W3_PLACEBOS for s in SEEDS]) for key in ("score", "fill16")}
    rows = []
    for a, kind in screen.KINDS3.items():
        key = w3_key(kind)
        vals = [by[a][s][key] for s in SEEDS]
        known_vals = [v for v in vals if known(v)]
        m = statistics.fmean(known_vals) if known_vals else UNKNOWN
        sd = statistics.stdev(known_vals) if len(known_vals) > 1 else UNKNOWN
        se = (math.sqrt(ctrl[key]["sd"] ** 2 / ctrl[key]["n"] + sd ** 2 / len(known_vals))
              if known(sd) and known(ctrl[key]["sd"]) else UNKNOWN)
        rows.append({"arm": a, "kind": kind, "key": key, "seeds": [s for s in SEEDS if by[a][s]["present"]],
                     "vals": vals, "m": m, "sd": sd, "se": se,
                     "m_minus_c": _diff(m, ctrl[key]["mean"]),
                     "d_ref": [_diff(by[a][s][key], ref[s][key]) for s in SEEDS],
                     "verdict": verdict_wave3(kind, vals, ctrl[key], margin)})
    return ref, ctrl, rows


def build_rows(runs, margin=None):
    margin = screen.margin() if margin is None else margin
    base = {s: load_run(runs, BASE, s) for s in SEEDS}
    try:
        gates = {a: r.status for a, r in screen.promote(runs).items()}
    except FileNotFoundError:  # a base seed has no scored report: no threshold, no gate status
        gates = {}
    rows = [arm_row(a, screen.KINDS[a], {s: load_run(runs, a, s) for s in SEEDS}, base, margin, gates.get(a))
            for a in screen.ARMS]
    return base, rows


# --- rendering ------------------------------------------------------------------------------------

def cell(v, nd=3, sign=False):
    if not known(v):
        return UNKNOWN.value
    return f"{v:+.{nd}f}" if sign else fmt(float(v), nd)


def per_seed(vals, nd=3, sign=True):
    return " / ".join(cell(v, nd, sign) for v in vals)


def k_of(vals, test):
    """'k/3' of the seeds passing `test`, with the number of unknown seeds when there are any."""
    k = sum(1 for v in vals if known(v) and test(v))
    u = sum(1 for v in vals if not known(v))
    return f"{k}/{len(vals)}" + (f" ({u} unknown)" if u else "")


def md_table(headers, rows):
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                     + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


def verdict_label(row):
    v = row["verdict"]
    if v is Verdict.INCOMPLETE and row["gate"] is screen.Promotion.DROPPED and len(row["seeds"]) < len(SEEDS):
        return "dropped at s11"
    if v is Verdict.NOT_EXCLUDED and row["kind"] == READOUT:
        return f"{v.value} (fill16)"
    return v.value


def ci_cell(row):
    text = k_of(row["ci_lo"], lambda x: x > 0)
    return text + " report-only" if row["kind"] == READOUT else text


def render(runs, margin=None, today=None):
    margin = screen.margin() if margin is None else margin
    base, rows = build_rows(runs, margin)
    gs = runlog.git_state()
    today = today or datetime.date.today().isoformat()
    n_three = sum(1 for r in rows if r["kind"] in STAGES and len(r["seeds"]) == len(SEEDS))
    placebos = [r for r in rows if r["kind"] == "placebo"]
    sha = gs["git_head"][:7]
    parts = [f"Generated by scripts/screen_table.py from git {sha} (dirty={gs['git_dirty']}) on "
             f"{today}; do not edit by hand", "", f"Runs directory: {runs}", "",
             "# v2 screen results (D018 and its amendment)", "",
             "d_s = score(arm, s) - score(base, s) on the dev manifest, seeds 11 / 12 / 13 in that "
             "order, score "
             "points. `unknown` = the value could not be read (run, artifact or bootstrap "
             "comparison missing, or "
             "an artifact whose checkpoint hash differs from report.json); it is never a number and never "
             "counts as \"CI excludes 0\".", "",
             f"Margin {cell(margin, 2)} score points (`scripts.screen.margin`). Verdicts: **not "
             f"excluded** = d_s > 0 "
             "on 3/3 seeds (the arm is not excluded; a pass is not a proven gain); **confirmed** = "
             "also the paired "
             "tile-bootstrap CI of A4 vs base (same seed, K4 vs K4) lies above 0 on 3/3 seeds; "
             "**removable** = "
             f"mean d_s >= -{cell(margin, 2)} and no seed below -{cell(2 * margin, 2)}; **fails**; "
             f"**incomplete** "
             "= fewer than 3 seeds or an unreadable d_s; diagnostic / combo / placebo kinds carry "
             "no pass/fail "
             "once complete. Readout arms (smooth, icnr, convex, twostage) take their verdict from "
             "the fill16 "
             "d_s (staff score on masks with interior background holes <= 16 px filled); the staff "
             "d_s is shown "
             "beside it. A readout arm cannot be confirmed (its tile CI is on staff masks, its verdict on "
             "fill16): its best verdict is shown as `not excluded (fill16)` and its CI column is report-only "
             "(marked `report-only`). `dropped at s11` = the arm failed the s11 promotion gate "
             "(`scripts.screen.promote`) and has no seeds 12/13. CIs are plain tile bootstraps, "
             "conditional on one training run per seed.", "",
             f"**Expected false passes** (a null arm passes with probability 1/8): {n_three} "
             f"addition and readout "
             f"arms with 3 seeds / 8 = {cell(n_three / 8, 2)}.", ""]
    if placebos:
        parts += ["**Placebo d_s per seed 11 / 12 / 13 (the measured null spread):** " + "; ".join(
            f"{r['arm']}: staff ({per_seed(r['d_staff'])}), fill16 ({per_seed(r['d_fill'])})"
            for r in placebos), ""]
    ctrl = pooled_controls(base, rows)
    parts += ["**Pooled controls (exploratory, not a verdict; owner ruling 2026-10-28):** base and both "
              "placebos, every seed, as one unpaired control sample: " + "; ".join(
                  f"{k} n {c['n']}, mean {cell(c['mean'], 3)}, sd {cell(c['sd'], 3)}"
                  for k, c in ctrl.items())
              + ". The column `mean vs pooled controls` = the arm's mean score over its scored seeds minus "
              "this mean (fill16 for readout arms). It checks whether a `fails` verdict comes from a lucky "
              "base draw; the pre-registered verdict stays the decision.", ""]
    parts += ["## 1. Verdicts", "",
              md_table(["arm", "kind", "seeds", "d_s staff (11/12/13)", "d_s fill16 (11/12/13)", "sign k/3",
                        "A4 CI excl. 0 k/3", "verdict", "mean vs pooled controls (exploratory)", "A4-A1",
                        "BoundaryIoU@4", "clDice@4", "stress A4", "core params", "total params"],
                       [[r["arm"], r["kind"], ",".join(map(str, r["seeds"])) or "none",
                         per_seed(r["d_staff"]),
                         per_seed(r["d_fill"]), k_of(r["d_rule"], lambda x: x > 0),
                         ci_cell(r), verdict_label(r), cell(exploratory_delta(r, ctrl), 3, True),
                         cell(r["mean"]["a4_minus_a1"], 4, True), cell(r["mean"]["biou4"], 4),
                         cell(r["mean"]["cldice4"], 4), cell(r["mean"]["stress4"], 4),
                         cell(r["mean"]["params"], 0), cell(r["mean"]["total_params"], 0)] for r in rows]),
              "", "Sign k/3 counts the d_s that decides the verdict (fill16 for readout arms, staff "
              "otherwise). "
              "A4-A1, BoundaryIoU, clDice and stress A4 are means over the seeds with a scored "
              "report; core params = "
              "core parameters, total params = all trainable parameters, both from pred_k4/run.json.", "",
              "## 2. D6 and D9 diagnostics (K4 ordinary; means over seeds with a scored report; "
              "report-only)", "",
              md_table(["arm", "fill16 score", "skeleton precision", "pred/true skeleton", "skeleton recall, "
                        "empty-first-guess road tiles", "predicted road px per road-free tile"],
                       [[r["arm"], cell(r["mean"]["fill16"], 3), cell(r["mean"]["skel_prec4"], 4),
                         cell(r["mean"]["skel_ratio4"], 3), cell(r["mean"]["recall_empty"], 4),
                         cell(r["mean"]["road_free_px"], 1)] for r in rows]),
              "", "Base (reference), per seed 11 / 12 / 13:", "",
              md_table(["quantity", "base"],
                       [["score", per_seed([base[s]["score"] for s in SEEDS], 3, False)],
                        ["fill16 score", per_seed([base[s]["fill16"] for s in SEEDS], 3, False)],
                        ["A4-A1", per_seed([base[s]["a4_minus_a1"] for s in SEEDS], 4, True)],
                        ["BoundaryIoU@4", per_seed([base[s]["biou4"] for s in SEEDS], 4, False)],
                        ["clDice@4", per_seed([base[s]["cldice4"] for s in SEEDS], 4, False)],
                        ["stress A4", per_seed([base[s]["stress4"] for s in SEEDS], 4, False)],
                        ["skeleton precision", per_seed([base[s]["skel_prec4"] for s in SEEDS], 4, False)],
                        ["pred/true skeleton", per_seed([base[s]["skel_ratio4"] for s in SEEDS], 3, False)],
                        ["skeleton recall, empty-first-guess road tiles",
                         per_seed([base[s]["recall_empty"] for s in SEEDS], 4, False)],
                        ["predicted road px per road-free tile",
                         per_seed([base[s]["road_free_px"] for s in SEEDS], 1, False)],
                        ["core params", per_seed([base[s]["params"] for s in SEEDS], 0, False)],
                        ["total params", per_seed([base[s]["total_params"] for s in SEEDS], 0, False)]]),
              "", *wave2_section(runs, margin), *wave3_section(runs, margin),
              "Artifacts per run (`<run>/eval_dev/`): report.json (scripts/run_eval.py), bootstrap.json "
              "(scripts/paired_bootstrap.py --compare <base eval_dev>:4:4), fill16.json "
              "(`scripts/screen_table.py fill16`), strata.json (scripts/strata.py), "
              "pred_k4/run.json; all written by "
              "`scripts/qsub/screen_boot.qsub`.", ""]
    return "\n".join(parts)


def wave2_section(runs, margin):
    ref, rows = build_wave2(runs, margin)
    return ["## 3. Wave 2: leave-one-out from kitchen (proposed D018 amendment 2)", "",
            "d = score(arm, s) - score(kitchen, s), staff score, same seed. **earns its place** = d < 0 on "
            f"3/3 seeds; **removable** = mean d >= -{cell(margin, 2)} and no seed below "
            f"-{cell(2 * margin, 2)}; **unclear (kept)** otherwise; k_strip **replaces dw7** if d > 0 "
            "on 3/3. k_placebo's d is the null spread inside the combination. Plan: "
            "docs/superpowers/plans/2026-10-28-wave2-loo.md.", "",
            "kitchen (reference) score per seed 11 / 12 / 13: "
            + per_seed([ref[s]["score"] for s in SEEDS], 3, False), "",
            md_table(["arm", "kind", "seeds", "d vs kitchen (11/12/13)", "mean d", "verdict", "A4-A1",
                      "BoundaryIoU@4", "clDice@4", "stress A4", "core params"],
                     [[r["arm"], r["kind"], ",".join(map(str, r["seeds"])) or "none", per_seed(r["d"]),
                       cell(_mean(r["d"]) if all(known(x) for x in r["d"]) else UNKNOWN, 3, True),
                       r["verdict"].value, cell(r["mean"]["a4_minus_a1"], 4, True),
                       cell(r["mean"]["biou4"], 4), cell(r["mean"]["cldice4"], 4),
                       cell(r["mean"]["stress4"], 4), cell(r["mean"]["params"], 0)] for r in rows]), ""]


def wave3_section(runs, margin):
    ref, ctrl, rows = build_wave3(runs, margin)
    head = [f"{key}: C {cell(c['mean'], 3)}, s_C {cell(c['sd'], 3)}, n_C {c['n']}"
            for key, c in (("staff score", ctrl["score"]), ("fill16 score (readout arms)", ctrl["fill16"]))]
    text = (f"Controls: {screen.W3_REF} + {' + '.join(W3_PLACEBOS)}, seeds 11 / 12 / 13 each, one unpaired "
            f"sample (n up to {N_CONTROLS}). " + "; ".join(head) + ". m, s = the arm's mean and sd over its "
            "seeds, SE = sqrt(s_C^2 / n_C + s^2 / n_arm). **not excluded** (additions and readout arms) = "
            f"every seed > C and m - C > {cell(margin, 2)}; **confirmed** = also m - C > 2 SE; **removable** "
            f"(simplify) = m >= C - {cell(margin, 2)} and no seed below C - {cell(2 * margin, 2)}; "
            "**removable + gain** = removable and also passes the confirmed bar; "
            f"**incomplete** = fewer than 3 seeds or fewer than {N_CONTROLS} controls (never judged on a "
            "partial control sample); ident arms carry no verdict. Readout arms use fill16 for the arm and "
            "the controls. d vs ref (report-only) = the seed-paired score difference to "
            f"{screen.W3_REF}. Plan: docs/superpowers/plans/2026-10-28-wave3.md.")
    table = md_table(
        ["arm", "kind", "seeds", "score per seed (11/12/13)", "m", "s", "SE", "m - C", "verdict",
         "d vs ref (11/12/13, report-only)"],
        [[r["arm"], r["kind"], ",".join(map(str, r["seeds"])) or "none", per_seed(r["vals"], 3, False),
          cell(r["m"], 3), cell(r["sd"], 3), cell(r["se"], 3), cell(r["m_minus_c"], 3, True),
          r["verdict"].value, per_seed(r["d_ref"])] for r in rows])
    return ["## 4. Wave 3 (pooled controls, D021)", "", text, "", table, ""]


# --- CLI ------------------------------------------------------------------------------------------

def task_of(manifest, index):
    """('RUN SEED ARM') for array task `index`: manifest rows, then base seeds."""
    lines = screen.check_manifest_head(manifest)  # base tasks are pinned to the same HEAD
    n = sum(1 for ln in lines if ln.strip() and not ln.startswith("#"))
    if index <= n:
        row = screen.task_line(manifest, index)
        return row["run"], row["seed"], row["arm"]
    j = index - n
    if not 1 <= j <= len(SEEDS):
        raise IndexError(f"task {index} out of range: {n} manifest rows + {len(SEEDS)} base seeds")
    return run_name(BASE, SEEDS[j - 1]), SEEDS[j - 1], BASE


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--runs", type=Path, default=screen.RUNS)
    r.add_argument("--doc", type=Path, default=_bootstrap.REPO / "docs" / "SCREEN_RESULTS.md")
    f = sub.add_parser("fill16")
    f.add_argument("--eval-dir", type=Path, required=True)
    f.add_argument("--manifest", type=Path, default=_bootstrap.REPO / "splits" / "manifests" / "dev.json")
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--limit", type=int, default=None)
    t = sub.add_parser("task")
    t.add_argument("--manifest", type=Path, required=True)
    t.add_argument("--index", type=int, required=True)
    a = p.parse_args(argv)
    if a.cmd == "render":
        text = render(a.runs)
        a.doc.parent.mkdir(parents=True, exist_ok=True)
        a.doc.write_text(text)
        print("SCREEN_TABLE_DONE", a.doc, {"unknown": text.count(UNKNOWN.value)})
    elif a.cmd == "fill16":
        res, bad = fill16_run(a.eval_dir, a.manifest, a.workers, a.limit)
        # a result failing its own report check goes to fill16.mismatch.json, which nothing reads
        write_json(a.eval_dir / ("fill16.mismatch.json" if bad else "fill16.json"), res)
        print(f"FILL16_DONE {a.eval_dir} score_raw={res['score_raw']:.4f} "
              f"score_fill16={res['score_fill16']:.4f} "
              f"report={res['score_report']}")
        if bad:
            print("REPORT MISMATCH:", ", ".join(bad), file=sys.stderr)
            sys.exit(1)
    else:
        run, seed, arm = task_of(a.manifest, a.index)
        print(run, seed, arm)


if __name__ == "__main__":
    main()
