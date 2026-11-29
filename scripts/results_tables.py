#!/usr/bin/env python3
"""Every number of the report from artifacts -> docs/RESULTS_TABLES.md (generated; no hand-typed numbers).

Sections: per-run K table, seed mean/sd (main vs avgpool), by-domain A, staff ablations, analysis outputs
(paired_bootstrap, contrast_bootstrap, stress_regions, width_recall), parameters and compute. Every row names
its artifact; a missing file or key is a "not available" cell and an unreadable file an "error" cell, never a
skipped row. Reads <runs>/<run>/eval_dev/report.json only (eval_dev_dirty_* dirs are ignored).
Usage: results_tables.py [--runs $TEAM/runs] [--doc docs/RESULTS_TABLES.md]
"""
import argparse
import datetime
import json
import statistics
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap

from submission_rrquiroz.model import build_refiner as build_capb  # noqa: E402

from roadseg import active_encoder, paths, runlog, unrolled  # noqa: E402

_ = _bootstrap
NA = "not available"
ANALYSIS_DIR = "analysis_2026-10-24"
SWAP_DIR = "analysis_2026-10-25"  # s12/s13 seed-swap artifacts (s11's are in ANALYSIS_DIR, unsuffixed)
SEEDS = (11, 12, 13)
H0_RUN = f"h0_v1_{active_encoder.NAME}"  # as scripts/train_h0.py names it
ONE_RUN = "(one training run per arm)"
SINGLE_RUN_NOTE = ("Tile-bootstrap CIs are conditional on one training run per arm; see the seed-swap "
                   "section.")
RUNS = (("refiner_v1_s11", "main"), ("refiner_v1_s12", "main"), ("refiner_v1_s13", "main"),
        ("refiner_v1_avgpool_s11", "avgpool"), ("refiner_v1_avgpool_s12", "avgpool"),
        ("refiner_v1_avgpool_s13", "avgpool"), ("refiner_v1_k1_s11", "A"), ("refiner_v1_nofb_s11", "2c"),
        ("refiner_v1_untied_s11", "C (exploratory)"), ("refiner_v1_capb_s11", "B"),
        ("refiner_v1_cap16k4_s11", "cap16k4"))
ARMS = {"main": ("refiner_v1_s11", "refiner_v1_s12", "refiner_v1_s13"),
        "avgpool": ("refiner_v1_avgpool_s11", "refiner_v1_avgpool_s12", "refiner_v1_avgpool_s13")}
ABLATIONS = ("reset-state", "no-mask-feedback")  # staff predict.py --ablation choices other than none
METRICS = ("road_iou", "cldice", "boundary_iou")


def fmt(v, nd=4):
    """None -> NA (a missing value); bool and str as written; float to nd places."""
    if v is None:
        return NA
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def dig(obj, *keys):
    """obj[k1][k2]... or None if any key or level is absent."""
    for k in keys:
        if not isinstance(obj, dict) or k not in obj:
            return None
        obj = obj[k]
    return obj


def read(path):
    """(state, content): ("ok", obj) | ("missing", None) | ("error", "<Type>: <msg>")."""
    path = Path(path)
    if not path.exists():
        return "missing", None
    try:
        return "ok", json.loads(path.read_text())
    except (ValueError, OSError) as err:
        return "error", f"{type(err).__name__}: {err}"


def cell_of(state, content, *keys, nd=4):
    """Cell text for content[keys]: NA if missing, "error: ..." if the file was unreadable."""
    if state == "error":
        return f"error: {content}"[:80]
    return fmt(dig(content, *keys), nd) if state == "ok" else NA


def blank(state, content):
    """The cell of a value that cannot exist (e.g. no K at all) in a file of this state."""
    return cell_of(state, content, "_")


def report_path(runs, name):
    return Path(runs) / name / "eval_dev" / "report.json"


def ordinary_ks(report):
    return sorted(int(k) for k in (dig(report, "ordinary") or {}))


COMPONENT_KS = (1, 4)  # K1: the operating point of the K=1-trained controls A and B; K4: main's
DOMAIN_KS = (0, 1, 4)


def trained_k(runs, name):
    """Training K from <run>/run.json config: len(step_weights), plus "(6 w.p. p_k6)" if p_k6 > 0."""
    st, rec = read(Path(runs) / name / "run.json")
    sw = dig(rec, "config", "step_weights") if st == "ok" else None
    if sw is None:
        return NA
    p6 = dig(rec, "config", "p_k6")
    if p6 is None:
        return f"{len(sw)} (p_k6 not recorded)"
    return f"{len(sw)} (6 w.p. {p6:g})" if p6 > 0 else str(len(sw))


def run_table(runs):
    loaded = {name: read(report_path(runs, name)) for name, _ in RUNS}
    ks = sorted({k for st, rep in loaded.values() if st == "ok" for k in ordinary_ks(rep)})
    headers = (["run", "role"] + [f"A@K{k}" for k in ks]
               + [f"{m}@K{k}" for k in COMPONENT_KS for m in METRICS]
               + ["trained K", "stress A (K4)", "score", "variant", "ablation", "git_head", "git_dirty",
                  "checkpoint_sha256", "artifact"])
    rows = []
    for name, role in RUNS:
        st, rep = loaded[name]
        sha, head = dig(rep, "checkpoint_sha256"), dig(rep, "git_head")
        variant = cell_of(st, rep, "variant")
        if variant == NA and dig(rep, "control") is not None:
            variant = f"{NA} (control={rep['control']})"
        rows.append([name, role]
                    + [cell_of(st, rep, "ordinary", str(k), "overall", "quality") for k in ks]
                    + [cell_of(st, rep, "ordinary", str(k), "overall", m)
                       for k in COMPONENT_KS for m in METRICS]
                    + [trained_k(runs, name), cell_of(st, rep, "stress", "overall", "quality"),
                       cell_of(st, rep, "score", nd=3),
                       variant, cell_of(st, rep, "ablation"),
                       NA if head is None else str(head)[:7], cell_of(st, rep, "git_dirty"),
                       NA if sha is None else str(sha)[:12], str(report_path(runs, name))])
    return headers, rows


def seed_table(runs):
    """Mean and sample sd (ddof=1) over the seeds present of A(K) and score, per arm; n is stated."""
    loaded = {n: read(report_path(runs, n)) for names in ARMS.values() for n in names}
    ks = sorted({k for st, rep in loaded.values() if st == "ok" for k in ordinary_ks(rep)})
    headers = ["arm", "metric", "n", "mean", "sd", "per seed", "artifacts"]
    rows = []
    for arm, names in ARMS.items():
        for metric, keys in [(f"A@K{k}", ("ordinary", str(k), "overall", "quality")) for k in ks] + \
                            [("score", ("score",))]:
            vals = [(n, dig(loaded[n][1], *keys)) for n in names if loaded[n][0] == "ok"]
            vals = [(n, v) for n, v in vals if v is not None]
            nums = [v for _, v in vals]
            rows.append([arm, metric, str(len(nums)),
                         fmt(statistics.mean(nums) if nums else None),
                         fmt(statistics.stdev(nums) if len(nums) > 1 else None),
                         "; ".join(f"{n[-3:]}={v:.4f}" for n, v in vals) or NA,
                         ", ".join(str(report_path(runs, n)) for n in names)])
    return headers, rows


def domain_table(runs):
    headers = ["run", *[f"{d} K{k}" for k in DOMAIN_KS for d in ("urban", "rural")], "artifact"]
    rows = []
    for name, _ in RUNS:
        if not name.endswith("_s11"):
            continue
        st, rep = read(report_path(runs, name))
        rows.append([name] + [cell_of(st, rep, "ordinary", str(k), "by_domain", d, "quality")
                              for k in DOMAIN_KS for d in ("urban", "rural")]
                    + [str(report_path(runs, name))])
    return headers, rows


STRATA_KS = (0, 1, 2, 4, 6, 8)


def strata_table(runs):
    """One row per (run, stratum) of <run>/eval_dev/strata.json (scripts/strata.py) incl. "overall"; a K the
    file lacks (or an empty stratum's A) is a not available cell; a missing file is one NA row."""
    headers = ["run", "domain", "empty first guess", "n", *[f"A@K{k}" for k in STRATA_KS], "git_head",
               "git_dirty", "checkpoint_sha256", "artifact"]
    rows = []
    for name, _ in RUNS:
        path = Path(runs) / name / "eval_dev" / "strata.json"
        st, rec = read(path)
        if st != "ok":
            note = "artifact missing" if st == "missing" else f"error: {rec}"[:80]
            rows.append([name, note] + [NA] * (len(headers) - 3) + [str(path)])
            continue
        sha, head = dig(rec, "checkpoint_sha256"), dig(rec, "git_head")
        tail = [NA if head is None else str(head)[:7], cell_of(st, rec, "git_dirty"),
                NA if sha is None else str(sha)[:12], str(path)]
        cells = [("overall", "all", rec.get("overall"))] + [
            (s.get("domain"), s.get("empty_first_guess"), s) for s in (rec.get("strata") or [])]
        for domain, empty, c in cells:
            rows.append([name, fmt(domain), fmt(empty), cell_of("ok", c, "n")]
                        + [cell_of("ok", c, "A", str(k)) for k in STRATA_KS] + tail)
    return headers, rows


def ablation_table(runs):
    """Staff ablations on main s11: metrics are eval_dev/eval_ablation_<name>.json (staff evaluate output of
    scripts/qsub/run_ablations.qsub); the ablation_<name>/ dirs hold masks and run.json, not metrics."""
    ev = Path(runs) / "refiner_v1_s11" / "eval_dev"
    names = sorted(set(ABLATIONS) | {p.name[len("ablation_"):] for p in ev.glob("ablation_*") if p.is_dir()}
                   | {p.stem[len("eval_ablation_"):] for p in ev.glob("eval_ablation_*.json")})
    st_main, main = read(report_path(runs, "refiner_v1_s11"))
    base = dig(main, "ordinary", "4", "overall", "quality") if st_main == "ok" else None
    main_sha = dig(main, "checkpoint_sha256")
    headers = ["ablation", "steps", "checkpoint_sha256", "quality", "quality - main K4", *METRICS, "n images",
               "note", "artifact"]
    rows = []
    for name in names:
        path = ev / f"eval_ablation_{name}.json"
        st, rec = read(path)
        q = dig(rec, "overall", "quality") if st == "ok" else None
        note = {"ok": "", "missing": f"no {path.name} (ablation_{name}/ holds masks only, if present)",
                "error": rec}[st]
        sha = dig(rec, "checkpoint_sha256")
        why = []  # the delta is main K4 minus this file only if both are the same model at K=4
        if st == "ok" and dig(rec, "steps") != 4:
            why.append(f"steps={dig(rec, 'steps')} != 4")
        if st == "ok" and (sha is None or main_sha is None or sha != main_sha):
            why.append("checkpoint differs from main s11 report (or unknown)")
        delta = NA if q is None or base is None or why else f"{q - base:+.4f}"
        if why:
            note = "; ".join(filter(None, [note, "delta not available: " + ", ".join(why)]))
        rows.append([name, cell_of(st, rec, "steps"), NA if sha is None else str(sha)[:12],
                     cell_of(st, rec, "overall", "quality"), delta]
                    + [cell_of(st, rec, "overall", m) for m in METRICS]
                    + [cell_of(st, rec, "number_of_images"), note, str(path)])
    return headers, rows


AN_HEADERS = ["artifact", "contrast", "point", "ci95_lo", "ci95_hi", "n_tiles", "note"]


def an_row(artifact, name, point, lo, hi, n, note="", ci=True):
    undefined = ci and point is not None and lo is None
    note += "; CI undefined" if undefined else ""
    return [str(artifact), name, fmt(point), fmt(lo), fmt(hi), fmt(n), note]


def _run_of(path):
    return Path(path).parent.name if Path(path).name.startswith("eval") else Path(path).name


def bootstrap_rows(path, res):
    n = res.get("n_tiles")
    out = []
    for key in ("A4_minus_A0", "A4_minus_A1"):
        if key in res:
            out.append(an_row(path, key, res[key]["point"], *res[key]["ci95"], n,
                              "A(4) - A(K) on the main dir"))
        else:  # never a skipped row
            out.append(an_row(path, key, None, None, None, n, f"{key} missing in artifact"))
    for c in res.get("comparisons", []):
        out.append(an_row(path, f"A{c['k_main']}(main) - A{c['k_other']}(other)", c["point"], *c["ci95"], n,
                          f"other={_run_of(c['other_eval_dir'])}; same_ablation={c['same_ablation']}"))
    return out


def ci_flag(significant):
    """The producer's significance flag as a statement about the CI, never a bare significant=True: the
    tile bootstrap is conditional on one training run per arm. None (CI undefined) stays unknown."""
    if significant is None:
        return f"CI undefined {ONE_RUN}"
    return f"CI {'excludes' if significant else 'includes'} 0 {ONE_RUN}"


def contrast_rows(path, res):
    ci = res.get("ci95") or [None, None]
    terms = " ".join(f"{'+' if t['sign'] > 0 else '-'}{_run_of(t['dir'])}:K{t['k']}" for t in res["terms"])
    return [an_row(path, f"{res.get('name') or Path(path).stem} [{res['metric']}]", res["point"], *ci,
                   res["n_tiles"],
                   f"{terms}; {ci_flag(res['significant'])}; n_undefined={res['n_undefined']}")]


def cells_rows(path, res):
    """stress_regions "contrasts" (point/lo/hi/n_tiles cells)."""
    return [an_row(path, key, c["point"], c["lo"], c["hi"], c["n_tiles"], f"n_undefined={c['n_undefined']}")
            for key, c in res["contrasts"].items()]


def width_rows(path, res):
    out = [an_row(path, key, c["point"], c["lo"], c["hi"], c["n_tiles"], f"n_undefined={c['n_undefined']}")
           for key, c in res["contrasts"].items() if key.startswith("all/")]
    for key, s in res["summary"].items():
        extra = f"; state={s['state']}" if "state" in s else ""
        out.append(an_row(path, f"summary {key}", s["mean_of_seeds"], None, None, None,
                          f"mean over seeds, n_seeds={s['n_seeds']}{extra}", ci=False))
    return out


def sign_line(runs):
    """E1 sign convention, built from result.json "variants" (arm1 = first, arm2 = second)."""
    path = Path(runs) / "e1_width_recall" / "result.json"
    st, res = read(path)
    variants = dig(res, "variants") if st == "ok" else None
    if not variants or len(variants) != 2:
        return f"E1 sign convention: {NA} ({path} {'missing' if st == 'missing' else 'has no variants'})"
    (a1, v1), (a2, v2) = variants.items()
    return (f"E1 sign convention ({path.name} variants): arm1 = {a1} ({v1}), arm2 = {a2} ({v2}); "
            "D_* = arm1 gain - arm2 gain; K1_diff_* = arm1 - arm2; "
            "reset_interaction = arm2 loss - arm1 loss.")


def analysis_table(runs):
    base = Path(runs)
    sources = ((base / ANALYSIS_DIR / "main_vs_controls_bootstrap.json", bootstrap_rows),
               (base / ANALYSIS_DIR / "e3_interaction.json", contrast_rows),
               (base / ANALYSIS_DIR / "e3_cap16_multistep.json", contrast_rows),
               (base / ANALYSIS_DIR / "e2_stress_regions.json", cells_rows),
               (base / ANALYSIS_DIR / "e2_stress_regions_B_k1.json", cells_rows),
               (base / "e1_width_recall" / "result.json", width_rows))
    rows = []
    for path, reader in sources:
        st, res = read(path)
        if st != "ok":
            rows.append([str(path), NA, NA, NA, NA, NA, "artifact missing" if st == "missing" else res])
            continue
        try:
            rows += reader(path, res)
        except (KeyError, TypeError, ValueError) as err:  # layout differs from the producer's documented keys
            rows.append([str(path), NA, NA, NA, NA, NA, f"error: {type(err).__name__}: {err}"])
    return AN_HEADERS, rows


def _sign(x):
    return (x > 0) - (x < 0)


def _seed_path(runs, seed, stem):
    d, suf = (ANALYSIS_DIR, "") if seed == 11 else (SWAP_DIR, f"_s{seed}")
    return Path(runs) / d / f"{stem}{suf}.json"


def _bootstrap_cells(res):
    out = {key: (res[key]["point"], *res[key]["ci95"])
           for key in ("A4_minus_A0", "A4_minus_A1") if key in res}
    for c in res.get("comparisons", []):
        out[f"A{c['k_main']}(main) - A{c['k_other']}(other: {_run_of(c['other_eval_dir'])})"] = (
            c["point"], *c["ci95"])
    return out


def _e3_cells(res):
    lo, hi = res.get("ci95") or (None, None)
    return {f"e3_interaction [{res['metric']}]": (res["point"], lo, hi)}


def _e2_cells(res):
    return {k: (c["point"], c["lo"], c["hi"]) for k, c in res["contrasts"].items() if k in E2_SEED_KEYS}


E2_SEED_KEYS = tuple(f"main/{fam}/{stat}_K4_minus_{k}" for fam in ("occlusion", "shadow")
                     for stat in ("box_iou_gain", "locality_did") for k in ("K0", "K1")) + tuple(
    f"main_K4_minus_K0__vs__{other}/{fam}/box_iou" for other in ("A_K1_minus_K0", "2c_K4_minus_K0")
    for fam in ("occlusion", "shadow"))  # B is left out: the s11 file has B at K4 (KL-093)
SEED_HEADERS = (["contrast"] + [f"s{s} {c}" for s in SEEDS for c in ("point", "CI95")]
                + ["sign holds on k/3 main seeds", "CI excludes 0 on k/3", "seeds available",
                   "seed artifacts"])


def _seed_swap(runs, stem, cells_of, fixed=None):
    """One row per contrast; per seed point and CI95 (not available if that seed's file is missing or
    unreadable), the number of seeds with the s11 point's sign and with a CI excluding 0 (missing: no)."""
    per, status = {}, []
    for s in SEEDS:
        path = _seed_path(runs, s, stem)
        st, res = read(path)
        try:
            per[s] = cells_of(res) if st == "ok" else {}
        except (KeyError, TypeError, ValueError) as err:
            st, per[s] = "error", {}
            res = f"{type(err).__name__}: {err}"
        status.append(f"s{s}: " + {"ok": "ok", "missing": "artifact missing", "error": f"error {res}"}[st]
                      + f" ({path})" * (st != "ok"))
    names = list(fixed or ()) or list(dict.fromkeys(k for s in SEEDS for k in per[s]))
    avail = sum(bool(per[s]) for s in SEEDS)
    rows = []
    for name in names:
        trip = [per[s].get(name, (None, None, None)) for s in SEEDS]
        cells = []
        for pt, lo, hi in trip:
            cells += [fmt(pt), NA if lo is None or hi is None else f"[{lo:.4f}, {hi:.4f}]"]
        ref = trip[0][0]
        holds = NA if ref is None else sum(p is not None and _sign(p) == _sign(ref) != 0 for p, _, _ in trip)
        excl = sum(lo is not None and hi is not None and (lo > 0 or hi < 0) for _, lo, hi in trip)
        rows.append([name] + cells + [NA if holds == NA else f"{holds}/3", f"{excl}/3", f"{avail}/3",
                                      "; ".join(status)])
    return SEED_HEADERS, rows


def seed_swap_table(runs):
    """A4-A0, A4-A1, main4 vs each control and the E3 interaction at main s11 / s12 / s13."""
    h, top = _seed_swap(runs, "main_vs_controls_bootstrap", _bootstrap_cells, ("A4_minus_A0", "A4_minus_A1"))
    _, every = _seed_swap(runs, "main_vs_controls_bootstrap", _bootstrap_cells)
    _, e3 = _seed_swap(runs, "e3_interaction", _e3_cells, ("e3_interaction [quality]",))
    return h, top + [r for r in every if r[0] not in ("A4_minus_A0", "A4_minus_A1")] + e3


def e2_seed_table(runs):
    """E2 box-IoU gain and locality DiD (K4-K0, K4-K1; occlusion, shadow) of main, and main K4-K0 vs A K1-K0
    and 2c K4-K0 in-box IoU, at main s11 / s12 / s13."""
    return _seed_swap(runs, "e2_stress_regions", _e2_cells, E2_SEED_KEYS)


BLUR_NOTE = ("Whole-tile IoU on the blur family (n_tiles per model from the file), stress vs clean, at K0 "
             "and "
             "the model's compared K (control_ks of the file); diff of diffs = (stress K-K0) - (clean K-K0). "
             "Source: metrics main|A|2c|B/{stress,clean}/K*/blur/tile/all of e2_stress_regions.json (s11). "
             "Label: point estimates, no CI.")


def blur_table(runs):
    path = Path(runs) / ANALYSIS_DIR / "e2_stress_regions.json"
    headers = ["model", "K", "stress IoU K0", "stress IoU K", "stress K-K0", "clean IoU K0", "clean IoU K",
               "clean K-K0", "diff of diffs (stress - clean)", "n_tiles", "artifact"]
    st, res = read(path)
    if st != "ok":
        return headers, [[NA] + [NA if st == "missing" else f"error: {res}"[:80]] + [NA] * 8 + [str(path)]]
    rows = []
    for model, k in (dig(res, "control_ks") or {}).items():
        def iou(cond, kk, field="iou", model=model):
            return dig(res, "metrics", f"{model}/{cond}/K{kk}/blur/tile/all", field)
        d = lambda cond, k=k: (None if None in (iou(cond, k), iou(cond, 0))  # noqa: E731
                               else iou(cond, k) - iou(cond, 0))
        sd, cd = d("stress"), d("clean")
        signed = lambda v: NA if v is None else f"{v:+.4f}"  # noqa: E731
        rows.append([model, str(k), fmt(iou("stress", 0)), fmt(iou("stress", k)), signed(sd),
                     fmt(iou("clean", 0)), fmt(iou("clean", k)), signed(cd),
                     NA if sd is None or cd is None else signed(sd - cd),
                     fmt(iou("stress", k, "n_tiles")), str(path)])
    return headers, rows or [[NA] * (len(headers) - 1) + [str(path)]]


PIN_METRICS = ("road_iou", "cldice", "boundary_iou", "skeleton_precision")
PIN_DELTA = ("cldice", "boundary_iou", "road_iou", "quality")
PIN_MAIN = ("s11", "s12", "s13", "avgpool_s11", "avgpool_s12", "avgpool_s13")
PIN_KS = (1, 4)
PIN_CELLS = (4, 5, 10, 11)  # the (row mod 16, col mod 16) offsets tested for hole-pixel concentration
PIN_NOTE = ("fill16 = interior background components <= 16 px set to road; scored with the staff metric; "
            "raw = the submitted masks; fill256 is the same with <= 256 px (quality only). Overall = all dev "
            "tiles.")


def pinhole_tables(runs):
    """{"hole_def", "main", "delta", "offsets"} (header, rows) tables from <runs>/SWAP_DIR/pinholes.json."""
    path = Path(runs) / SWAP_DIR / "pinholes.json"
    st, res = read(path)
    run_names = list(dig(res, "runs") or {}) if st == "ok" else []
    names = [n for n in run_names] or [NA]

    def g(name, k, *keys):
        return dig(res, "runs", name, "K", str(k), *keys) if st == "ok" else None

    def cell(name, k, *keys, nd=4):
        return cell_of(st, res, "runs", name, "K", str(k), *keys, nd=nd)

    mh = (["run K", "holes<=16 px", "raw quality", "fill16 quality", "fill256 quality"]
          + [f"{v} {m}" for m in PIN_METRICS for v in ("raw", "fill16")] + ["check", "artifact"])
    mrows = []
    for name in names:
        ks = sorted(int(k) for k in (dig(res, "runs", name, "K") or {})) if st == "ok" else [None]
        for k in ks:
            if k is None:
                mrows.append([NA] * (len(mh) - 1) + [str(path)])
                continue
            chk = g(name, k, "report_check", "status")
            mrows.append([f"{name} K{k}", cell(name, k, "overall", "holes_le16"),
                          cell(name, k, "overall", "raw", "quality"),
                          cell(name, k, "overall", "fill16", "quality"),
                          cell(name, k, "overall", "fill256", "quality")]
                         + [cell(name, k, "overall", v, m) for m in PIN_METRICS for v in ("raw", "fill16")]
                         + [NA if chk is None else str(chk), str(path)])
    if st != "ok":
        mrows = [[blank(st, res)] + [NA] * (len(mh) - 2) + [str(path)]]
    dh = ["run"] + [f"{v} d {m}" for m in PIN_DELTA for v in ("raw", "fill16")] + ["artifact"]
    drows = []
    for name in (PIN_MAIN if st == "ok" else (NA,)):
        row = [name]
        for m in PIN_DELTA:
            for v in ("raw", "fill16"):
                a, b = g(name, PIN_KS[0], "overall", v, m), g(name, PIN_KS[1], "overall", v, m)
                row.append(NA if a is None or b is None else f"{b - a:+.4f}")
        drows.append(row + [str(path)])
    oh = ["run K", "hole px", "in {4,5,10,11}^2", "share", "artifact"]
    hist = g("s11", 4, "overall", "hole_px_hist16")
    try:
        tot = sum(sum(r) for r in hist)
        inn = sum(hist[r][c] for r in PIN_CELLS for c in PIN_CELLS)
        orow = ["s11 K4", str(tot), str(inn), f"{inn / tot:.4f}", str(path)]
    except (TypeError, IndexError, ZeroDivisionError):
        orow = [NA] * 4 + [str(path)]
    return {"hole_def": (NA if st != "ok" else fmt(dig(res, "hole_def"))), "main": (mh, mrows),
            "delta": (dh, drows), "offsets": (oh, [orow])}


H0_ROWS = (("H0 (dev_h0)", "dev_h0"),
           ("H0\u2032 (head retrained with refiner loss; cached-feature path, not scored through the staff "
            "evaluator)", "dev_h0_mix"))
H0_METRICS = ("quality", "road_iou", "cldice", "boundary_iou", "skeleton_precision", "skeleton_recall")


def baseline_table(runs):
    """H0 and H0' (dev_h0, dev_h0_mix of <runs>/H0_RUN/run.json metrics), point estimates."""
    path = Path(runs) / H0_RUN / "run.json"
    st, rec = read(path)
    return (["baseline", *H0_METRICS, "artifact"],
            [[label] + [cell_of(st, rec, "metrics", key, "overall", m) for m in H0_METRICS] + [str(path)]
             for label, key in H0_ROWS])


def params(model):
    """(trainable parameters, buffer elements)."""
    return (sum(p.numel() for p in model.parameters() if p.requires_grad),
            sum(b.numel() for b in model.buffers()))


def config_diff(runs, name, ref="refiner_v1_s11"):
    """Keys of run.json config differing between run name and ref (ignoring name, seed); None if unreadable"""
    (sa, a), (sb, b) = read(Path(runs) / name / "run.json"), read(Path(runs) / ref / "run.json")
    if sa != "ok" or sb != "ok" or "config" not in a or "config" not in b:
        return None
    ca, cb = a["config"], b["config"]
    return sorted(k for k in set(ca) | set(cb) if k not in ("name", "seed") and ca.get(k) != cb.get(k))


def param_table(runs):
    """Trainable parameters per variant, each built on CPU from its config as scripts/run_eval.py and
    unrolled.builder do (no checkpoint), with the encoder's feature channels."""
    ch = active_encoder.CHANNELS
    cfg = {"step_weights": [1.0], "p_k6": 0.0}
    models = {v: unrolled.builder({**cfg, "variant": v}, ch)() for v in unrolled.VARIANTS
              if v not in ("v2", "untied_v2")}  # both need "model"; per-arm params: SCREEN_RESULTS.md
    models["cap16"] = build_capb(ch, cap=16.0)  # control B / cap16k4 (cli/submission_rrquiroz)
    base = params(models["looped"])[0]
    diffs = {n: config_diff(runs, n) for n in ("refiner_v1_cap16k4_s11", "refiner_v1_capb_s11")}
    notes = {"cap16": "; ".join(f"config vs main s11, {n}: " + (NA if d is None else ", ".join(d) or "none")
                                for n, d in diffs.items()) + "; cap is a buffer, not a Parameter"}
    headers = ["variant", "trainable params", "buffer elements", "delta vs looped", "note", "built from"]
    rows = []
    for v, m in models.items():
        n, nb = params(m)
        src = "submission_rrquiroz.model.build_refiner(cap=16)" if v == "cap16" else f"unrolled.builder({v})"
        rows.append([v, str(n), str(nb), f"{n - base:+d}", notes.get(v, ""),
                     f"{src}, feature_channels={ch}, CPU, no checkpoint"])
    return headers, rows


def n_images(runs, name, key):
    """Tiles of a report["runs"] entry: number_of_images of eval_k{K}.json / eval_stress_k{K}.json."""
    kind, k = key.rsplit("_k", 1)
    f = Path(runs) / name / "eval_dev" / (f"eval_k{k}.json" if kind == "ordinary"
                                          else f"eval_stress_k{k}.json")
    st, rec = read(f)
    return dig(rec, "number_of_images") if st == "ok" else None


def staff_latency(runs, name, key):
    """(median of images[].seconds_with_trace_transfer, timing_note) from the staff pred dir run.json of a
    report["runs"] key (ordinary_k{K} -> pred_k{K}, stress_k{K} -> pred_stress_k{K}); (None, None) if absent.
    """
    kind, k = key.rsplit("_k", 1)
    sub = f"pred_k{k}" if kind == "ordinary" else f"pred_stress_k{k}"
    st, rec = read(Path(runs) / name / "eval_dev" / sub / "run.json")
    if st != "ok":
        return None, None
    secs = [im["seconds_with_trace_transfer"] for im in (dig(rec, "images") or [])
            if isinstance(im, dict) and im.get("seconds_with_trace_transfer") is not None]
    return (statistics.median(secs) if secs else None), dig(rec, "timing_note")


def compute_tables(runs):
    """(training table from run.json, per-pass eval table from report.json "runs", timing notes).

    median s/tile (staff) = median over tiles of the staff runner's images[].seconds_with_trace_transfer in
    pred_k{K}/run.json (model time incl. CPU trace transfer; the staff timing_note applies). wall s/tile =
    report seconds / n_tiles: the whole predict call (model load, image I/O, mask writing), secondary."""
    train_h = ["run", "train gpu_hours", "peak_cuda_gib", "peak_host_gib", "artifact"]
    eval_h = ["run", "pass", "median s/tile (staff)", "wall seconds", "peak MiB", "n_tiles", "wall s/tile",
              "eval gpu_hours", "artifact"]
    train, evals, notes = [], [], set()
    for name, _ in RUNS:
        st, rec = read(Path(runs) / name / "run.json")
        train.append([name] + [cell_of(st, rec, k) for k in ("gpu_hours", "peak_cuda_gib", "peak_host_gib")]
                     + [str(Path(runs) / name / "run.json")])
        st, rep = read(report_path(runs, name))
        entries = dig(rep, "runs") if st == "ok" else None
        if not entries:
            evals.append([name] + [blank(st, rep)] * 7 + [str(report_path(runs, name))])
            continue
        for key, v in entries.items():
            sec, peak, n = dig(v, "seconds"), dig(v, "peak_cuda_bytes"), n_images(runs, name, key)
            med, note = staff_latency(runs, name, key)
            if note:
                notes.add(note)
            evals.append([name, key, fmt(med, 5), fmt(sec), fmt(None if peak is None else peak / 2**20),
                          fmt(n), fmt(None if sec is None or not n else sec / n),
                          cell_of(st, rep, "gpu_hours"), str(report_path(runs, name))])
    return (train_h, train), (eval_h, evals), sorted(notes)


def md_table(table):
    headers, rows = table
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                      + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


def render(runs):
    gs = runlog.git_state()
    head = (f"Generated by scripts/results_tables.py from git {gs['git_head'][:7]} "
            f"(dirty={gs['git_dirty']}) on {datetime.date.today().isoformat()}; do not edit by hand")
    train, evals, timing_notes = compute_tables(runs)
    pin = pinhole_tables(runs)
    n = {arm: len(names) for arm, names in ARMS.items()}
    parts = [head, "", f"Runs directory: {runs}", "",
             "## 1. Per-run K table",
             "A = staff quality on the dev manifest. road_iou, cldice and boundary_iou are shown at K1 and "
             "K4 for every run. trained K = len(step_weights) of the run's training config (a run is "
             "outside its trained regime at any other K; A and B were trained at K=1). A K the run was "
             "not evaluated at is a not available cell. Score and stress A are at K4 (score is staff "
             "score.combine: null for ablated runs and runs without K 1, 2, 4 and stress K 4).", "",
             md_table(run_table(runs)), "",
             "## 1b. Baselines (H0, H0\u2032)",
             "Point estimates only, from " + H0_RUN + "/run.json metrics.", "",
             md_table(baseline_table(runs)), "",
             "## 2. Seeds: main vs avgpool",
             f"Seeds 11-13 per arm (n = {n['main']} seeds main, n = {n['avgpool']} seeds avgpool when all "
             "present; the n column is the count actually available). sd is the sample standard deviation "
             "(ddof = 1).", "", md_table(seed_table(runs)), "",
             "## 3. By domain (s11 runs)", "", md_table(domain_table(runs)), "",
             "## 3b. Strata (domain x empty first guess)",
             "empty first guess = the K=0 mask has no road pixel in the tile (pred_k0, label-free; as "
             "defined by scripts/strata.py). overall = all tiles. A@K is staff quality pooled over the "
             "stratum's tiles; an empty stratum or a K not evaluated is a not available cell.", "",
             md_table(strata_table(runs)), "",
             "## 4. Staff ablations on main s11",
             "Metrics come from eval_dev/eval_ablation_<name>.json (scripts/qsub/run_ablations.qsub); the "
             "ablation_<name>/ directories hold masks and run.json only.", "",
             md_table(ablation_table(runs)), "",
             "## 5. Analysis outputs",
             "point and ci95 (percentile bootstrap over tiles) as written by the producing script.", "",
             md_table(analysis_table(runs)), "", SINGLE_RUN_NOTE, "", sign_line(runs), "",
             "## 5b. Seed swap (main s11 / s12 / s13)",
             "Each row repeats a between-model contrast with main seed s12 or s13 in place of s11; the "
             "controls (A, B, 2c, untied, cap16k4) stay at s11. s11 files are in " + ANALYSIS_DIR + ", "
             "s12/s13 files in " + SWAP_DIR + " (…_s12.json, …_s13.json). sign holds = seeds whose point has "
             "the sign of the s11 point (reference); CI excludes 0 = seeds whose tile-bootstrap CI95 does "
             "not contain 0; both out of 3, a missing artifact counts as not holding "
             "(seeds available lists which exist). " + SINGLE_RUN_NOTE, "",
             md_table(seed_swap_table(runs)), "",
             "### E2 stress regions per main seed", "", md_table(e2_seed_table(runs)), "",
             "## 5c. E2 blur (whole-tile IoU)", BLUR_NOTE, "", md_table(blur_table(runs)), "",
             "## 5d. Pinhole artefact (raw vs hole-filled masks)",
             "Hole = " + pin["hole_def"] + ". " + PIN_NOTE, "", md_table(pin["main"]), "",
             f"### K{PIN_KS[0]} to K{PIN_KS[1]} change (value at K{PIN_KS[1]} minus K{PIN_KS[0]})", "",
             md_table(pin["delta"]), "",
             "### Hole-pixel offset concentration (main s11 K4)",
             "Share of hole pixels with (row mod 16, col mod 16) in {4,5,10,11} x {4,5,10,11}, from "
             "hole_px_hist16.", "", md_table(pin["offsets"]), "",
             "## 6. Parameters and compute", "### Trainable parameters", "", md_table(param_table(runs)), "",
             "### Training (run.json)", "", md_table(train), "",
             "### Evaluation (report.json runs)",
             "median s/tile (staff) is the median over tiles of images[].seconds_with_trace_transfer in "
             "pred_k{K}/run.json; staff timing_note: "
             + ("; ".join(f'"{t}"' for t in timing_notes) or f"{NA} (no pred run.json read)")
             + ". wall seconds is the whole predict call (model load, image I/O, mask writing), so "
             "wall s/tile = wall seconds / n_tiles carries that overhead and is a secondary column.", "",
             md_table(evals), ""]
    return "\n".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=paths.TEAM / "runs")
    p.add_argument("--doc", type=Path, default=_bootstrap.REPO / "docs" / "RESULTS_TABLES.md")
    a = p.parse_args(argv)
    text = render(a.runs)
    a.doc.parent.mkdir(parents=True, exist_ok=True)
    a.doc.write_text(text)
    print("RESULTS_TABLES_DONE", a.doc, {"not available": text.count(NA), "error": text.count("error:")})


if __name__ == "__main__":
    main()
