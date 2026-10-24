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


def metric_k(report):
    """K of the road_iou/cldice/boundary_iou columns: 4, else the run's own largest K, else None."""
    ks = ordinary_ks(report)
    return 4 if 4 in ks else (ks[-1] if ks else None)


def run_table(runs):
    loaded = {name: read(report_path(runs, name)) for name, _ in RUNS}
    ks = sorted({k for st, rep in loaded.values() if st == "ok" for k in ordinary_ks(rep)})
    headers = (["run", "role"] + [f"A@K{k}" for k in ks] + ["metric K", *METRICS, "stress A (K4)", "score",
               "variant", "ablation", "git_head", "git_dirty", "checkpoint_sha256", "artifact"])
    rows = []
    for name, role in RUNS:
        st, rep = loaded[name]
        mk = metric_k(rep) if st == "ok" else None
        sha, head = dig(rep, "checkpoint_sha256"), dig(rep, "git_head")
        variant = cell_of(st, rep, "variant")
        if variant == NA and dig(rep, "control") is not None:
            variant = f"{NA} (control={rep['control']})"
        rows.append([name, role]
                    + [cell_of(st, rep, "ordinary", str(k), "overall", "quality") for k in ks]
                    + [fmt(mk) if mk is not None else blank(st, rep)]
                    + [cell_of(st, rep, "ordinary", str(mk), "overall", m) if mk is not None
                       else blank(st, rep) for m in METRICS]
                    + [cell_of(st, rep, "stress", "overall", "quality"), cell_of(st, rep, "score", nd=3),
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
    headers = ["run", "urban K0", "rural K0", "urban K4", "rural K4", "artifact"]
    rows = []
    for name, _ in RUNS:
        if not name.endswith("_s11"):
            continue
        st, rep = read(report_path(runs, name))
        rows.append([name] + [cell_of(st, rep, "ordinary", str(k), "by_domain", d, "quality")
                              for k in (0, 4) for d in ("urban", "rural")] + [str(report_path(runs, name))])
    return headers, rows


def ablation_table(runs):
    """Staff ablations on main s11: metrics are eval_dev/eval_ablation_<name>.json (staff evaluate output of
    scripts/qsub/run_ablations.qsub); the ablation_<name>/ dirs hold masks and run.json, not metrics."""
    ev = Path(runs) / "refiner_v1_s11" / "eval_dev"
    names = sorted(set(ABLATIONS) | {p.name[len("ablation_"):] for p in ev.glob("ablation_*") if p.is_dir()}
                   | {p.stem[len("eval_ablation_"):] for p in ev.glob("eval_ablation_*.json")})
    st_main, main = read(report_path(runs, "refiner_v1_s11"))
    base = dig(main, "ordinary", "4", "overall", "quality") if st_main == "ok" else None
    headers = ["ablation", "quality", "quality - main K4", *METRICS, "n images", "note", "artifact"]
    rows = []
    for name in names:
        path = ev / f"eval_ablation_{name}.json"
        st, rec = read(path)
        q = dig(rec, "overall", "quality") if st == "ok" else None
        note = {"ok": "", "missing": f"no {path.name} (ablation_{name}/ holds masks only, if present)",
                "error": rec}[st]
        rows.append([name, cell_of(st, rec, "overall", "quality"),
                     NA if q is None or base is None else f"{q - base:+.4f}"]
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
    out = [an_row(path, key, res[key]["point"], *res[key]["ci95"], n, "A(4) - A(K) on the main dir")
           for key in ("A4_minus_A0", "A4_minus_A1") if key in res]
    for c in res.get("comparisons", []):
        out.append(an_row(path, f"A{c['k_main']}(main) - A{c['k_other']}(other)", c["point"], *c["ci95"], n,
                          f"other={_run_of(c['other_eval_dir'])}; same_ablation={c['same_ablation']}"))
    return out


def contrast_rows(path, res):
    ci = res.get("ci95") or [None, None]
    terms = " ".join(f"{'+' if t['sign'] > 0 else '-'}{_run_of(t['dir'])}:K{t['k']}" for t in res["terms"])
    return [an_row(path, f"{res.get('name') or Path(path).stem} [{res['metric']}]", res["point"], *ci,
                   res["n_tiles"],
                   f"{terms}; significant={res['significant']}; n_undefined={res['n_undefined']}")]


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


def analysis_table(runs):
    base = Path(runs)
    sources = ((base / ANALYSIS_DIR / "main_vs_controls_bootstrap.json", bootstrap_rows),
               (base / ANALYSIS_DIR / "e3_interaction.json", contrast_rows),
               (base / ANALYSIS_DIR / "e3_cap16_multistep.json", contrast_rows),
               (base / ANALYSIS_DIR / "e2_stress_regions.json", cells_rows),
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
    models = {v: unrolled.builder({**cfg, "variant": v}, ch)() for v in unrolled.VARIANTS}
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


def compute_tables(runs):
    """(training table from run.json, per-K eval table from report.json "runs").

    seconds is the wall time of the whole predict call (model and encoder load, image I/O, mask writing),
    so seconds per tile = seconds / n_tiles is a whole-pass figure, not model-only latency."""
    train_h = ["run", "train gpu_hours", "peak_cuda_gib", "peak_host_gib", "artifact"]
    eval_h = ["run", "pass", "seconds", "peak MiB", "n_tiles", "seconds per tile", "eval gpu_hours",
              "artifact"]
    train, evals = [], []
    for name, _ in RUNS:
        st, rec = read(Path(runs) / name / "run.json")
        train.append([name] + [cell_of(st, rec, k) for k in ("gpu_hours", "peak_cuda_gib", "peak_host_gib")]
                     + [str(Path(runs) / name / "run.json")])
        st, rep = read(report_path(runs, name))
        entries = dig(rep, "runs") if st == "ok" else None
        if not entries:
            evals.append([name] + [blank(st, rep)] * 6 + [str(report_path(runs, name))])
            continue
        for key, v in entries.items():
            sec, peak, n = dig(v, "seconds"), dig(v, "peak_cuda_bytes"), n_images(runs, name, key)
            evals.append([name, key, fmt(sec), fmt(None if peak is None else peak / 2**20),
                          fmt(n), fmt(None if sec is None or not n else sec / n),
                          cell_of(st, rep, "gpu_hours"), str(report_path(runs, name))])
    return (train_h, train), (eval_h, evals)


def md_table(table):
    headers, rows = table
    esc = lambda c: str(c).replace("|", "\\|")  # noqa: E731
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
                      + ["| " + " | ".join(esc(c) for c in r) + " |" for r in rows])


def render(runs):
    gs = runlog.git_state()
    head = (f"Generated by scripts/results_tables.py from git {gs['git_head'][:7]} "
            f"(dirty={gs['git_dirty']}) on {datetime.date.today().isoformat()}; do not edit by hand")
    train, evals = compute_tables(runs)
    n = {arm: len(names) for arm, names in ARMS.items()}
    parts = [head, "", f"Runs directory: {runs}", "",
             "## 1. Per-run K table",
             "A = staff quality on the dev manifest. road_iou, cldice and boundary_iou are read at the K "
             "named in the metric K column (4, else the run's own largest K). A K the run was not evaluated "
             "at is a not available cell. Score is staff score.combine (null for ablated runs and runs "
             "without K 1, 2, 4 and stress K 4).", "", md_table(run_table(runs)), "",
             "## 2. Seeds: main vs avgpool",
             f"Seeds 11-13 per arm (n = {n['main']} seeds main, n = {n['avgpool']} seeds avgpool when all "
             "present; the n column is the count actually available). sd is the sample standard deviation "
             "(ddof = 1).", "", md_table(seed_table(runs)), "",
             "## 3. By domain (s11 runs)", "", md_table(domain_table(runs)), "",
             "## 4. Staff ablations on main s11",
             "Metrics come from eval_dev/eval_ablation_<name>.json (scripts/qsub/run_ablations.qsub); the "
             "ablation_<name>/ directories hold masks and run.json only.", "",
             md_table(ablation_table(runs)), "",
             "## 5. Analysis outputs",
             "point and ci95 (percentile bootstrap over tiles) as written by the producing script.", "",
             md_table(analysis_table(runs)), "",
             "## 6. Parameters and compute", "### Trainable parameters", "", md_table(param_table(runs)), "",
             "### Training (run.json)", "", md_table(train), "",
             "### Evaluation (report.json runs)",
             "seconds is the wall time of the whole predict call including model load and image I/O; seconds "
             "per tile = seconds / n_tiles.", "", md_table(evals), ""]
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
