#!/usr/bin/env python3
"""Arm `cdrop` (training-only residual dropout in the core, roadseg/core_dropout.py): config, check, verdict.

  config   the arm's training config = a control run's recorded config + "core_dropout": {"p": p} (+ the
           given val_every / stop_epoch), minus the keys train_refiner adds to run.json itself. The arm then
           differs from its control in exactly the keys this command sets.
  check    the GPU pre-check (scripts/qsub/cdrop_check.qsub): one epoch each at p = 0 and p > 0 from the
           arm's control config. Passes iff (1) both runs' configs equal the control's except for the keys
           the check sets, so encoder and baseline file are the control's; (2) both runs drew the control's
           K at every logged step (data order and schedule draws are seed-paired with the control); (3) the
           p = 0 losses equal the control's bit for bit at the first EARLY_STEPS logged steps (0 and 50):
           today's code, data and initialisation reproduce the control before GPU nondeterminism (Lovasz
           backward has no deterministic kernel) has compounded; (4) the p > 0 loss differs from the
           control's at step 0, the first forward pass before any update, where (3) makes the p = 0 run
           bit-exact: the hooks change the forward. Later steps are reported, not judged.
           History (both changes made after seeing check data, approved by tblst800):
           - until 2026-11-17: (3) p = 0 within 1e-3 relative at every logged step; (4) p > 0 differs by more
             than a fixed 1e-2 after step 0. Check 8710792 (p = 0.1) failed (4) at 8.4e-3 with 2.7e-5 noise.
           - 2026-11-17 to 2026-11-19: (4) became 10x the p = 0 run's largest difference (floor 1e-5). Check
             8755570 (p = 0.5) then failed (3): its p = 0 run was bit-exact at steps 0 and 50, ~1e-5 up to
             step 200, then jumped to 3.9e-3 at step 250 (GPU nondeterminism amplified), which also raised the
             bar of (4) above the dropout run's 3.1e-2. A whole-epoch tolerance judges how far the noise
             grows, not whether the code reproduces the control, so (3) and (4) now judge the early steps,
             where all three checks so far were bit-exact at p = 0 and every p > 0 run differed at step 0.
  verdict  the pre-registered decision (experiments/cdrop_core_dropout_tblst800.md) from eval_dev/report.json
           of the arm and reference seeds: s11 promotion gate, seed-paired d_s and the 3/3 rule, the
           removable bar, loop gain G = A(4) - A(1) and A(8) - A(4) (report only), and the seed-11 dev curve
           against a validated reference curve. Report only, added 2026-11-18 after the p = 0.1 seed-11
           result (for the p = 0.3 arm's prediction; the decision is unchanged): d_s split into the four
           leaderboard components, arm - reference quality per domain and K, and the epoch-mean training loss
           against the reference curve. Since 2026-11-23 (KL-149 (6)) a seed 11 below the bar gives "dropped
           at s11" even when seeds 12 and 13 are present, as the pinned rule says, and the three-seed rule
           is reported beside it as `three_seed_rule`; before, `verdict` applied the three-seed rule whenever
           all three seeds were present (the p = 0.5 arm's JSON reads "fails" for that reason).
Every command writes JSON (--out) and prints one summary line.
"""
import argparse
import json
import math
from pathlib import Path

SEEDS = (11, 12, 13)
MARGIN = 0.25  # D018 promotion / removable margin in score points (scripts/screen.py margin())
SEED_FLOOR = 0.50  # D021/D026 removable bar: no seed below the reference by more than this
RUN_ONLY_KEYS = ("overfit", "max_steps", "encoder", "baseline_sha256")  # added by train_refiner to run.json
EARLY_STEPS = 2  # check: the first logged steps (0 and 50) on which the p = 0 run must be bit-exact
SCORE_PARTS = (("A1", "ordinary", 1, 0.2), ("A2", "ordinary", 2, 0.2), ("A4", "ordinary", 4, 0.4),
               ("stress_A4", "stress_by_k", 4, 0.2))  # the staff leaderboard_score (cli/metrics.py)


def _read(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- config

def make_config(control_cfg, p, name, val_every=None, stop_epoch=None):
    """The arm config: the control's config without RUN_ONLY_KEYS, with name, core_dropout p and the
    optional val_every / stop_epoch. ValueError if the control already sets core_dropout."""
    if "core_dropout" in control_cfg:
        raise ValueError("the control config already sets core_dropout: start from a plain control run")
    cfg = {k: v for k, v in control_cfg.items() if k not in RUN_ONLY_KEYS}
    cfg.update({"name": name, "core_dropout": {"p": p}})
    if val_every is not None:
        cfg["val_every"] = val_every
    if stop_epoch is not None:
        cfg["stop_epoch"] = stop_epoch
    return dict(sorted(cfg.items()))


def config_diff(a, b):
    """{key: (a value, b value)} for every key whose value differs (absent = None)."""
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


# ---------------------------------------------------------------- check

def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def compare_logs(run_log, control_log):
    """Per logged step of `run_log`: (step, k equal, relative loss difference to the control). ValueError if
    the control did not log one of those steps."""
    ctl = {e["step"]: e for e in control_log}
    missing = [e["step"] for e in run_log if e["step"] not in ctl]
    if missing:
        raise ValueError(f"control did not log steps {missing}")
    return [(e["step"], e["k"] == ctl[e["step"]]["k"], _rel(e["loss"], ctl[e["step"]]["loss"]))
            for e in run_log]


def check(control_run, p0_run, pdrop_run, allowed_keys=("name", "core_dropout", "stop_epoch")):
    """The four pre-check conditions (module docstring) on run directories; returns the result dict."""
    ctl_cfg = _read(Path(control_run) / "run.json")["config"]
    ctl_log = _read(Path(control_run) / "loss_log.json")
    out = {"control": str(control_run), "rule": "early steps (2026-11-19)", "early_steps": EARLY_STEPS}
    ok = True
    for label, run in (("p0", p0_run), ("pdrop", pdrop_run)):
        rec = _read(Path(run) / "run.json")
        diff = {k: v for k, v in config_diff(ctl_cfg, rec["config"]).items() if k not in allowed_keys}
        rows = compare_logs(_read(Path(run) / "loss_log.json"), ctl_log)
        k_ok = all(same_k for _, same_k, _ in rows)
        early = rows[:EARLY_STEPS]
        step0 = rows[0][2] if rows and rows[0][0] == 0 else None
        if label == "p0":
            loss_ok = len(early) == EARLY_STEPS and all(r == 0.0 for _, _, r in early)
        else:
            loss_ok = step0 is not None and step0 > 0.0
        out[label] = {"run": str(run), "core_dropout": rec["config"].get("core_dropout"),
                      "unexpected_config_diff": diff, "steps": [s for s, _, _ in rows], "k_match": k_ok,
                      "early_steps": [s for s, _, _ in early],
                      "early_rel_loss_diff": [r for _, _, r in early],
                      "step0_rel_loss_diff": step0, "loss_ok": loss_ok,
                      "max_rel_loss_diff": max((r for _, _, r in rows), default=None),  # report only
                      "max_rel_loss_diff_after_step0": max((r for s, _, r in rows if s > 0), default=None),
                      "gpu_hours": rec.get("gpu_hours"), "peak_cuda_gib": rec.get("peak_cuda_gib"),
                      "git": rec["segments"][-1]}
        ok = ok and not diff and k_ok and loss_ok and len(rows) >= EARLY_STEPS
    out["pass"] = ok
    return out


# ---------------------------------------------------------------- verdict

def quality(report, k):
    return float(report["ordinary"][str(k)]["overall"]["quality"])


def score_parts(arm_report, ref_report):
    """Report only: each leaderboard component's share of d_s, 100 * weight * (arm - ref quality); the four
    sum to d_s. None if a report lacks a component."""
    try:
        return {name: 100 * w * (float(arm_report[cond][str(k)]["overall"]["quality"])
                                 - float(ref_report[cond][str(k)]["overall"]["quality"]))
                for name, cond, k, w in SCORE_PARTS}
    except KeyError:
        return None


def domain_diffs(arm_report, ref_report):
    """Report only: {domain: {K: arm - ref quality}} on the ordinary condition, where both reports have it."""
    out = {}
    for k in sorted(arm_report["ordinary"], key=int):
        ref_dom = ref_report["ordinary"].get(k, {}).get("by_domain", {})
        for dom, m in arm_report["ordinary"][k].get("by_domain", {}).items():
            if dom in ref_dom:
                out.setdefault(dom, {})[int(k)] = float(m["quality"]) - float(ref_dom[dom]["quality"])
    return out


def seed_row(arm_report, ref_report):
    """Seed-paired numbers of one seed: scores, d_s, A(K), loop gain G = A4 - A1 and A8 - A4; report only:
    d_s per score component and the per-domain quality differences."""
    row = {"arm_score": float(arm_report["score"]), "ref_score": float(ref_report["score"])}
    row["d_s"] = row["arm_score"] - row["ref_score"]
    for who, rep in (("arm", arm_report), ("ref", ref_report)):
        ks = sorted(int(k) for k in rep["ordinary"])
        row[f"{who}_A"] = {k: quality(rep, k) for k in ks}
        row[f"{who}_G"] = quality(rep, 4) - quality(rep, 1)
        if 8 in ks:
            row[f"{who}_A8_minus_A4"] = quality(rep, 8) - quality(rep, 4)
    row["d_G"] = row["arm_G"] - row["ref_G"]
    row["d_s_parts"] = score_parts(arm_report, ref_report)
    row["d_A_by_domain"] = domain_diffs(arm_report, ref_report)
    return row


def decide(rows, ref_scores):
    """rows {seed: seed_row}, ref_scores {seed: score} (all of SEEDS) -> the pinned decision."""
    if set(ref_scores) != set(SEEDS):
        raise ValueError(f"the reference needs scores for seeds {SEEDS}, got {sorted(ref_scores)}")
    thr = sum(ref_scores.values()) / len(SEEDS) - MARGIN
    out = {"promotion_threshold": thr}
    if 11 in rows:
        out["s11_promoted"] = rows[11]["arm_score"] >= thr
    if set(rows) == set(SEEDS):
        ds = [rows[s]["d_s"] for s in SEEDS]
        mean = sum(ds) / len(ds)
        out.update({"mean_d_s": mean, "seeds_d_s_positive": sum(d > 0 for d in ds),
                    "seeds_G_above_ref": sum(rows[s]["d_G"] > 0 for s in SEEDS)})
        if all(d > 0 for d in ds):
            out["three_seed_rule"] = "not excluded"
        elif mean >= -MARGIN and min(ds) >= -SEED_FLOOR:
            out["three_seed_rule"] = "removable (not worse, no gain)"
        else:
            out["three_seed_rule"] = "fails"
    # the seed-11 gate decides first, also when seeds 12 and 13 ran before it (three_seed_rule: report only)
    if out.get("s11_promoted") is False:
        out["verdict"] = "dropped at s11"
    else:
        out["verdict"] = out.get("three_seed_rule", "incomplete")
    return out


def curve(arm_epoch_log, ref_epoch_log):
    """Per common epoch: arm a_k4 - reference a_k4; plus each curve's best epoch and the arm's drop from its
    best epoch to its last; report only: arm - reference epoch-mean training loss per common epoch."""
    ref = {e["epoch"]: e["a_k4"] for e in ref_epoch_log}
    arm = {e["epoch"]: e["a_k4"] for e in arm_epoch_log}
    common = sorted(set(arm) & set(ref))
    def best(c):  # ties: the earlier epoch, as train.best_entry
        return max(c, key=lambda e: (c[e], -e))
    last = max(arm)
    arm_tl = {e["epoch"]: e["train_loss"] for e in arm_epoch_log if "train_loss" in e}
    ref_tl = {e["epoch"]: e["train_loss"] for e in ref_epoch_log if "train_loss" in e}
    tl_diff = {e: arm_tl[e] - ref_tl[e] for e in common if e in arm_tl and e in ref_tl}
    return {"diff_by_epoch": {e: arm[e] - ref[e] for e in common},
            "arm_best_epoch": best(arm), "arm_best_a_k4": arm[best(arm)],
            "ref_best_epoch": best(ref), "ref_best_a_k4": ref[best(ref)],
            "arm_last_epoch": last, "arm_last_minus_best": arm[last] - arm[best(arm)],
            "train_loss_diff_by_epoch": tl_diff,
            "train_loss_epochs_above_ref": sum(d > 0 for d in tl_diff.values())}


def verdict(runs, arm, ref, curve_ref=None):
    """runs: the runs directory; arm / ref: run-name patterns with {seed}; curve_ref: a validated run."""
    runs = Path(runs)
    report = lambda name: runs / name / "eval_dev" / "report.json"  # noqa: E731
    ref_scores = {s: float(_read(report(ref.format(seed=s)))["score"]) for s in SEEDS}
    rows, prov = {}, {}
    for s in SEEDS:
        if report(arm.format(seed=s)).exists():
            rows[s] = seed_row(_read(report(arm.format(seed=s))), _read(report(ref.format(seed=s))))
            rec = _read(runs / arm.format(seed=s) / "run.json")
            prov[s] = {"segments": rec["segments"], "gpu_hours": rec.get("gpu_hours"),
                       "peak_cuda_gib": rec.get("peak_cuda_gib"),
                       "core_dropout": rec["config"].get("core_dropout"),
                       "eval_gpu_hours": _read(report(arm.format(seed=s))).get("gpu_hours")}
    out = {"arm": arm, "ref": ref, "ref_scores": ref_scores, "seeds": rows, "provenance": prov,
           "decision": decide(rows, ref_scores)}
    log = runs / arm.format(seed=11) / "epoch_log.json"
    if curve_ref is not None and log.exists():
        out["curve_s11"] = {"ref": curve_ref, **curve(_read(log), _read(runs / curve_ref / "epoch_log.json"))}
    return out


# ---------------------------------------------------------------- CLI

def _finite(obj):
    """JSON without NaN/inf (they are not JSON); int dict keys become strings as json does."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: _finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite(v) for v in obj]
    return obj


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--from-run", required=True, help="control run directory (its run.json config)")
    c.add_argument("--p", type=float, required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--val-every", type=int)
    c.add_argument("--stop-epoch", type=int)
    k = sub.add_parser("check")
    k.add_argument("--control", required=True)
    k.add_argument("--p0", required=True)
    k.add_argument("--pdrop", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--runs", required=True)
    v.add_argument("--arm", required=True, help="run-name pattern with {seed}")
    v.add_argument("--ref", required=True, help="run-name pattern with {seed}")
    v.add_argument("--curve-ref", help="a run with epoch_log.json (val_every 1) to compare the s11 curve to")
    for s in (c, k, v):
        s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "config":
        control = _read(Path(a.from_run) / "run.json")["config"]
        res = make_config(control, a.p, a.name, a.val_every, a.stop_epoch)
        line = f"CDROP_CONFIG {a.out} p={a.p}"
    elif a.cmd == "check":
        res = check(a.control, a.p0, a.pdrop)
        fmt = lambda x: "none" if x is None else f"{x:.2e}"  # noqa: E731
        line = (f"CDROP_CHECK {'PASS' if res['pass'] else 'FAIL'} "
                f"p0 steps {res['p0']['early_steps']} "
                f"rel={[fmt(r) for r in res['p0']['early_rel_loss_diff']]} (needs all 0); "
                f"pdrop step0 rel={fmt(res['pdrop']['step0_rel_loss_diff'])} (needs > 0); "
                f"report only: p0 max {fmt(res['p0']['max_rel_loss_diff'])}, "
                f"pdrop max {fmt(res['pdrop']['max_rel_loss_diff'])}")
    else:
        res = verdict(a.runs, a.arm, a.ref, a.curve_ref)
        line = f"CDROP_VERDICT {json.dumps(_finite(res['decision']))}"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(_finite(res), indent=1) + "\n")
    print(line, flush=True)
    return 0 if a.cmd != "check" or res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
