#!/usr/bin/env python3
"""T10 cross-validation table: reads <runs>/cv5_<arm>_r<k>/eval_cv/report.json (scripts/qsub/screen_run.qsub
on a `screen.py cv-manifest`), prints a table and writes JSON.

Usage: cv_table.py [--runs DIR] [--arms a,b,c] [--out PATH]

Per candidate: the staff score of each scored fold, the CV score (unweighted mean of the 5 fold scores;
folds hold 829-874 tiles, so this is not the pooled score over 4191 tiles), the per-domain K4 quality and the
stress K4 quality, each as a per-fold value and a 5-fold mean. Per candidate pair (a - b): the per-fold
difference of the staff score, its mean over the folds both candidates have, the SE of that mean
(sd / sqrt(n), n >= 2) and n.

A fold whose report is absent, unreadable, scoreless, or names another fold's manifest or baseline is the
typed state MISSING (never 0) with its reason in `state`; one missing fold makes every 5-fold mean MISSING; a
paired difference is computed only on folds both candidates have, and says which (`folds`, `complete`). In the
JSON a MISSING value is null.
"""
import argparse
import enum
import itertools
import json
import statistics
import sys
from pathlib import Path

try:
    from scripts import _bootstrap, screen
    from scripts.results_tables import dig, read
except ImportError:
    import _bootstrap
    import screen
    from results_tables import dig, read

_ = _bootstrap
ROUNDS = tuple(range(5))
DOMAINS = ("urban", "rural")


class Missing(enum.Enum):
    """A fold value that does not exist (see `state` for why). Never a number."""
    MISSING = "missing"


MISSING = Missing.MISSING


def _num(v):
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else MISSING


def load_fold(runs, arm, k):
    """(state, values) of one round: state ok | missing | error | wrong_fold | no_score."""
    blank = {"score": MISSING, "k4": dict.fromkeys(DOMAINS, MISSING), "stress_k4": MISSING}
    state, rep = read(Path(runs) / screen.cv_run_name(arm, k) / screen.CV_EVAL / "report.json")
    if state != "ok":
        return state, blank
    # the eval must be of fold k: its manifest and baseline file names are the round's
    if (Path(str(rep.get("manifest"))).name != screen.cv_fold_manifest_path(k).name
            or Path(str(rep.get("baseline"))).name != screen.cv_baseline_path(k).name):
        return "wrong_fold", blank
    score = _num(rep.get("score"))
    return ("ok" if score is not MISSING else "no_score"), {
        "score": score,
        "k4": {d: _num(dig(rep, "ordinary", "4", "by_domain", d, "quality")) for d in DOMAINS},
        "stress_k4": _num(dig(rep, "stress", "overall", "quality"))}


def _mean_all(vals):
    """Mean of all values, MISSING if any is missing."""
    return MISSING if any(v is MISSING for v in vals) else statistics.fmean(vals)


def candidate(runs, arm, rounds=ROUNDS):
    folds = {k: load_fold(runs, arm, k) for k in rounds}
    score = {k: v["score"] for k, (_, v) in folds.items()}
    k4 = {d: {k: v["k4"][d] for k, (_, v) in folds.items()} for d in DOMAINS}
    stress = {k: v["stress_k4"] for k, (_, v) in folds.items()}
    return {"state": {k: s for k, (s, _) in folds.items()}, "score": score,
            "n_folds": sum(v is not MISSING for v in score.values()),
            "cv_score": _mean_all(list(score.values())),
            "k4_quality": k4, "k4_quality_mean": {d: _mean_all(list(k4[d].values())) for d in DOMAINS},
            "stress_k4": stress, "stress_k4_mean": _mean_all(list(stress.values()))}


def paired(a, b):
    """Per-fold a - b of the staff score; mean and SE over the folds both have."""
    d = {k: (a["score"][k] - b["score"][k] if MISSING not in (a["score"][k], b["score"][k]) else MISSING)
         for k in a["score"]}
    folds = [k for k, v in d.items() if v is not MISSING]
    vals = [d[k] for k in folds]
    return {"d": d, "folds": folds, "n": len(vals), "complete": len(vals) == len(d),
            "mean": statistics.fmean(vals) if vals else MISSING,
            "se": statistics.stdev(vals) / len(vals) ** 0.5 if len(vals) >= 2 else MISSING}


def aggregate(runs, arms, rounds=ROUNDS):
    cands = {a: candidate(runs, a, rounds) for a in arms}
    return {"runs": str(runs), "rounds": list(rounds), "candidates": cands,
            "pairs": {f"{a} - {b}": paired(cands[a], cands[b]) for a, b in itertools.combinations(arms, 2)}}


def to_json(obj):
    """MISSING -> null; int dict keys -> str."""
    if obj is MISSING:
        return None
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_json(v) for v in obj]
    return obj


def _cell(v, nd=3, sign=False):
    return "missing" if v is MISSING else f"{v:{'+' if sign else ''}.{nd}f}"


def render(res):
    rounds = res["rounds"]
    out = ["# arm\t" + "\t".join(f"fold{k}" for k in rounds)
           + "\tCV\tn\turban_K4\trural_K4\tstress_K4"]
    for arm, c in res["candidates"].items():
        out.append("\t".join([arm, *(_cell(c["score"][k]) if c["score"][k] is not MISSING else c["state"][k]
                                     for k in rounds), _cell(c["cv_score"]), str(c["n_folds"]),
                              *(_cell(c["k4_quality_mean"][d], 4) for d in DOMAINS),
                              _cell(c["stress_k4_mean"], 4)]))
    out.append("# pair (a - b)\t" + "\t".join(f"d{k}" for k in rounds) + "\tmean\tSE\tn\tcomplete")
    for name, p in res["pairs"].items():
        out.append("\t".join([name, *(_cell(p["d"][k], sign=True) for k in rounds),
                              _cell(p["mean"], sign=True), _cell(p["se"]), str(p["n"]), str(p["complete"])]))
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=screen.RUNS)
    p.add_argument("--arms", default=",".join(screen.CV_ARMS))
    p.add_argument("--out", type=Path, default=screen.RUNS / "cv5_table.json")
    a = p.parse_args(argv)
    arms = screen._select(screen._list(a.arms))
    res = aggregate(a.runs, arms)
    print(render(res))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(to_json(res), indent=2, allow_nan=False) + "\n")
    print(f"# wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
