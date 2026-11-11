"""Confidence probe (no training): how far from the threshold are the errors, per loop step K = 0..8.

For a checkpoint run through the real eval path (staff loop on whole dev images, one at a time, the baseline
loader wrapped in RGBFeatures when the run's config has v2 rgb_readout, exactly as scripts/run_eval.py
--variant v2 builds it), at every step k and per domain this counts the false-negative and false-positive
valid pixels (valid = label != 0, road = label 3, predicted road = sigmoid(logit) >= 0.5 as the staff mask)
by |logit| in [0,1), [1,4), [4,8), [8,inf), and the median |logit| of the true-positive and true-negative
pixels. The step-t update is previous + 4 * tanh(delta / 4) (cli/submission/v2.py), so an error at |logit| < 4
can be flipped in one step and one at >= 8 needs at least two. The medians come from a 0.01-wide histogram
of |logit| (values above 64 share the last bin): a bin centre, not an exact order statistic.

Guard: for K in 0, 1, 2, 4, 8 the quality (staff metrics.summarize on the pooled counts) overall and per
domain, and the valid-pixel count, must equal the checkpoint's eval_dev/report.json (ordinary K) to 1e-6;
otherwise the probe aborts and writes no JSON (the features or the loop differ from the real eval path).

Usage: logit_flip_probe.py [--checkpoint CKPT] [--train-run run.json] [--report report.json]
       [--manifest splits/manifests/dev.json] [--out OUT.json] [--limit N, smoke only: skips the guard]
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # as cli/predict.py, before torch

try:
    from scripts import _bootstrap  # noqa: F401  (repo root and cli/ on sys.path; a module in tests)
except ImportError:
    import _bootstrap  # noqa: F401
import numpy as np
import torch
from common import load_manifest, read_json, write_json  # staff
from metrics import Counts, image_counts, summarize  # staff
from PIL import Image

from roadseg import runlog
from roadseg.paths import TEAM

DEFAULT_RUN = TEAM / "runs" / "v2s_w4_rgb_enrich_color_s11"
DEFAULT_OUT = TEAM / "probes" / "w5_philipp" / "logit_flippability.json"
STEPS = 8
GUARD_KS = (0, 1, 2, 4, 8)
GUARD_TOL = 1e-6
EDGES = (0.0, 1.0, 4.0, 8.0)  # bin i = [EDGES[i], EDGES[i + 1]), the last one to infinity
BIN_NAMES = ("[0,1)", "[1,4)", "[4,8)", "[8,inf)")
HIST_RES, HIST_MAX = 0.01, 64.0
N_HIST = int(HIST_MAX / HIST_RES)
DOMAINS = ("urban", "rural")


class GuardMismatch(Exception):
    """The probe's quality differs from report.json: it did not run the eval path."""


def tile_counts(logits, prob, labels):
    """Counts of one tile at one step. logits, prob: float32 [H, W] (prob = sigmoid(logits) as the staff
    mask uses it); labels: int [H, W]. {"fn": [4], "fp": [4], "tp": hist, "tn": hist}: fn / fp pixel counts
    per |logit| bin, tp / tn histograms (N_HIST int64 bins) of |logit|. Label 0 pixels are in none."""
    valid, road = labels != 0, labels == 3
    pred = prob >= 0.5
    a = np.abs(logits)
    bin_of = np.digitize(a, EDGES[1:])  # 0..3: [0,1) [1,4) [4,8) [8,inf)
    cell = np.minimum((a / HIST_RES).astype(np.int64), N_HIST - 1)

    def bins(sel):
        return np.bincount(bin_of[sel], minlength=len(BIN_NAMES)).astype(np.int64)

    def hist(sel):
        return np.bincount(cell[sel], minlength=N_HIST).astype(np.int64)

    return {"fn": bins(valid & road & ~pred), "fp": bins(valid & ~road & pred),
            "tp": hist(valid & road & pred), "tn": hist(valid & ~road & ~pred)}


def empty_acc():
    return {"fn": np.zeros(len(BIN_NAMES), np.int64), "fp": np.zeros(len(BIN_NAMES), np.int64),
            "tp": np.zeros(N_HIST, np.int64), "tn": np.zeros(N_HIST, np.int64)}


def add_acc(acc, c):
    for key in acc:
        acc[key] += c[key]


def hist_median(hist):
    """Lower median of |logit| as the centre of the histogram bin holding it; None for an empty histogram."""
    n = int(hist.sum())
    if n == 0:
        return None
    cell = int(np.searchsorted(np.cumsum(hist), (n + 1) // 2))
    return (cell + 0.5) * HIST_RES


def summarize_acc(acc):
    out = {}
    for key in ("fn", "fp"):
        n = int(acc[key].sum())
        out[f"n_{key}"] = n
        out[f"{key}_counts"] = [int(x) for x in acc[key]]
        out[f"{key}_frac"] = [int(x) / n for x in acc[key]] if n else None
    for key in ("tp", "tn"):
        out[f"n_{key}"] = int(acc[key].sum())
        out[f"{key}_median_abs_logit"] = hist_median(acc[key])
    return out


def check_guard(counts, report, ks=GUARD_KS, tol=GUARD_TOL):
    """counts: {k: {"all" | domain: staff Counts}} pooled by the probe. Compares quality (summarize) and the
    valid-pixel count with report["ordinary"][str(k)]; raises GuardMismatch on any difference above `tol`
    (or a K / domain the report lacks). Returns {k: {group: |quality difference|}} when all agree."""
    diffs, bad = {}, []
    for k in ks:
        rep = report["ordinary"].get(str(k))
        if rep is None:
            bad.append(f"K={k}: not in report.json (has {sorted(report['ordinary'])})")
            continue
        for group, c in counts[k].items():
            want = rep["overall"] if group == "all" else rep["by_domain"].get(group)
            if want is None:
                bad.append(f"K={k} {group}: not in report.json")
                continue
            got = summarize(c)
            d = abs(got["quality"] - want["quality"])
            diffs.setdefault(k, {})[group] = d
            if d > tol or got["counts"]["valid"] != want["counts"]["valid"]:
                bad.append(f"K={k} {group}: probe quality {got['quality']!r} valid "
                           f"{got['counts']['valid']} vs report {want['quality']!r} valid "
                           f"{want['counts']['valid']} (|diff| {d:.3g})")
    if bad:
        raise GuardMismatch(f"probe does not reproduce report.json (tolerance {tol:g}):\n  "
                            + "\n  ".join(bad))
    return diffs


def print_table(result):
    print("step k | domain | n_FN  FN% in |logit| " + " ".join(BIN_NAMES) + " | n_FP  FP% " +
          " ".join(BIN_NAMES) + " | median |logit| TP / TN")
    for k in range(STEPS + 1):
        for dom in (*DOMAINS, "all"):
            r = result["steps"][str(k)][dom]
            pct = lambda f: " ".join(f"{100 * x:5.1f}" for x in f) if f else "  n/a"  # noqa: E731
            med = lambda m: "n/a" if m is None else f"{m:.2f}"  # noqa: E731
            print(f"{k:6d} | {dom:6s} | {r['n_fn']:10d} {pct(r['fn_frac'])} | "
                  f"{r['n_fp']:10d} {pct(r['fp_frac'])} | "
                  f"{med(r['tp_median_abs_logit'])} / {med(r['tn_median_abs_logit'])}")


def build_loader(train_cfg, baseline, device):
    """The baseline adapter of scripts/run_eval.py evaluate_all for --variant v2: the active encoder's
    loader, wrapped in RGBFeatures when the config's v2 options have rgb_readout."""
    from submission.v2 import RGBFeatures

    from roadseg import active_encoder
    base = active_encoder.load_baseline(baseline, device)
    return RGBFeatures(base) if (train_cfg.get("v2") or {}).get("rgb_readout") else base


@torch.inference_mode()
def logit_trace(base, model, image):
    """Logits [1, 1, H, W] for steps 0..STEPS: the loop of cli/predict.py predict_tensor (no ablation)."""
    features, initial = base(image)
    current = initial.clone()
    trace = [current]
    state = model.initialize(features.clone(), initial.clone())
    for _ in range(STEPS):
        state, current = model.step(features.clone(), state, current.clone())
        trace.append(current)
    return trace


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, default=str(DEFAULT_RUN / "refiner_ema.safetensors"))
    p.add_argument("--train-run", type=str, default=None, help="run.json of the training run "
                   "(default: run.json next to the checkpoint)")
    p.add_argument("--report", type=str, default=None, help="eval_dev/report.json to reproduce "
                   "(default: eval_dev/report.json next to the checkpoint)")
    p.add_argument("--manifest", type=str, default="splits/manifests/dev.json")
    p.add_argument("--baseline", type=str, default=None, help="default: the active encoder's baseline file")
    p.add_argument("--out", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None, help="first N dev tiles (smoke; skips the guard)")
    a = p.parse_args(argv)
    from safetensors.torch import load_file

    from roadseg import active_encoder
    from roadseg.v2 import build_v2
    run_dir = Path(a.checkpoint).parent
    train_run = Path(a.train_run) if a.train_run else run_dir / "run.json"
    report_path = Path(a.report) if a.report else run_dir / "eval_dev" / "report.json"
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("logit_flip_probe.py needs a GPU (9 steps, full dev tiles); run it under qsub")
    cfg = read_json(train_run)["config"]
    report = read_json(report_path)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)  # as cli/predict.py main
    device = torch.device(a.device)
    base = build_loader(cfg, Path(a.baseline) if a.baseline else active_encoder.BASELINE_FILE, device)
    model = build_v2(base.feature_channels, cfg["model"], cfg.get("v2", {})).to(device)
    model.load_state_dict(load_file(a.checkpoint, device=a.device), strict=True)
    model.eval()
    rows = load_manifest(a.manifest)
    rows = rows[:a.limit] if a.limit else rows
    t0 = time.time()
    acc = {k: {d: empty_acc() for d in (*DOMAINS, "all")} for k in range(STEPS + 1)}
    pooled = {k: {d: Counts() for d in (*DOMAINS, "all")} for k in GUARD_KS}
    for n, row in enumerate(rows):
        with Image.open(row["image"]) as im:
            array = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        with Image.open(row["label"]) as im:
            labels = np.asarray(im)
        image = torch.from_numpy(array.copy()).permute(2, 0, 1)[None].to(device)
        for k, y in enumerate(logit_trace(base, model, image)):
            logits = y[0, 0].float().cpu().numpy()
            prob = y.sigmoid()[0, 0].cpu().numpy()
            c = tile_counts(logits, prob, labels)
            for d in (row["domain"], "all"):
                add_acc(acc[k][d], c)
            if k in GUARD_KS:
                ic = image_counts(prob, labels)
                for d in (row["domain"], "all"):
                    pooled[k][d] = pooled[k][d] + ic
        if (n + 1) % 100 == 0:
            print(f"{n + 1}/{len(rows)} tiles {time.time() - t0:.0f}s", flush=True)
    guard = {"status": "skipped_limit", "limit": a.limit}
    if not a.limit:
        for k in GUARD_KS:  # a domain with no tile has no report entry either
            pooled[k] = {d: c for d, c in pooled[k].items() if c.valid}
        guard = {"status": "ok", "tolerance": GUARD_TOL, "abs_quality_diff": check_guard(pooled, report)}
    result = {**runlog.git_state(), "checkpoint": a.checkpoint, "train_run": str(train_run),
              "report": str(report_path), "manifest": a.manifest, "n_tiles": len(rows), "bins": BIN_NAMES,
              "median_resolution": HIST_RES, "guard": guard, "seconds": round(time.time() - t0, 1),
              "steps": {str(k): {d: summarize_acc(v) for d, v in acc[k].items()} for k in acc}}
    write_json(a.out, result)
    print_table(result)
    print(f"guard {guard['status']}; wrote {a.out}")


if __name__ == "__main__":
    sys.exit(main())
