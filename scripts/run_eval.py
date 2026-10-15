#!/usr/bin/env python3
"""One command: predict K=0,1,2,4,6,8 on a manifest + stress K=4 -> staff evaluate -> staff score.

Usage: run_eval.py --checkpoint C --baseline B --manifest splits/manifests/dev.json --out DIR
       [--stress-seed 1002] [--device cuda] [--keep-probs 0,1,4]
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

try:
    from scripts import _bootstrap, run_predict
except ImportError:
    import _bootstrap
    import run_predict
from common import fresh_directory, read_json, sha256, write_json  # staff
from evaluate import evaluate  # staff
from make_stress import generate as make_stress  # staff
from score import combine  # staff

from roadseg import active_encoder
from roadseg.paths import DEV_STRESS_SEED, assert_not_staff_seed
from roadseg.runlog import git_state

_ = _bootstrap


def link_inputs(manifest, dest):
    for row in read_json(manifest):
        link = dest / f"{row['id']}.png"
        link.parent.mkdir(parents=True, exist_ok=True)
        src = Path(row["image"])
        if not src.is_absolute():
            src = (Path(manifest).parent / src).resolve()
        os.symlink(src, link)
    return dest


def _run(checkpoint, baseline_file, inputs, pred_dir, k, device, loader):
    t0 = time.time()
    run_predict.main(["--checkpoint", str(checkpoint), "--baseline", str(baseline_file),
                      "--input", str(inputs), "--output", str(pred_dir), "--steps", str(k),
                      "--device", device], loader=loader)
    return time.time() - t0, read_json(pred_dir / "run.json")["peak_cuda_allocated_bytes"]


def evaluate_all(checkpoint, baseline_file, manifest, out_dir, stress_seed, device,
                 ks=(0, 1, 2, 4, 6, 8), loader=None, allow_holdout=False, train_run=None,
                 keep_probs=(0, 1, 4)):
    assert_not_staff_seed(stress_seed)
    if "holdout" in Path(manifest).name and not allow_holdout:
        raise ValueError("Holdout is opened only for midway/final numbers: pass --allow-holdout")
    loader = loader or active_encoder.load_baseline
    out = Path(out_dir)
    ckpt_sha, base_sha = sha256(checkpoint), sha256(baseline_file)
    for row in read_json(manifest):  # validate the manifest before any directory is created
        if not Path(row["image"]).is_absolute() and not (Path(manifest).parent / row["image"]).exists():
            raise FileNotFoundError(f"Manifest image missing: {row['image']}")
    fresh_directory(out)
    report = {"official": False, "note": "dev number from our own split; not a leaderboard score",
              "checkpoint": str(checkpoint), "checkpoint_sha256": ckpt_sha,
              "baseline": str(baseline_file), "baseline_sha256": base_sha,
              "encoder_code_sha256": _encoder_code_hash(), **git_state(), "train_run": train_run,
              "manifest": str(manifest), "stress_seed": stress_seed, "ordinary": {}, "runs": {}}
    inputs = link_inputs(manifest, out / "inputs")
    for k in ks:
        sec, peak = _run(checkpoint, baseline_file, inputs, out / f"pred_k{k}", k, device, loader)
        ev = evaluate(manifest, out / f"pred_k{k}")
        write_json(out / f"eval_k{k}.json", ev)
        report["ordinary"][str(k)] = {"overall": ev["overall"], "by_domain": ev["by_domain"]}
        report["runs"][f"ordinary_k{k}"] = {"seconds": sec, "peak_cuda_bytes": peak}
    stress_manifest = make_stress(manifest, out / "stress_data", stress_seed)
    sec, peak = _run(checkpoint, baseline_file, out / "stress_data" / "images", out / "pred_stress_k4", 4,
                     device, loader)
    ev_s = evaluate(stress_manifest, out / "pred_stress_k4")
    write_json(out / "eval_stress_k4.json", ev_s)
    report["stress"] = {"overall": ev_s["overall"], "by_domain": ev_s["by_domain"],
                        "by_corruption": ev_s["by_corruption"]}
    report["runs"]["stress_k4"] = {"seconds": sec, "peak_cuda_bytes": peak}
    comps = [read_json(out / f"eval_k{k}.json") for k in (1, 2, 4)] + [ev_s]
    report["score"] = combine(comps)["score"]
    report["gpu_hours"] = sum(r["seconds"] for r in report["runs"].values()) / 3600.0
    write_json(out / "report.json", report)
    for k in ks:  # ~4 MiB per tile per K; keep only what the gallery needs
        if k not in keep_probs:
            shutil.rmtree(out / f"pred_k{k}" / "probabilities")
    shutil.rmtree(out / "pred_stress_k4" / "probabilities")
    return report


def _encoder_code_hash():
    import hashlib
    h = hashlib.sha256()
    for f in sorted((_bootstrap.REPO / "roadseg" / "encoders").glob("*.py")):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def parse_ks(text):
    return tuple(int(x) for x in text.split(","))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--baseline", type=Path, default=active_encoder.BASELINE_FILE)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stress-seed", type=int, default=DEV_STRESS_SEED)
    p.add_argument("--device", default="cuda")
    p.add_argument("--keep-probs", type=parse_ks, default=(0, 1, 4),
                   help="comma list of K whose probabilities are kept on disk (default 0,1,4)")
    p.add_argument("--allow-holdout", action="store_true")
    p.add_argument("--train-run", help="path of the training run.json this checkpoint came from")
    a = p.parse_args()
    rep = evaluate_all(a.checkpoint, a.baseline, a.manifest, a.out, a.stress_seed, a.device,
                       allow_holdout=a.allow_holdout, train_run=a.train_run, keep_probs=a.keep_probs)
    print(json.dumps({k: round(v["overall"]["quality"], 4) for k, v in rep["ordinary"].items()}),
          "stress4", round(rep["stress"]["overall"]["quality"], 4), "SCORE", round(rep["score"], 3))


if __name__ == "__main__":
    main()
