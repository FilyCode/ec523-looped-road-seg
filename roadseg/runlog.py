"""Run records: config, seed, git hash, GPU-hours, peak memory, metrics -> <run_dir>/run.json.

A run is a list of segments (one per launch; --resume appends one), each with its own start/end
time and git state, so GPU-hours excludes the dead time between a kill and the resume."""
import json
import resource
import subprocess
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]


def git_state():
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                          text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip())
    return {"git_head": head, "git_dirty": dirty}


def _segment():
    return {**git_state(), "t_start": time.time()}


def start(run_dir, config):
    run_dir = Path(run_dir)
    old = run_dir / "run.json"
    if old.exists() and "metrics" in json.loads(old.read_text()):
        raise FileExistsError(f"{run_dir} holds a finished run; pick a new name")
    run_dir.mkdir(parents=True, exist_ok=True)  # an unfinished (crashed) run may be retried
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rec = {"config": config, "segments": [_segment()]}
    (run_dir / "run.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def resume(run_dir):
    """Reopen an unfinished run.json: close the dead segment at its last checkpoint, open a new one."""
    run_dir = Path(run_dir)
    rec = json.loads((run_dir / "run.json").read_text())
    last = rec["segments"][-1]
    if "t_end" not in last:  # killed: its end is the last checkpoint write (or its start if none)
        ckpt = run_dir / "resume.pt"
        last["t_end"] = ckpt.stat().st_mtime if ckpt.exists() else last["t_start"]
    rec["segments"].append(_segment())
    (run_dir / "run.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def finish(run_dir, rec, metrics):
    rec["segments"][-1]["t_end"] = time.time()
    wall = sum(s["t_end"] - s["t_start"] for s in rec["segments"])
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    rec.update({"gpu_hours": wall / 3600.0, "peak_cuda_gib": peak,
                "peak_host_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                "metrics": metrics})
    (Path(run_dir) / "run.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
