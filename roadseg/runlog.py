"""Run records: config, seed, git hash, GPU-hours, peak memory, metrics -> <run_dir>/run.json."""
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


def start(run_dir, config):
    run_dir = Path(run_dir)
    old = run_dir / "run.json"
    if old.exists() and "metrics" in json.loads(old.read_text()):
        raise FileExistsError(f"{run_dir} holds a finished run; pick a new name")
    run_dir.mkdir(parents=True, exist_ok=True)  # an unfinished (crashed) run may be retried
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rec = {"config": config, **git_state(), "t_start": time.time()}
    (run_dir / "run.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def finish(run_dir, rec, metrics):
    wall = time.time() - rec["t_start"]
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    rec.update({"t_end": time.time(), "gpu_hours": wall / 3600.0, "peak_cuda_gib": peak,
                "peak_host_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                "metrics": metrics})
    (Path(run_dir) / "run.json").write_text(json.dumps(rec, indent=2, allow_nan=False) + "\n")
