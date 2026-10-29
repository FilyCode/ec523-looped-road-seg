#!/usr/bin/env python3
"""G2 smoke: every member runs the whole evaluation pipeline once on their own account.

Builds an UNTRAINED refiner checkpoint (fixed seed) and a manifest of the first 8 dev tiles, then runs
scripts.run_eval.evaluate_all (K = 0,1,2,4 + stress) with the real baseline. The checkpoint is untrained:
this checks that the pipeline runs, so the printed score is not a result.
Output: $TEAM/runs/g2/<user>_<timestamp>/ (setup/ = checkpoint + manifest, eval/ = run_eval output).
Usage: g2_smoke.py [--out DIR]       Last line: G2_OK user=... score=... out=...  (exit 1 on any failure)
"""
import argparse
import getpass
import json
import time
import traceback
from pathlib import Path

try:
    from scripts import _bootstrap, run_eval
except ImportError:
    import _bootstrap
    import run_eval
import torch
from safetensors.torch import save_file
from submission.model import build_refiner  # ours

from roadseg import active_encoder, paths

_ = _bootstrap
KS = (0, 1, 2, 4)
SEED = 0


def make_checkpoint(path, channels, seed=SEED):
    torch.manual_seed(seed)
    save_file(build_refiner(channels).state_dict(), str(path), metadata={"trained": "false"})
    return Path(path)


def make_manifest(source, path, n):
    rows = json.loads(Path(source).read_text())
    if len(rows) < n:
        raise ValueError(f"{source} has {len(rows)} tiles, need {n}")
    for r in rows[:n]:
        for key in ("image", "label"):
            r[key] = str((Path(source).parent / r[key]).resolve())   # absolute stays absolute
    Path(path).write_text(json.dumps(rows[:n], indent=2) + "\n")
    return Path(path)


def smoke(out_dir, manifest, baseline, channels, device, n_tiles=8, loader=None):
    setup = Path(out_dir) / "setup"
    setup.mkdir(parents=True)
    ckpt = make_checkpoint(setup / "refiner_untrained.safetensors", channels)
    small = make_manifest(manifest, setup / "manifest.json", n_tiles)
    return run_eval.evaluate_all(ckpt, baseline, small, Path(out_dir) / "eval", paths.DEV_STRESS_SEED,
                                 device, ks=KS, loader=loader, variant="submission")  # build_refiner ckpt


def main(argv=None, loader=None):
    user = getpass.getuser()
    p = argparse.ArgumentParser(description=__doc__)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    p.add_argument("--out", type=Path, default=paths.TEAM / "runs" / "g2" / f"{user}_{stamp}")
    p.add_argument("--manifest", type=Path, default=_bootstrap.REPO / "splits" / "manifests" / "dev.json")
    p.add_argument("--baseline", type=Path, default=active_encoder.BASELINE_FILE)
    p.add_argument("--channels", type=int, default=active_encoder.CHANNELS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-tiles", type=int, default=8)
    a = p.parse_args(argv)
    try:
        rep = smoke(a.out, a.manifest, a.baseline, a.channels, a.device, a.n_tiles, loader)
    except Exception:
        traceback.print_exc()
        print(f"G2_FAIL user={user} out={a.out}")
        return 1
    print(f"G2_OK user={user} score={rep['score']:.3f} out={a.out} (untrained: numbers are not results)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
