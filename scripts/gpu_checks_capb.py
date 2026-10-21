#!/usr/bin/env python3
"""Control B cert (plan Task 13 / KL-017): prefix bit-exactness for submission_rrquiroz at
cap=16, plus a direct regression check that cap=16 actually lets one step move a pixel's logit
by more than 4 (a model built with the frozen cli/submission/ code could never do this -- this is
the concrete proof the cap confound is addressed), plus an overfit8 sanity check at cap=16.

Reuses the pure check_prefix/check_overfit/run_check functions from scripts/gpu_checks.py (none
of them import build_refiner themselves -- model is always passed in), so importing that module
is safe even though its own module-level `from submission.model import build_refiner` reads the
real (untouched) cli/submission/: we never call its closures, only its pure functions, with our
own submission_rrquiroz-built model.

Scope (documented, not a gap to silently paper over): no memory_kmax rerun here. cap only
changes the clamp on the already-produced delta; it does not change any tensor shape or add any
op, so the architecture's memory profile is unchanged from the main cert (job 8135452,
docs/MEMORY_TABLE.md) and re-measuring it would just reproduce that result.

Writes $TEAM/runs/gpu_checks_capb/result.json -- does not touch or overwrite
$TEAM/runs/gpu_checks/result.json (the main run's certification record).
--cpu-smoke runs on a tiny random ViT and synthetic data, no $TEAM access.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch, as staff predict.py

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

try:
    from scripts import _bootstrap  # noqa: F401  (imported as a module in tests)
except ImportError:
    import _bootstrap  # noqa: F401
import torch  # noqa: E402
from submission_rrquiroz.model import build_refiner  # noqa: E402

from roadseg import active_encoder as ae  # noqa: E402
from roadseg import data, paths, runlog  # noqa: E402
from roadseg.encoders import dinov2  # noqa: E402
from roadseg.losses import targets  # noqa: E402

try:
    from scripts.gpu_checks import (  # noqa: E402
        _cuda,
        _fold_heads,
        check_overfit,
        check_prefix,
        run_check,
    )
except ImportError:
    from gpu_checks import (  # noqa: E402
        _cuda,
        _fold_heads,
        check_overfit,
        check_prefix,
        run_check,
    )

CAP = 16.0
MOVE_THRESHOLD = 4.0  # a cap-4 model can never exceed this in one step; cap=16 should
OUT = paths.TEAM / "runs" / "gpu_checks_capb"


def check_single_step_exceeds_cap4(adapter, model, image):
    """Direct regression for KL-017: one step with cap=16 moves some pixel's logit by >4, which a
    cap-4 model (the frozen main-run code) can never do regardless of training."""
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.2)   # large enough to approach the cap, not just ~0
        f, y0 = adapter(image)
        state = model.initialize(f, y0)
        _, y1 = model.step(f, state, y0)
    move = float((y1 - y0).abs().max())
    nums = {"max_move": move, "threshold": MOVE_THRESHOLD}
    if move <= MOVE_THRESHOLD:
        return "FAIL", f"max |y1-y0|={move:.3g} <= {MOVE_THRESHOLD:g}: cap=16 not actually in effect", nums
    return "PASS", f"max |y1-y0|={move:.3g} > {MOVE_THRESHOLD:g}", nums


# ---------------------------------------------------------------- CPU smoke inputs

def smoke_adapter_and_image(seed=0):
    torch.manual_seed(seed)
    vit = dinov2.build_vit("vit_small_patch14_dinov2", 112)
    adapter = dinov2.DinoAdapter(vit, dinov2.H0Head(vit.embed_dim), 112).eval().requires_grad_(False)
    return adapter, torch.rand(1, 3, 128, 128)


SMOKE_C, SMOKE_GRID = 8, 4
SMOKE_CFG = {"seed": 1, "lr": 3e-3, "weight_decay": 0.0, "grad_clip": 1.0, "cldice_iters": 3,
            "loss_weights": [1.0, 1.0, 0.5]}
SMOKE_OVERFIT_STEPS = 60


def _smoke_overfit_batch():
    lab = torch.ones(8, 64, 64, dtype=torch.uint8)
    lab[:, 16:48, :] = 3
    f = torch.zeros(8, SMOKE_C, SMOKE_GRID, SMOKE_GRID, dtype=torch.float16)
    f[:, 0, 1:3, :] = 1
    from roadseg import train
    heads = [dinov2.H0Head(SMOKE_C).eval().requires_grad_(False) for _ in range(2)]
    y0 = train.oof_y0(heads, f.float(), torch.arange(8) % 2, lab.shape[-2:])
    return (f.float(), y0, *targets(lab))


def _smoke_setup():
    adapter, image = smoke_adapter_and_image(4)
    return {
        "prefix": lambda: check_prefix(adapter, build_refiner(adapter.feature_channels, cap=CAP).eval(),
                                       [image]),
        "cap_move": lambda: check_single_step_exceeds_cap4(
            adapter, build_refiner(adapter.feature_channels, cap=CAP).eval(), image),
        "overfit": lambda: check_overfit(lambda: build_refiner(SMOKE_C, cap=CAP), *_smoke_overfit_batch(),
                                         SMOKE_CFG, SMOKE_OVERFIT_STEPS),
    }


# ---------------------------------------------------------------- GPU inputs

def _gpu_setup():
    if not _cuda():
        raise RuntimeError("CUDA unavailable (use --cpu-smoke on a CPU node)")
    cfg = json.loads((_bootstrap.REPO / "configs" / "refiner_v1_capb.json").read_text())
    paths.assert_not_staff_seed(cfg["seed"])
    tiles = data.read_split(_bootstrap.REPO / "splits" / "roadseg_v1.csv")
    dev = [t for t in tiles if t.split == "dev"]
    trn = [t for t in tiles if t.split == "train"]
    feats = paths.TEAM / "features"
    memo = {}

    def adapter():
        if "adapter" not in memo:
            a = ae.load_baseline(ae.BASELINE_FILE, "cuda")
            if a.feature_channels != ae.CHANNELS:
                raise ValueError(f"adapter channels {a.feature_channels} != {ae.CHANNELS}")
            memo["adapter"] = a
        return memo["adapter"]

    def rgb(t):
        return torch.from_numpy(data.load_tile(t)[0])[None].cuda()

    def prefix():
        torch.manual_seed(0)
        model = build_refiner(ae.CHANNELS, cap=CAP).cuda().eval()
        with torch.no_grad():
            model.readout.weight.normal_(0, 0.05)   # so steps visibly change y
        return check_prefix(adapter(), model, [rgb(t) for t in dev[:2]])

    def cap_move():
        torch.manual_seed(0)
        model = build_refiner(ae.CHANNELS, cap=CAP).cuda().eval()
        return check_single_step_exceeds_cap4(adapter(), model, rgb(dev[0]))

    def overfit():
        from roadseg import train
        heads = _fold_heads("cuda")
        ts = train.TileSet(trn[:8], ae.cache_key(), feats)
        items = [ts[i] for i in range(len(ts))]
        f = torch.stack([it[0] for it in items]).cuda().float()
        lab = torch.stack([it[1] for it in items]).cuda()
        y0 = train.oof_y0(heads, f, torch.tensor([it[2] for it in items]), lab.shape[-2:])
        return check_overfit(lambda: build_refiner(ae.CHANNELS, cap=CAP), f, y0, *targets(lab), cfg)
    return {"prefix": prefix, "cap_move": cap_move, "overfit": overfit}


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu-smoke", action="store_true", help="tiny random inputs on CPU; no $TEAM access")
    p.add_argument("--out", type=Path, help="result.json path (default: $TEAM/runs/gpu_checks_capb/"
                                             "result.json; smoke writes nothing unless given)")
    a = p.parse_args(argv)
    out = a.out if (a.out or a.cpu_smoke) else OUT / "result.json"
    prev_det = torch.are_deterministic_algorithms_enabled()
    rec = {"mode": "cpu_smoke" if a.cpu_smoke else "gpu", "control": "B", "cap": CAP,
          **runlog.git_state(), "torch": torch.__version__,
          "device": torch.cuda.get_device_name(0) if _cuda() else "cpu", "t_start": time.time()}
    results = {}
    try:
        setup = _smoke_setup() if a.cpu_smoke else _gpu_setup()
    except Exception as e:
        err = e

        def setup_failed():
            raise err
        setup = dict.fromkeys(("prefix", "cap_move", "overfit"), setup_failed)
    try:
        torch.use_deterministic_algorithms(True)
        results["prefix_bitexact_cap16"] = run_check("prefix_bitexact_cap16", setup["prefix"])
        results["cap16_exceeds_cap4"] = run_check("cap16_exceeds_cap4", setup["cap_move"])
        torch.use_deterministic_algorithms(False)  # Lovasz cumsum backward raises in deterministic mode
        results["overfit8_cap16"] = run_check("overfit8_cap16", setup["overfit"])
    finally:
        torch.use_deterministic_algorithms(prev_det)
    rec.update({"t_end": time.time(), "checks": results})
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=2) + "\n")
    code = 1 if any(r["status"] == "FAIL" for r in results.values()) else 0
    print(f"GPU_CHECKS_CAPB_DONE exit={code} result={out}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
