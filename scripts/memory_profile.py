#!/usr/bin/env python3
"""Training peak GPU memory of one optimizer step per tile size (gate G1, memory table).

For size S in (512, 1024): a batch of 8 real cached Train tiles; for S < 1024 the top-left S/16 x S/16
token grid and the matching S x S label crop; y0 from the out-of-fold heads (train.oof_y0); unroll_loss
with step_weights_k6 (6 steps) and step_weights (4 steps) + backward. Reuses gpu_checks._memory_runner
(deterministic algorithms off, as training). Peak = torch.cuda.max_memory_allocated; on CPU the peak is
"not measured" (state no_cuda, peak_gib null), never 0.
The model is K_FINAL (cli/submission/model.py), not RECIPE: the inputs are encoder features without
the RGB tile the RECIPE's RGB readout reads, and z is assumed a tensor (KL-114, KL-131).
Prints `MEMPROF size=<S> steps=<k> batch=<b> peak_gib=<x>` per row and `MEMPROF_DONE`.
Writes $TEAM/runs/memory_profile/result.json. --cpu-smoke: tiny synthetic inputs, no $TEAM access.
"""
import argparse
import json
import time
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401  (imported as a module in tests)
    from scripts import gpu_checks as gc
except ImportError:
    import _bootstrap  # noqa: F401
    import gpu_checks as gc
import torch  # noqa: E402
from submission.model import K_FINAL, build_refiner  # noqa: E402  (K_FINAL: plain features, KL-114)

from roadseg import active_encoder as ae  # noqa: E402
from roadseg import data, paths, runlog, train  # noqa: E402
from roadseg.encoders import dinov2  # noqa: E402

SIZES = (512, 1024)
PATCH = 16                       # pixels per feature token
BATCH = 8
STEP_KEYS = ((6, "step_weights_k6"), (4, "step_weights"))
OUT = paths.TEAM / "runs" / "memory_profile"


def crop_batch(f, lab, size):
    """Top-left size/16 x size/16 token grid of f [B,C,h,w] and the matching size x size label crop."""
    g = size // PATCH
    return f[..., :g, :g], lab[..., :size, :size]


def profile(f, lab, fold, heads, model, cfg, sizes, batch=BATCH, device="cpu"):
    """One row per (size, steps). f/lab/fold: full-tile batch (device tensors for cuda)."""
    rows = []
    for size in sizes:
        fc, lc = crop_batch(f, lab, size)
        run = gc._memory_runner(model, lambda b, fc=fc, lc=lc: (fc[:b], lc[:b], fold[:b]), heads, cfg, device)
        for steps, key in STEP_KEYS:
            r = run(batch, key)
            rows.append({"size": size, "steps": steps, "batch": batch, **r,
                         "feature_grid": list(fc.shape[-2:]), "label_hw": list(lc.shape[-2:])})
    return rows


def _fmt(r):
    return f"{r['peak_gib']:.3f}" if r["state"] == "measured" else "not_measured" if r["state"] == "no_cuda" \
        else r["state"]


def _smoke_inputs():
    ts = gc._SmokeTiles(BATCH)
    torch.manual_seed(0)
    heads = [dinov2.H0Head(gc.SMOKE_C).eval().requires_grad_(False) for _ in range(2)]
    model = build_refiner(gc.SMOKE_C, K_FINAL).train()
    sizes = (2 * PATCH, 4 * PATCH)       # 4x4 token grid / 64 px labels is the smoke "full tile"
    return (ts.f.float(), ts.lab, torch.arange(BATCH) % 2), heads, model, gc.SMOKE_CFG, sizes, "cpu"


def _gpu_inputs():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable (use --cpu-smoke on a CPU node)")
    cfg = json.loads((gc.REPO / "configs" / "refiner_v1.json").read_text())
    paths.assert_not_staff_seed(cfg["seed"])
    trn = [t for t in data.read_split(gc.REPO / "splits" / "roadseg_v1.csv") if t.split == "train"]
    ts = train.TileSet(trn[:BATCH], ae.cache_key(), paths.TEAM / "features")
    items = [ts[i] for i in range(BATCH)]
    f = torch.stack([it[0] for it in items]).cuda().float()
    lab = torch.stack([it[1] for it in items]).cuda()
    fold = torch.tensor([it[2] for it in items])
    torch.manual_seed(cfg["seed"])
    model = build_refiner(ae.CHANNELS, K_FINAL).cuda().train()
    return (f, lab, fold), gc._fold_heads("cuda"), model, cfg, SIZES, "cuda"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu-smoke", action="store_true", help="tiny synthetic inputs on CPU; no $TEAM access")
    p.add_argument("--out", type=Path, help="result.json (default $TEAM/runs/memory_profile/result.json; "
                                             "smoke writes nothing unless given)")
    a = p.parse_args(argv)
    out = a.out if (a.out or a.cpu_smoke) else OUT / "result.json"
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(False)   # Lovasz cumsum backward has no deterministic CUDA kernel
    try:
        (f, lab, fold), heads, model, cfg, sizes, device = _smoke_inputs() if a.cpu_smoke else _gpu_inputs()
        t0 = time.time()
        rows = profile(f, lab, fold, heads, model, cfg, sizes, device=device)
    finally:
        torch.use_deterministic_algorithms(prev_det)
    for r in rows:
        print(f"MEMPROF size={r['size']} steps={r['steps']} batch={r['batch']} peak_gib={_fmt(r)}",
              flush=True)
    cuda_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() and not a.cpu_smoke else "cpu"
    rec = {"mode": "cpu_smoke" if a.cpu_smoke else "gpu", **runlog.git_state(), "torch": torch.__version__,
           "device": cuda_name,
           "seconds": time.time() - t0, "rows": rows}
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=2) + "\n")
    print("MEMPROF_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
