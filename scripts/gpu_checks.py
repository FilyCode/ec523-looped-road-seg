#!/usr/bin/env python3
"""GPU checks before full training (plan Task 10). One `CHECK <name> PASS|FAIL|SKIP <detail>` line each.

1 prefix_bitexact   staff predict_tensor at K=2 and K=4 on 2 dev tiles; steps 0-2 equal bit for bit.
2 cache_equals_live adapter(rgb) features (fp16) == cached features, 4 dev tiles, torch.equal.
3 memory_kmax       unroll_loss + backward, 6 steps (step_weights_k6) and 4 steps, full tiles;
                    PASS if the 6-step peak <= 32 GiB at batch 8, else retried at batch 4.
4 overfit8          train.fit on 8 Train tiles, 400 steps, weights [1.0] then [0, 0, 0, 1.0];
                    last logged loss < 0.3 x first for each.
Checks 1-2 run with deterministic algorithms (as staff predict.py); 3-4 without (Lovasz cumsum
backward has no deterministic CUDA kernel). Writes $TEAM/runs/gpu_checks/result.json; exit 1 on a FAIL.
--cpu-smoke runs the same check functions on a tiny random ViT and synthetic data, no $TEAM access.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch, as staff predict.py

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

try:
    from scripts import _bootstrap  # noqa: F401  (imported as a module in tests)
except ImportError:
    import _bootstrap  # noqa: F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from predict import predict_tensor  # noqa: E402  (staff)
from safetensors.torch import load_file  # noqa: E402
from submission.model import build_refiner  # noqa: E402

from roadseg import active_encoder as ae  # noqa: E402
from roadseg import cache, data, paths, runlog, train  # noqa: E402
from roadseg.encoders import dinov2  # noqa: E402
from roadseg.losses import targets  # noqa: E402

CHECKS = ("prefix_bitexact", "cache_equals_live", "memory_kmax", "overfit8")
MEMORY_LIMIT_GIB = 32.0          # handout target
OVERFIT_RATIO = 0.3
OVERFIT_WEIGHTS = ([1.0], [0.0, 0.0, 0.0, 1.0])
LOG_EVERY = 50                   # train.fit logs the loss every 50 steps
REPO = Path(__file__).resolve().parents[1]
OUT = paths.TEAM / "runs" / "gpu_checks"


def _cuda():
    return torch.cuda.is_available()


def _one_line(s):
    return " ".join(str(s).split())


# ---------------------------------------------------------------- the four checks (device-agnostic)

def check_prefix(adapter, model, images):
    """images: list of [1,3,H,W] on the adapter's device. model in eval mode, readout already visible."""
    nums = {"tiles": len(images), "max_step_change": []}
    for i, x in enumerate(images):
        a, ca = predict_tensor(adapter, model, x, 2)
        b, cb = predict_tensor(adapter, model, x, 4)
        if (ca, cb) != (2, 4):
            return "FAIL", f"tile {i}: core calls {ca},{cb} != 2,4", nums
        change = float(np.abs(a[1] - a[0]).max())
        nums["max_step_change"].append(change)
        if change == 0.0:
            return "FAIL", f"tile {i}: steps do not change y (prefix test would be vacuous)", nums
        for k, (u, v) in enumerate(zip(a, b[:3], strict=True)):
            if not np.array_equal(u, v):
                return "FAIL", f"tile {i} step {k}: K=2 vs K=4 mismatch max_abs={np.abs(u - v).max():.3g}", \
                    nums
    low = min(nums["max_step_change"])
    return "PASS", f"{len(images)} tiles, steps 0-2 identical; min step-1 change {low:.3g}", nums


def check_cache(adapter, items):
    """items: list of (rgb [1,3,H,W] on device, cache path, CacheKey, image_sha256)."""
    nums = {"tiles": len(items), "max_abs": []}
    for i, (rgb, path, key, sha) in enumerate(items):
        with torch.inference_mode():
            live = adapter(rgb)[0][0].half().cpu()
        cached = cache.read(path, key, sha)
        if cached.float().abs().sum() == 0:
            return "FAIL", f"tile {i}: cached features are all zero", nums
        if live.shape != cached.shape:
            return "FAIL", f"tile {i}: shape live {tuple(live.shape)} != cache {tuple(cached.shape)}", nums
        diff = float((live.float() - cached.float()).abs().max())
        nums["max_abs"].append(diff)
        if not torch.equal(live, cached):
            return "FAIL", f"tile {i}: live != cache max_abs={diff:.3g}", nums
    return "PASS", f"{len(items)} tiles bit-identical", nums


def check_memory(run, batches, limit):
    """run(batch, weights_key) -> {"peak_gib": float|None, "state": "measured"|"oom"|"no_cuda"}.
    Tries each batch in order; PASS at the first whose 6-step peak is measured and <= limit."""
    nums = {"limit_gib": limit, "runs": [], "batch_used": None}

    def fmt(r):
        return f"{r['peak_gib']:.2f}" if r["state"] == "measured" else r["state"]
    for b in batches:
        r6 = {"batch": b, "steps": 6, **run(b, "step_weights_k6")}
        r4 = {"batch": b, "steps": 4, **run(b, "step_weights")}
        nums["runs"] += [r6, r4]
        if r6["state"] == "no_cuda":
            return "SKIP", f"no CUDA: ran 6- and 4-step backward at batch={b}, peak not measurable", nums
        if r6["state"] == "measured" and r6["peak_gib"] <= limit:
            nums["batch_used"] = b
            note = "" if b == batches[0] else f" (batch {batches[0]} over limit; set batch_size={b})"
            return "PASS", f"batch={b} peak6={fmt(r6)} peak4={fmt(r4)} GiB <= {limit:g}{note}", nums
    tried = "; ".join(f"batch={r['batch']} steps={r['steps']} peak={fmt(r)}" for r in nums["runs"])
    return "FAIL", f"over {limit:g} GiB at every batch ({tried}); needs backprop=per_step follow-up", nums


def judge_overfit(log, k, max_steps, ratio=OVERFIT_RATIO):
    """log: train.fit's loss_log.json. Checks it belongs to this run (last step, K) before the trend."""
    if len(log) < 2:
        return "FAIL", f"{len(log)} log entries, cannot show a trend", {}
    first, last = float(log[0]["loss"]), float(log[-1]["loss"])
    nums = {"first": first, "last": last, "k": k, "last_step": log[-1]["step"]}
    want_last = (max_steps - 1) // LOG_EVERY * LOG_EVERY
    if log[-1]["step"] != want_last:
        return "FAIL", f"last logged step {log[-1]['step']} != {want_last} (stale log?)", nums
    ks = sorted({e["k"] for e in log})
    if ks != [k]:
        return "FAIL", f"trained K {ks} != [{k}]", nums
    if not (math.isfinite(first) and math.isfinite(last)):
        return "FAIL", f"nonfinite loss first={first} last={last}", nums
    ok = last < ratio * first
    return ("PASS" if ok else "FAIL"), f"K={k} first={first:.4f} last={last:.4f}", nums


def check_overfit(base_cfg, make_set, fold_heads, device, run_root, build, max_steps):
    """Runs train.fit per OVERFIT_WEIGHTS with fixed K (p_k6=0, no stress) and judges each loss log."""
    nums, details, status = {"max_steps": max_steps, "runs": []}, [], "PASS"
    for w in OVERFIT_WEIGHTS:
        cfg = {**base_cfg, "p_k6": 0.0, "stress_fraction": 0.0, "step_weights": list(w)}
        run_dir = Path(run_root) / f"overfit_k{len(w)}"
        run_dir.mkdir(parents=True, exist_ok=True)
        train.fit(cfg, make_set(cfg), fold_heads, device, run_dir, build, max_steps=max_steps)
        log = json.loads((run_dir / "loss_log.json").read_text())
        st, det, n = judge_overfit(log, len(w), max_steps)
        nums["runs"].append({"weights": list(w), "status": st, **n})
        details.append(det)
        if st != "PASS":
            status = "FAIL"
    return status, "; ".join(details), nums


def _memory_runner(model, batch_fn, fold_heads, cfg, device):
    def run(b, weights_key):
        f, lab, fold = batch_fn(b)
        y0 = train.oof_y0(fold_heads, f, fold, lab.shape[-2:])
        gt, valid = targets(lab)
        model.zero_grad(set_to_none=True)
        if str(device) != "cuda":
            loss = train.unroll_loss(model, f, y0, gt, valid, cfg[weights_key], cfg["cldice_iters"],
                                     cfg["loss_weights"])
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise FloatingPointError("nonfinite gradient")
            return {"peak_gib": None, "state": "no_cuda"}
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        oom = False
        try:
            loss = train.unroll_loss(model, f, y0, gt, valid, cfg[weights_key], cfg["cldice_iters"],
                                     cfg["loss_weights"])
            loss.backward()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 2**30
        except torch.cuda.OutOfMemoryError:
            oom = True
        loss = None
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        return {"peak_gib": None, "state": "oom"} if oom else {"peak_gib": peak, "state": "measured"}
    return run


# ---------------------------------------------------------------- runner

def run_check(name, fn):
    if _cuda():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    try:
        status, detail, nums = fn()
    except Exception as e:  # one crash must not hide the other checks; the CHECK line reports it
        status, detail, nums = "FAIL", f"{type(e).__name__}: {e}", {}
    peak = torch.cuda.max_memory_allocated() / 2**30 if _cuda() else None
    detail = _one_line(detail)
    print(f"CHECK {name} {status} {detail}", flush=True)
    return {"status": status, "detail": detail, "numbers": nums, "peak_cuda_gib": peak,
            "seconds": time.time() - t0}


def exit_code(results):
    return 1 if any(r["status"] == "FAIL" for r in results.values()) else 0


# ---------------------------------------------------------------- CPU smoke inputs

SMOKE_C, SMOKE_GRID = 8, 4       # overfit/memory toy: 8-channel 4x4 features, 64x64 labels


def smoke_adapter_and_images(n, seed=0):
    torch.manual_seed(seed)
    vit = dinov2.build_vit("vit_small_patch14_dinov2", 112)     # random init, grid 8 -> 128 px input
    adapter = dinov2.DinoAdapter(vit, dinov2.H0Head(vit.embed_dim), 112).eval().requires_grad_(False)
    return adapter, [torch.rand(1, 3, 128, 128) for _ in range(n)]


def smoke_cache_items(adapter, images, root):
    """Writes the cache the way build_cache.py does (encode()[0].half()), returns check_cache items."""
    key = cache.CacheKey("smoke", "0" * 64, dinov2.PREPROCESS)
    items = []
    for i, x in enumerate(images):
        tile = data.Tile("dev", "urban", f"{i}.png", Path(f"{i}.png"), Path(f"{i}.png"), f"sha{i}", "")
        path = cache.path_for(root, key, tile)
        with torch.inference_mode():
            cache.write(path, dinov2.encode(adapter.vit, x, adapter.img_size)[0].half(), key, f"sha{i}")
        items.append((x, path, key, f"sha{i}"))
    return items


class _SmokeTiles(torch.utils.data.Dataset):
    epoch = 0

    def __init__(self, n=8):
        self.lab = torch.ones(n, 64, 64, dtype=torch.uint8)
        self.lab[:, 16:48, :] = 3
        self.f = torch.zeros(n, SMOKE_C, SMOKE_GRID, SMOKE_GRID, dtype=torch.float16)
        self.f[:, 0, 1:3, :] = 1

    def __len__(self):
        return len(self.lab)

    def __getitem__(self, i):
        return self.f[i], self.lab[i], i % 2


SMOKE_CFG = {"seed": 1, "ema_decay": 0.9, "lr": 3e-3, "weight_decay": 0.0, "batch_size": 8, "epochs": 1,
             "warmup_steps": 1, "grad_clip": 1.0, "cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5],
             "step_weights": [0.2, 0.2, 0.1, 0.5], "step_weights_k6": [0.2, 0.2, 0.1, 0.4, 0.05, 0.05],
             "p_k6": 0.1, "stress_fraction": 0.0}
SMOKE_OVERFIT_STEPS = 51       # two log entries (steps 0, 50); 128 tiles = one epoch at batch 2


def _smoke_setup(tmp):
    adapter, images = smoke_adapter_and_images(4)
    torch.manual_seed(0)
    model = build_refiner(adapter.feature_channels).eval()
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.05)
    heads = [dinov2.H0Head(SMOKE_C).eval().requires_grad_(False) for _ in range(2)]
    ts = _SmokeTiles()

    def batch_fn(b):
        return ts.f[:b].float(), ts.lab[:b], torch.arange(b) % 2
    return {
        "prefix": lambda: check_prefix(adapter, model, images[:2]),
        "cache": lambda: check_cache(adapter, smoke_cache_items(adapter, images, Path(tmp) / "features")),
        "memory": lambda: check_memory(
            _memory_runner(build_refiner(SMOKE_C).train(), batch_fn, heads, SMOKE_CFG, "cpu"),
            (2,), MEMORY_LIMIT_GIB),
        "overfit": lambda: check_overfit(
            {**SMOKE_CFG, "batch_size": 2}, lambda _cfg: _SmokeTiles(128), heads, "cpu", Path(tmp) / "runs",
            lambda: build_refiner(SMOKE_C), SMOKE_OVERFIT_STEPS),
    }


# ---------------------------------------------------------------- GPU inputs

def _fold_heads(device):
    """Same loading as scripts/train_refiner.py."""
    heads = []
    for k in (0, 1):
        sd = load_file(str(ae.h0_file(f"fold{k}")))
        h = dinov2.H0Head(ae.CHANNELS)
        h.load_state_dict({n[5:]: v for n, v in sd.items()}, strict=True)
        heads.append(h.to(device).eval().requires_grad_(False))
    return heads


def _gpu_setup():
    if not _cuda():
        raise RuntimeError("CUDA unavailable (use --cpu-smoke on a CPU node)")
    cfg = json.loads((REPO / "configs" / "refiner_v1.json").read_text())
    paths.assert_not_staff_seed(cfg["seed"])
    tiles = data.read_split(REPO / "splits" / "roadseg_v1.csv")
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

    def key():
        if "key" not in memo:
            memo["key"] = ae.cache_key()
        return memo["key"]

    def rgb(t):
        return torch.from_numpy(data.load_tile(t)[0])[None].cuda()

    def prefix():
        torch.manual_seed(0)
        model = build_refiner(ae.CHANNELS).cuda().eval()
        with torch.no_grad():
            model.readout.weight.normal_(0, 0.05)   # so steps visibly change y
        return check_prefix(adapter(), model, [rgb(t) for t in dev[:2]])

    def cache_check():
        k = key()
        items = [(rgb(t), cache.path_for(feats, k, t), k, t.image_sha256) for t in dev[:4]]
        return check_cache(adapter(), items)

    def memory():
        heads = _fold_heads("cuda")
        batches = tuple(dict.fromkeys((cfg["batch_size"], 4)))
        ts = train.TileSet(trn[: max(batches)], key(), feats)
        items = [ts[i] for i in range(len(ts))]

        def batch_fn(b):
            f = torch.stack([it[0] for it in items[:b]]).cuda().float()
            lab = torch.stack([it[1] for it in items[:b]]).cuda()
            return f, lab, torch.tensor([it[2] for it in items[:b]])
        torch.manual_seed(cfg["seed"])
        model = build_refiner(ae.CHANNELS).cuda().train()
        st, det, nums = check_memory(_memory_runner(model, batch_fn, heads, cfg, "cuda"), batches,
                                     MEMORY_LIMIT_GIB)
        nums["cldice_iters"] = cfg["cldice_iters"]
        return st, det, nums

    def overfit():
        heads = _fold_heads("cuda")
        return check_overfit(cfg, lambda c: train.TileSet(trn[:8], key(), feats, None, 0.0, c["seed"]), heads,
                             "cuda", OUT, lambda: build_refiner(ae.CHANNELS), 400)
    return {"prefix": prefix, "cache": cache_check, "memory": memory, "overfit": overfit}


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cpu-smoke", action="store_true", help="tiny random inputs on CPU; no $TEAM access")
    p.add_argument("--out", type=Path, help="result.json path (default: $TEAM/runs/gpu_checks/result.json; "
                                             "smoke writes nothing unless given)")
    a = p.parse_args(argv)
    out = a.out if (a.out or a.cpu_smoke) else OUT / "result.json"
    prev_det = torch.are_deterministic_algorithms_enabled()
    rec = {"mode": "cpu_smoke" if a.cpu_smoke else "gpu", **runlog.git_state(), "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0) if _cuda() else "cpu", "t_start": time.time()}
    results = {}
    with tempfile.TemporaryDirectory() as tmp:
        try:
            setup = _smoke_setup(tmp) if a.cpu_smoke else _gpu_setup()
        except Exception as e:  # setup failure: every check reports it
            err = e

            def setup_failed():
                raise err
            setup = dict.fromkeys(("prefix", "cache", "memory", "overfit"), setup_failed)
        try:
            torch.use_deterministic_algorithms(True)
            results["prefix_bitexact"] = run_check("prefix_bitexact", setup["prefix"])
            results["cache_equals_live"] = run_check("cache_equals_live", setup["cache"])
            torch.use_deterministic_algorithms(False)   # Lovasz cumsum backward raises in deterministic mode
            results["memory_kmax"] = run_check("memory_kmax", setup["memory"])
            results["overfit8"] = run_check("overfit8", setup["overfit"])
        finally:
            torch.use_deterministic_algorithms(prev_det)
    rec.update({"t_end": time.time(), "checks": results})
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=2) + "\n")
    code = exit_code(results)
    print(f"GPU_CHECKS_DONE exit={code} result={out}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
