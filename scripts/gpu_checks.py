#!/usr/bin/env python3
"""GPU checks before full training (plan Task 10). One `CHECK <name> PASS|FAIL|SKIP <detail>` line each.

1 prefix_bitexact   staff predict_tensor at K=2 and K=4 on 2 dev tiles; steps 0-2 equal bit for bit.
2 cache_equals_live adapter(rgb) features (fp16) == cached features, 4 dev tiles, torch.equal.
3 memory_kmax       unroll_loss + backward, 6 steps (step_weights_k6) and 4 steps, full tiles;
                    PASS only if the 6-step peak <= 32 GiB at the config batch size (ruling R10);
                    batch 4 is measured only when batch 8 does not fit (reported;
                    a fit at batch 4 is still FAIL).
4 overfit8          own loop (ruling R9: not train.fit): one fixed batch of 8 Train tiles, AdamW,
                    20-step linear warmup then constant LR, 600 steps, no EMA/checkpoints/DataLoader;
                    weights [1.0] then [0, 0, 0, 1.0]; mean(last 20 losses) < 0.3 x mean(first 5).
The model is K_FINAL (cli/submission/model.py), not RECIPE: the inputs are encoder features without
the RGB tile the RECIPE's RGB readout reads, and z is assumed a tensor (KL-114, KL-131).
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
from submission.model import K_FINAL, build_refiner  # noqa: E402  (K_FINAL: plain features, KL-114)

from roadseg import active_encoder as ae  # noqa: E402
from roadseg import cache, data, paths, runlog, train  # noqa: E402
from roadseg.encoders import dinov2  # noqa: E402
from roadseg.losses import targets  # noqa: E402

CHECKS = ("prefix_bitexact", "cache_equals_live", "memory_kmax", "overfit8")
MEMORY_LIMIT_GIB = 32.0          # handout target
OVERFIT_RATIO = 0.3
OVERFIT_WEIGHTS = ([1.0], [0.0, 0.0, 0.0, 1.0])
OVERFIT_STEPS, OVERFIT_WARMUP = 600, 20
OVERFIT_FIRST, OVERFIT_LAST = 5, 20  # loss means compared: first 5 steps vs last 20
LOG_EVERY = 50                   # loss trace kept in result.json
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
    batches[0] is the config batch size: PASS only if its 6-step peak is measured and <= limit (R10).
    Otherwise the smaller batches are measured and reported, and the check FAILs either way."""
    nums = {"limit_gib": limit, "config_batch": batches[0], "runs": [], "fits_at_batch": None}

    def fmt(r):
        return f"{r['peak_gib']:.2f}" if r["state"] == "measured" else r["state"]

    def fits(r):
        return r["state"] == "measured" and r["peak_gib"] <= limit
    for b in batches:
        r6 = {"batch": b, "steps": 6, **run(b, "step_weights_k6")}
        r4 = {"batch": b, "steps": 4, **run(b, "step_weights")}
        nums["runs"] += [r6, r4]
        if r6["state"] == "no_cuda":
            return "SKIP", f"no CUDA: ran 6- and 4-step backward at batch={b}, peak not measurable", nums
        if fits(r6):
            nums["fits_at_batch"] = b
            if b == batches[0]:
                return "PASS", f"batch={b} peak6={fmt(r6)} peak4={fmt(r4)} GiB <= {limit:g}", nums
            break
    tried = "; ".join(f"batch={r['batch']} steps={r['steps']} peak={fmt(r)}" for r in nums["runs"])
    if nums["fits_at_batch"] is not None:
        nxt = (f"batch {nums['fits_at_batch']} fits; config batch_size={batches[0]} must change "
               "before training")
    else:
        nxt = "needs truncated-backprop follow-up"
    return "FAIL", f"config batch={batches[0]} over {limit:g} GiB ({tried}); {nxt}", nums


def judge_overfit(losses, ratio=OVERFIT_RATIO, first_n=OVERFIT_FIRST, last_n=OVERFIT_LAST):
    """losses: one float per step. PASS iff mean(last last_n) < ratio x mean(first first_n), all finite."""
    if len(losses) < first_n + last_n:
        return "FAIL", f"{len(losses)} steps, need >= {first_n + last_n} to show a trend", {}
    if not all(math.isfinite(x) for x in losses):
        bad = next(i for i, x in enumerate(losses) if not math.isfinite(x))
        return "FAIL", f"nonfinite loss at step {bad}", {}
    first, last = float(np.mean(losses[:first_n])), float(np.mean(losses[-last_n:]))
    nums = {"first_mean": first, "last_mean": last, "ratio": last / first if first else float("inf")}
    return ("PASS" if last < ratio * first else "FAIL"), \
        f"first{first_n}={first:.4f} last{last_n}={last:.4f} ratio={nums['ratio']:.3f}", nums


def overfit_losses(model, f, y0, gt, valid, weights, cfg, steps, warmup=OVERFIT_WARMUP):
    """Plain loop on one fixed batch: AdamW, linear warmup then constant LR, grad clip. Returns losses."""
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))
    losses = []
    for _ in range(steps):
        loss = train.unroll_loss(model, f, y0, gt, valid, weights, cfg["cldice_iters"], cfg["loss_weights"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        sched.step()
        losses.append(loss.item())
    return losses


def check_overfit(build, f, y0, gt, valid, cfg, steps=OVERFIT_STEPS):
    """For each OVERFIT_WEIGHTS: fresh model (seed cfg['seed']), overfit_losses, judge_overfit."""
    nums = {"steps": steps, "warmup": OVERFIT_WARMUP, "batch": int(f.shape[0]), "runs": []}
    details, status = [], "PASS"
    for w in OVERFIT_WEIGHTS:
        torch.manual_seed(cfg["seed"])
        model = build().to(f.device).train()
        t0 = time.time()
        losses = overfit_losses(model, f, y0, gt, valid, list(w), cfg, steps)
        sec = time.time() - t0
        st, det, n = judge_overfit(losses)
        trace = [{"step": i, "loss": losses[i]} for i in range(0, len(losses), LOG_EVERY)]
        nums["runs"].append({"weights": list(w), "k": len(w), "status": st, "seconds": sec, **n,
                             "log": trace + [{"step": len(losses) - 1, "loss": losses[-1]}]})
        details.append(f"K={len(w)} {det} sec={sec:.0f}")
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
    inner = [r["peak_gib"] for r in nums.get("runs", [])
             if isinstance(r, dict) and r.get("peak_gib") is not None]
    if peak is not None and inner:   # memory_kmax resets the counter per run: report the max over runs
        peak = max(peak, *inner)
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


class _SmokeTiles:
    def __init__(self, n=8):
        self.lab = torch.ones(n, 64, 64, dtype=torch.uint8)
        self.lab[:, 16:48, :] = 3
        self.f = torch.zeros(n, SMOKE_C, SMOKE_GRID, SMOKE_GRID, dtype=torch.float16)
        self.f[:, 0, 1:3, :] = 1


SMOKE_CFG = {"seed": 1, "lr": 3e-3, "weight_decay": 0.0, "batch_size": 8, "grad_clip": 1.0,
             "cldice_iters": 3, "loss_weights": [1.0, 1.0, 0.5],
             "step_weights": [0.2, 0.2, 0.1, 0.5], "step_weights_k6": [0.2, 0.2, 0.1, 0.4, 0.05, 0.05]}
SMOKE_OVERFIT_STEPS = 60


def smoke_overfit_batch():
    """Fixed toy batch of 8 (f, y0, gt, valid), as the GPU path builds from 8 cached Train tiles."""
    ts = _SmokeTiles(8)
    torch.manual_seed(0)
    heads = [dinov2.H0Head(SMOKE_C).eval().requires_grad_(False) for _ in range(2)]
    f = ts.f.float()
    y0 = train.oof_y0(heads, f, torch.arange(8) % 2, ts.lab.shape[-2:])
    return (f, y0, *targets(ts.lab))


def _smoke_setup(tmp):
    adapter, images = smoke_adapter_and_images(4)
    torch.manual_seed(0)
    model = build_refiner(adapter.feature_channels, K_FINAL).eval()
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
            _memory_runner(build_refiner(SMOKE_C, K_FINAL).train(), batch_fn, heads, SMOKE_CFG, "cpu"),
            (2,), MEMORY_LIMIT_GIB),
        "overfit": lambda: check_overfit(lambda: build_refiner(SMOKE_C, K_FINAL), *smoke_overfit_batch(),
                                         SMOKE_CFG, SMOKE_OVERFIT_STEPS),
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
        model = build_refiner(ae.CHANNELS, K_FINAL).cuda().eval()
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
        model = build_refiner(ae.CHANNELS, K_FINAL).cuda().train()
        st, det, nums = check_memory(_memory_runner(model, batch_fn, heads, cfg, "cuda"), batches,
                                     MEMORY_LIMIT_GIB)
        nums["cldice_iters"] = cfg["cldice_iters"]
        return st, det, nums

    def overfit():
        heads = _fold_heads("cuda")
        ts = train.TileSet(trn[:8], key(), feats)            # clean variant, no stress
        items = [ts[i] for i in range(len(ts))]
        f = torch.stack([it[0] for it in items]).cuda().float()
        lab = torch.stack([it[1] for it in items]).cuda()
        y0 = train.oof_y0(heads, f, torch.tensor([it[2] for it in items]), lab.shape[-2:])
        return check_overfit(lambda: build_refiner(ae.CHANNELS, K_FINAL), f, y0, *targets(lab), cfg)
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
