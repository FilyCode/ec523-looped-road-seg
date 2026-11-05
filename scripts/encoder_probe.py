#!/usr/bin/env python3
"""Plumbing probe for an encoder swap: same tiles, same H0 head, two encoders (W3 groundwork).

Encodes a seeded sample of dev tiles with two or more encoders and runs the SAME trained H0 head on each
set of features, then scores the K=0 mask with the staff metric. Nothing is trained and nothing is cached.

Why this is a plumbing test and not an experiment: H0 was fitted to one encoder's feature basis, so a
different encoder's features are uninterpreted, not merely worse. The expected result for any arm other
than the control is A near zero. What the probe actually checks is that the swapped path produces the
right geometry end to end -- patch size, grid, channels, dtype -- before W3 spends GPU-hours assuming it.
A control arm that does NOT reproduce the known dev K0 score means the harness is wrong, not the encoder.

`roadseg/encoders/dinov2.py:encode` derives the token grid from a patch size fixed at 14, so it cannot
serve a patch-16 model; `encode_any` below mirrors it exactly (same resize, normalisation, bf16 autocast,
half().float()) with the patch size read from the model instead. It is the reference for the eventual
shared edit (KL-011: the encoder switch touches five modules).

No encoder name or channel count appears in this file: every arm comes from the command line, and the
control's weights default to active_encoder.ENCODER_FILE. See scripts/qsub/encoder_probe.qsub for the
invocation the committed result used (the hardcode scan in tests/test_active_encoder.py covers scripts/).

Usage: encoder_probe.py --arm NAME=<timm-model>@<px>[:WEIGHTS] --arm NAME=<timm-model>@<px>[:WEIGHTS]
       --manifest splits/manifests/dev.json --n 40 --out OUT.json
       [--save-masks DIR --verify-against EVAL_DIR] [--device cuda]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from safetensors.torch import load_file

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from common import load_manifest, write_json  # staff
from metrics import Counts, image_counts, summarize  # staff

from roadseg import active_encoder as ae  # noqa: E402
from roadseg.encoders import dinov2  # noqa: E402
from roadseg.runlog import git_state  # noqa: E402

_ = _bootstrap
ROAD, IGNORE = 3, 0
TILE = 1024                 # staff tile side; the refiner assumes TILE/16 = 64 feature tokens
SEED = 523_005              # picks which tiles to look at only; 523 is the staff stress seed
LIMITATION = ("plumbing probe, not a comparison: the H0 head is the one trained on the control encoder, so a "
              "non-control arm scores near zero by construction. Use W3 (head retrained per arm) to compare "
              "encoders. Few tiles, one head, no seeds.")


def encode_any(vit, rgb, img_size, patch):
    """dinov2.encode with the patch size read from the model instead of hardcoded to 14."""
    mean = rgb.new_tensor(dinov2.MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(dinov2.STD).view(1, 3, 1, 1)
    x = torch.nn.functional.interpolate(rgb, size=(img_size, img_size), mode="bilinear",
                                        align_corners=False, antialias=True)
    x = (x - mean) / std
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=rgb.device.type == "cuda"):
        t = vit.forward_features(x)
    t = t[:, vit.num_prefix_tokens:]
    g = img_size // patch
    return t.transpose(1, 2).reshape(rgb.shape[0], -1, g, g).half().float()


def verify_against(eval_dir, name, masks_dir, tiles):
    """Does the control arm reproduce a run_eval dir's stored pred_k0 masks on the same tiles?

    The probe's own correctness check, in the spirit of pinholes.report_check: the control rebuilds a
    first guess that already exists on disk, so if the two disagree the harness is wrong and no arm's
    number means anything. Small per-pixel differences are expected -- the stored masks were produced on
    a different GPU under bf16 autocast -- so the gate is 0.999 agreement on every tile, not equality.
    """
    out, agree, total = [], 0, 0
    for t in tiles:
        a = np.asarray(Image.open(Path(eval_dir) / "pred_k0" / "masks" / f"{t['tile']}.png")) > 0
        b = np.asarray(Image.open(Path(masks_dir) / name / f"{t['tile']}.png")) > 0
        out.append({"tile": t["tile"], "stored_road_px": int(a.sum()), "probe_road_px": int(b.sum()),
                    "differing_px": int((a != b).sum()), "agreement": float((a == b).mean())})
        agree += int((a == b).sum())
        total += a.size
    worst = min((r["agreement"] for r in out), default=1.0)
    return {"eval_dir": str(eval_dir), "arm": name, "pixel_agreement": agree / max(total, 1),
            "worst_tile_agreement": worst,
            "status": "OK" if worst >= 0.999 else "MISMATCH", "tiles": out}


def parse_arm(s):
    """NAME=VIT_NAME@IMG_SIZE[:WEIGHTS] -> (name, vit_name, img_size, weights or None)."""
    name, rest = s.split("=", 1)
    spec, _, weights = rest.partition(":")
    vit_name, _, img = spec.partition("@")
    return name, vit_name, int(img), (Path(weights) if weights else None)


def build(vit_name, img_size, weights, device):
    """The timm model with our saved weights; pretrained=False so nothing is fetched at run time."""
    vit = timm.create_model(vit_name, pretrained=False, img_size=img_size)
    sd = load_file(str(weights)) if weights else load_file(str(ae.ENCODER_FILE))
    vit.load_state_dict(sd, strict=True)
    return vit.to(device).eval().requires_grad_(False)


def load_head(device):
    """The full-Train H0 head out of the staff-style baseline file (E + H0)."""
    sd = load_file(str(ae.BASELINE_FILE), device="cpu")
    head = dinov2.H0Head(ae.CHANNELS)
    head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")}, strict=True)
    return head.to(device).eval().requires_grad_(False)


def tile(row, device):
    """(rgb [1,3,H,W] in [0,1], raw course label array). Staff image_counts derives road/valid itself."""
    with Image.open(row["image"]) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    with Image.open(row["label"]) as im:
        lab = np.asarray(im)
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device), lab


def run(arms, manifest, n, device, out_masks=None, verify=None, verify_arm="ctl"):
    t0 = time.time()
    rows = sorted(load_manifest(manifest), key=lambda r: r["id"])
    rng = np.random.default_rng(SEED)
    pick = [rows[i] for i in sorted(rng.choice(len(rows), size=min(n, len(rows)), replace=False))]
    head = load_head(device)

    results = {}
    for name, vit_name, img_size, weights in arms:
        vit = build(vit_name, img_size, weights, device)
        patch = vit.patch_embed.patch_size[0]
        grid = img_size // patch
        geom = {"vit_name": vit_name, "img_size": img_size, "patch": patch, "grid": grid,
                "channels": int(vit.embed_dim), "weights": str(weights or ae.ENCODER_FILE),
                "grid_matches_tile_stride16": grid == TILE // 16,
                "channels_match_head": int(vit.embed_dim) == ae.CHANNELS}
        total, per_tile = Counts(), []
        for row in pick:
            rgb, lab = tile(row, device)
            with torch.no_grad():
                f = encode_any(vit, rgb, img_size, patch)
                logits = dinov2.h0_logits(head, f, rgb.shape[-2:])
            prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy().astype(np.float32)
            c = image_counts(prob, lab)         # staff metric applies valid = label != 0 itself
            total = total + c
            # The staff runner saves the RAW threshold, not prob >= 0.5 & valid: a mask may hold road
            # inside no-data. rural/3479 is entirely such pixels (valid is 49% of the tile), so masking
            # here would read 0 where the stored mask reads 11340. strata.empty_first_guess reads these
            # raw masks too, so "empty first guess" (KL-018) is a statement about the unmasked mask.
            pred = prob >= 0.5
            valid = lab != IGNORE
            per_tile.append({"tile": row["id"], "pred_road_px": int(pred.sum()),
                             "pred_road_px_in_valid": int((pred & valid).sum()),
                             "gt_road_px": int(((lab == ROAD) & valid).sum()),
                             "valid_fraction": float(valid.mean()),
                             "empty_mask": not bool(pred.any()),
                             "A": summarize(c)["quality"]})
            if out_masks:
                d = Path(out_masks) / name
                (d / row["id"]).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray((pred.astype(np.uint8) * 255)).save(d / f"{row['id']}.png")
        results[name] = {**geom, "pooled": summarize(total), "tiles": per_tile,
                         "feature_stats": {"mean": float(f.mean()), "std": float(f.std()),
                                           "shape": list(f.shape)}}
        del vit
        if device == "cuda":
            torch.cuda.empty_cache()

    check = {"status": "not_requested"}
    if verify:
        if not out_masks:
            raise ValueError("--verify-against needs --save-masks: it compares the written masks")
        if verify_arm not in results:
            raise ValueError(f"--verify-arm {verify_arm!r} is not one of {sorted(results)}")
        check = verify_against(verify, verify_arm, out_masks, results[verify_arm]["tiles"])

    return {**git_state(), "manifest": str(manifest), "n_tiles": len(pick), "device": device,
            "head": str(ae.BASELINE_FILE), "head_channels": ae.CHANNELS, "seed": SEED,
            "arms": results, "control_check": check, "limitation": LIMITATION,
            "seconds": round(time.time() - t0, 1)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", action="append", required=True, help="NAME=VIT@SIZE[:WEIGHTS] (repeatable)")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--save-masks", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--verify-against", type=Path, default=None,
                   help="a run_eval dir; checks the control arm against its stored pred_k0 masks")
    p.add_argument("--verify-arm", default="ctl")
    a = p.parse_args(argv)
    res = run([parse_arm(s) for s in a.arm], a.manifest, a.n, a.device, a.save_masks,
              a.verify_against, a.verify_arm)
    write_json(a.out, res)
    for name, r in res["arms"].items():
        q = r["pooled"]
        print(f"{name:6} patch={r['patch']} grid={r['grid']}x{r['grid']} ch={r['channels']} "
              f"geom_ok={r['grid_matches_tile_stride16'] and r['channels_match_head']}  "
              f"A={q['quality']:.4f} IoU={q['road_iou']:.4f} "
              f"empty={sum(t['empty_mask'] for t in r['tiles'])}/{len(r['tiles'])}")
    chk = res["control_check"]
    print(f"control check: {chk['status']}"
          + (f"  pixel agreement {chk['pixel_agreement']:.6f}, worst tile "
             f"{chk['worst_tile_agreement']:.6f} vs {chk['eval_dir']}"
             if chk["status"] != "not_requested" else ""))
    if chk["status"] == "MISMATCH":
        print("CONTROL MISMATCH: the harness does not reproduce the stored first guess; "
              "no arm's number is meaningful.", file=sys.stderr)
        sys.exit(1)
    return res


if __name__ == "__main__":
    main()
