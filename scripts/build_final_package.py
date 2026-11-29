#!/usr/bin/env python3
"""Assemble the final Gradescope hand-in folder (and a .zip of it) from one training run.

    python scripts/build_final_package.py --run $TEAM/runs/<run> --out $TEAM/handin/<new folder>
        [--baseline <E+H0 file>] [--checkpoint-sha256 <sha>] [--report <run>/eval_dev/report.json]
        [--encoder-licence <licence file>] [--with-encoder]

Everything is derived from <run>/run.json "config" (no encoder or recipe is named here):
  recipe   config "model" and "v2" (variant "v2"). "model" must have exactly the keys of
           cli/submission/model.RECIPE["model"]; every "v2" option must be a keyword of the submission's
           V2Refiner or equal the roadseg/v2.py V2Options default. Then build_refiner(C, recipe) must load the
           checkpoint strictly and give the same logits as the training builder roadseg.v2.build_v2 on random
           inputs (3 steps, torch.equal). Any failure: SystemExit, nothing written.
  encoder  config "encoder" = NAME of one module in ENCODER_MODULES (the modules roadseg.encoder_select can
           point ROADSEG_ENCODER_MODULE at); its constants go to weights/package.json "encoder".
  baseline the E+H0 file whose sha256 equals config "baseline_sha256": --baseline, else the report's
           "baseline", else the module's BASELINE_FILE (first one that matches). Its metadata (vit_name,
           img_size, preprocess) must equal the module's. Its vit.* tensors give package.json encoder
           "tensors_sha256" (exactly the encoder the evaluation ran) and, with --with-encoder only,
           weights/encoder.safetensors; its head.* tensors become weights/h0.safetensors.
  download the pretrained encoder is public and unchanged, so by default it is NOT bundled (course rule: only
           our own checkpoints are submitted; a link for unchanged pretrained weights). package.json encoder
           "download" {repo, file, revision, url} comes from ENCODER_DOWNLOADS (keyed by the module's
           VIT_NAME); infer.py downloads that revision and refuses weights whose tensor hash differs from
           "tensors_sha256", or takes --encoder-weights PATH. An encoder without an ENCODER_DOWNLOADS entry
           is refused unless --with-encoder (SystemExit, nothing written). --with-encoder bundles the file.
  refiner  <run>/refiner_ema.safetensors; its sha256 must equal the evaluated one: report.json
           "checkpoint_sha256" (default <run>/eval_dev/report.json) and/or --checkpoint-sha256 (both must
           agree when both exist; neither: SystemExit). The report's baseline_sha256 must equal the config's.

Contents:
  infer.py, encoder.py, README.md, requirements.txt              handin/final/
  dinov2_core.py                                                  copy of roadseg/encoders/dinov2.py
  encoders_common.py      copy of roadseg/encoders/common.py (its dinov2 import rewritten to the bundled copy)
  submission/{__init__,model,refiner,v2}.py                       copy of cli/submission/
  weights/{h0,refiner}.safetensors, weights/package.json   (encoder spec, hash, download; recipe; source)
  weights/encoder.safetensors                                     only with --with-encoder
  LICENSE_encoder.txt   --encoder-licence PATH if given, else the encoder's licence file from the local HF
                        cache ($HF_HOME/hub) if there is one; otherwise a WARNING is printed (nothing is
                        downloaded). A DINOv3 encoder (module NAME or VIT_NAME contains "dinov3") REQUIRES
                        --encoder-licence: without it SystemExit, nothing written (KL-125/144: the DINOv3
                        licence demands a copy of itself with every redistribution). The package README then
                        also gets the line "Built with DINOv3" under its title.
  SHA256SUMS            sha256 of every file above
"""

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import shutil
import sys
from dataclasses import fields
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from submission.model import RECIPE, build_refiner
from submission.v2 import V2Refiner

from roadseg.v2 import V2Options, build_v2

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "handin" / "final"
SUBMISSION_FILES = ("__init__.py", "model.py", "refiner.py", "v2.py")
PACKAGE_FILES = ("infer.py", "encoder.py", "README.md", "requirements.txt")
# encoder module -> the encode function its baseline adapter calls (handin/final/encoder.py encode_features)
ENCODER_MODULES = (("roadseg.active_encoder", "dinov2"), ("roadseg.encoders.side_v3l", "common"))
COMMON_IMPORT = "from roadseg.encoders import dinov2\n"
BUILT_WITH_DINOV3 = ("**Built with DINOv3.** The frozen encoder is a DINOv3 model; its licence is "
                     "`LICENSE_encoder.txt`.")
# VIT_NAME -> where the public, unchanged pretrained weights are (HF repo files, pinned revision)
ENCODER_DOWNLOADS = {
    "vit_large_patch16_dinov3.lvd1689m": {
        "repo": "timm/vit_large_patch16_dinov3.lvd1689m", "file": "model.safetensors",
        "revision": "30c1109559f65dea34316b0d4842d35c5771fe11",
        "url": "https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m"},
}
STRIDE = 16  # pixels per token: the refiner's stride and the adapters' grid check (side // 16)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def find_encoder(name, candidates=None):
    """(module, encode kind) whose NAME is the run's config "encoder"."""
    if candidates is None:
        candidates = [(importlib.import_module(m), kind) for m, kind in ENCODER_MODULES]
    for module, kind in candidates:
        if module.NAME == name:
            return module, kind
    raise SystemExit(f"encoder check: run config encoder {name!r} is not the NAME of any encoder module "
                     f"{[m.NAME for m, _ in candidates]}")


def package_recipe(cfg):
    """{"model", "v2"} for build_refiner from the run config; SystemExit if build_refiner cannot express
    it."""
    if cfg.get("variant") != "v2":
        raise SystemExit(f"recipe check: run variant {cfg.get('variant')!r} is not 'v2'; build_refiner "
                         "builds the submission V2Refiner only")
    model = dict(cfg["model"])
    if set(model) != set(RECIPE["model"]):
        raise SystemExit(f"recipe check: run model keys {sorted(model)} differ from RECIPE['model'] keys "
                         f"{sorted(RECIPE['model'])}")
    supported = set(inspect.signature(V2Refiner.__init__).parameters) - {"self", "feature_channels", "stride"}
    supported -= set(model)
    defaults = {f.name: f.default for f in fields(V2Options)}
    v2, unsupported = {}, {}
    for k, v in cfg.get("v2", {}).items():
        if k in supported:
            v2[k] = v
        elif k not in defaults or v != defaults[k]:
            unsupported[k] = v
    if unsupported:
        raise SystemExit(f"recipe check: run v2 options {unsupported} are not options of the submission "
                         "V2Refiner (cli/submission/v2.py) and not at their roadseg/v2.py default")
    return {"model": model, "v2": v2}


def check_equivalent(recipe, cfg, channels, state):
    """The submission model built from `recipe` loads `state` strictly and gives bit-equal logits to the
    training builder (roadseg.v2.build_v2) for 3 steps on random features (with the RGB channels if read)."""
    try:
        ours = build_refiner(channels, recipe)
        ours.load_state_dict(state, strict=True)
    except (TypeError, ValueError, RuntimeError) as e:
        raise SystemExit(f"recipe check: build_refiner({channels}, {recipe}) cannot load the checkpoint: "
                         f"{e}") from e
    train = build_v2(channels, cfg["model"], cfg.get("v2", {}))
    train.load_state_dict(state, strict=True)
    g = 2 * recipe["model"]["window"]
    gen = torch.Generator().manual_seed(0)
    extra = 3 * STRIDE * STRIDE if recipe["v2"].get("rgb_readout") else 0
    f = torch.randn(1, channels + extra, g, g, generator=gen)
    if extra:
        f[:, channels:] = torch.rand(1, extra, g, g, generator=gen)
    y = 4 * torch.randn(1, 1, g * STRIDE, g * STRIDE, generator=gen)
    outs = []
    with torch.inference_mode():
        for m in (ours.eval(), train.eval()):
            z, yk = m.initialize(f.clone(), y.clone()), y.clone()
            for _ in range(3):
                z, yk = m.step(f.clone(), z, yk)
            outs.append(yk)
    if not torch.equal(*outs):
        raise SystemExit(f"recipe check: build_refiner logits differ from roadseg.v2.build_v2 after 3 steps "
                         f"(max abs diff {(outs[0] - outs[1]).abs().max().item():.3g})")


def find_baseline(want_sha, candidates):
    tried = []
    for path in candidates:
        if path is None:
            continue
        path = Path(path)
        if not os.access(path, os.R_OK):
            tried.append(f"{path} (not readable)")
            continue
        got = sha256(path)
        if got == want_sha:
            return path
        tried.append(f"{path} (sha256 {got})")
    raise SystemExit(f"baseline check: no readable E+H0 file has the run's baseline_sha256 {want_sha}; tried "
                     f"{tried}; pass --baseline")


def check_baseline_meta(path, module):
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    want = {"vit_name": module.VIT_NAME, "img_size": str(module.IMG_SIZE), "preprocess": module.PREPROCESS}
    got = {k: meta.get(k) for k in want}
    if got != want:
        raise SystemExit(f"baseline check: {path} metadata {got} != encoder module {module.__name__} {want}")
    return meta


def licence_file(vit_name):
    """A LICENSE* file of timm/<vit_name> in the local Hugging Face cache, or None."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    snaps = hub / f"models--timm--{vit_name}" / "snapshots"
    found = sorted(snaps.glob("*/LICENSE*")) if snaps.is_dir() else []
    return (found[0] if found else None), snaps


def is_dinov3(module):
    return any("dinov3" in str(getattr(module, a, "")).lower() for a in ("NAME", "VIT_NAME"))


def dinov3_readme(text):
    """README text with the DINOv3 licence attribution line under its first line (the title)."""
    title, _, rest = text.partition("\n")
    return f"{title}\n\n{BUILT_WITH_DINOV3}\n{rest}"


def load_package_encoder(out):
    """handin/final/encoder.py from the built folder (so the hash is computed by the code infer.py runs)."""
    sys.path.insert(0, str(out))
    try:
        spec = importlib.util.spec_from_file_location("_final_package_encoder", out / "encoder.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(out))
    return mod


def build(run, out, baseline=None, checkpoint_sha=None, report=None, encoders=None, make_zip=True,
          encoder_licence=None, with_encoder=False, downloads=None):
    run = Path(run)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new folder")
    cfg = json.loads((run / "run.json").read_text())["config"]
    recipe = package_recipe(cfg)
    module, kind = find_encoder(cfg.get("encoder"), encoders)
    download = (ENCODER_DOWNLOADS if downloads is None else downloads).get(module.VIT_NAME)
    if download is None and not with_encoder:
        raise SystemExit(f"download check: no public download is recorded for encoder {module.VIT_NAME} "
                         "(ENCODER_DOWNLOADS), so the package cannot fetch it; pass --with-encoder to "
                         "bundle weights/encoder.safetensors (nothing written)")
    encoder_licence = Path(encoder_licence) if encoder_licence is not None else None
    if encoder_licence is not None and not (encoder_licence.is_file() and encoder_licence.stat().st_size):
        raise SystemExit(f"licence check: --encoder-licence {encoder_licence} is not a non-empty file")
    if is_dinov3(module) and encoder_licence is None:
        raise SystemExit(f"licence check: encoder {module.NAME} is a DINOv3 model, whose licence requires "
                         "shipping a copy of it; pass --encoder-licence PATH (nothing written)")
    report = Path(report) if report else run / "eval_dev" / "report.json"
    rep = json.loads(report.read_text()) if report.is_file() else {}
    if rep and rep.get("baseline_sha256") != cfg["baseline_sha256"]:
        raise SystemExit(f"baseline check: {report} baseline_sha256 {rep.get('baseline_sha256')} != run "
                         f"config {cfg['baseline_sha256']}")
    expected = {v for v in (rep.get("checkpoint_sha256"), checkpoint_sha) if v}
    if len(expected) != 1:
        raise SystemExit(f"checkpoint check: need exactly one evaluated sha256 for refiner_ema.safetensors, "
                         f"got {sorted(expected)} from {report} and --checkpoint-sha256")
    ckpt = run / "refiner_ema.safetensors"
    ckpt_sha = sha256(ckpt)
    if ckpt_sha not in expected:
        raise SystemExit(f"checkpoint check: {ckpt} sha256 {ckpt_sha} != evaluated {expected.pop()}")
    base = find_baseline(cfg["baseline_sha256"], (baseline, rep.get("baseline"), module.BASELINE_FILE))
    meta = check_baseline_meta(base, module)
    sd = load_file(str(base))
    vit_sd = {k[4:]: v.contiguous() for k, v in sd.items() if k.startswith("vit.")}
    head_sd = {k[5:]: v.contiguous() for k, v in sd.items() if k.startswith("head.")}
    if head_sd["0.weight"].shape[1] != module.CHANNELS:
        raise SystemExit(f"baseline check: H0 reads {head_sd['0.weight'].shape[1]} channels, encoder module "
                         f"{module.__name__} has CHANNELS {module.CHANNELS}")
    check_equivalent(recipe, cfg, module.CHANNELS, load_file(str(ckpt)))
    common_src = (REPO / "roadseg" / "encoders" / "common.py").read_text()
    if common_src.count(COMMON_IMPORT) != 1:
        raise SystemExit(f"copy check: roadseg/encoders/common.py must contain {COMMON_IMPORT!r} exactly "
                         "once")
    if encoder_licence:
        licence, snaps = encoder_licence, "--encoder-licence"
    else:
        licence, snaps = licence_file(module.VIT_NAME)

    (out / "weights").mkdir(parents=True)
    (out / "submission").mkdir()
    for name in PACKAGE_FILES:
        shutil.copy2(SRC / name, out / name)
    if is_dinov3(module):
        (out / "README.md").write_text(dinov3_readme((SRC / "README.md").read_text()))
    shutil.copy2(REPO / "roadseg" / "encoders" / "dinov2.py", out / "dinov2_core.py")
    bundled = common_src.replace(COMMON_IMPORT, "import dinov2_core as dinov2\n")
    (out / "encoders_common.py").write_text(bundled)
    for name in SUBMISSION_FILES:
        shutil.copy2(REPO / "cli" / "submission" / name, out / "submission" / name)
    weights = out / "weights"
    shutil.copy2(ckpt, weights / "refiner.safetensors")
    parts = [("h0", head_sd)] + ([("encoder", vit_sd)] if with_encoder else [])
    for name, tensors in parts:
        save_file(tensors, str(weights / f"{name}.safetensors"),
                  metadata={"source_sha256": cfg["baseline_sha256"]})
    tensors_sha = load_package_encoder(out).state_dict_hash(vit_sd)  # the tensors the evaluation ran
    spec = {"name": module.NAME, "module": module.__name__, "vit_name": module.VIT_NAME,
            "img_size": module.IMG_SIZE, "patch": module.IMG_SIZE // module.GRID, "grid": module.GRID,
            "channels": module.CHANNELS, "preprocess": module.PREPROCESS, "encode": kind,
            "tensors_sha256": tensors_sha, "baseline_metadata": meta}
    if download is not None:
        spec["download"] = dict(download)
    source = {"run": run.name, "checkpoint_sha256": ckpt_sha, "baseline_sha256": cfg["baseline_sha256"],
              "train_git_head": [s.get("git_head") for s in json.loads((run / "run.json").read_text())
                                 .get("segments", [])]}
    (weights / "package.json").write_text(
        json.dumps({"encoder": spec, "recipe": recipe, "source": source}, indent=2) + "\n")
    if licence:
        shutil.copy2(licence, out / "LICENSE_encoder.txt")
    else:
        print(f"WARNING: no licence file for encoder {module.VIT_NAME} under {snaps} (local HF cache, "
              "$HF_HOME/hub); the package has no LICENSE_encoder.txt: add the licence text by hand before "
              "handing in (nothing was downloaded)")
    shutil.rmtree(out / "__pycache__", ignore_errors=True)  # left by load_package_encoder's import
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    msg = f"FINAL_PACKAGE_DONE {out} encoder {module.NAME} bundled {with_encoder} recipe {json.dumps(recipe)}"
    if make_zip:
        archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        msg += f" zip {archive} ({Path(archive).stat().st_size / 2**20:.1f} MiB)"
    print(msg)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="training run folder (run.json, refiner_ema)")
    p.add_argument("--out", type=Path, required=True, help="new package folder; the zip goes next to it")
    p.add_argument("--baseline", type=Path, help="E+H0 file (default: the report's, else the module's)")
    p.add_argument("--checkpoint-sha256", help="evaluated sha256 of refiner_ema (default: from --report)")
    p.add_argument("--report", type=Path, help="evaluation report.json (default <run>/eval_dev/report.json)")
    p.add_argument("--encoder-licence", type=Path, help="licence file of the encoder weights, copied to "
                   "LICENSE_encoder.txt; required when the encoder is a DINOv3 model")
    p.add_argument("--with-encoder", action="store_true", help="also bundle weights/encoder.safetensors (the "
                   "default relies on the public download recorded in package.json)")
    a = p.parse_args(argv)
    build(a.run, a.out, a.baseline, a.checkpoint_sha256, a.report, encoder_licence=a.encoder_licence,
          with_encoder=a.with_encoder)


if __name__ == "__main__":
    main()
