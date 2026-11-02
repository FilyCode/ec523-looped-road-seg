#!/usr/bin/env python3
"""Assemble the midway Gradescope hand-in folder (and a .zip of it) from the repo and the team weights.

    python scripts/build_midway_package.py --out $TEAM/handin/midway_2026-11-02 [--with-encoder]

Contents (README.md in handin/midway/ explains them to the grader):
  infer.py, dinov2_encoder.py, README.md, requirements.txt      handin/midway/
  dinov2_core.py                                                 copy of roadseg/encoders/dinov2.py
  submission/{__init__,model,refiner,v2}.py                      copy of cli/submission/ (midway model, D020)
  weights/refiner.safetensors   $TEAM/runs/v2s_strip_s13/refiner_ema.safetensors (sha256 checked, D020)
  weights/h0.safetensors        the head.* tensors of the baseline file the midway model was evaluated with
  weights/encoder_tensors.sha256  tensor hash of the frozen encoder E (infer.py refuses any other weights)
  weights/encoder.safetensors   only with --with-encoder (about 355 MB); else infer.py downloads E (timm)
  SHA256SUMS                    sha256 of every file above
"""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

try:
    from scripts import _bootstrap  # noqa: F401
except ImportError:
    import _bootstrap  # noqa: F401

from safetensors.torch import load_file, save_file

from roadseg import active_encoder as ae
from roadseg.encoders import dinov2
from roadseg.paths import TEAM

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "handin" / "midway"
REFINER = TEAM / "runs" / "v2s_strip_s13" / "refiner_ema.safetensors"
REFINER_SHA = "b1b65433672cdb3861db58106f0f924efe6532274ea7a77bbece5d6612399a0a"  # D020, eval_dev_submission
BASELINE_SHA = "5b8a77b3723444c99f5d183ef685363a4e01be3f59feb54e5e9e4105fe9a9dbf"  # same report.json
SUBMISSION_FILES = ("__init__.py", "model.py", "refiner.py", "v2.py")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def encoder_hash(out):
    sys.path.insert(0, str(out))  # the built folder: dinov2_encoder.py next to its dinov2_core.py copy
    import dinov2_encoder  # handin copy: the same function infer.py checks with

    vit = dinov2.build_vit(ae.VIT_NAME, ae.IMG_SIZE)
    vit.load_state_dict(load_file(str(ae.ENCODER_FILE)), strict=True)
    return dinov2_encoder.state_dict_hash(vit.state_dict())


def build(out, with_encoder):
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new folder")
    for path, want in ((REFINER, REFINER_SHA), (ae.BASELINE_FILE, BASELINE_SHA)):
        if sha256(path) != want:
            raise SystemExit(f"{path}: sha256 differs from the evaluated midway model ({want})")
    (out / "weights").mkdir(parents=True)
    (out / "submission").mkdir()
    for name in ("infer.py", "dinov2_encoder.py", "README.md", "requirements.txt"):
        shutil.copy2(SRC / name, out / name)
    shutil.copy2(REPO / "roadseg" / "encoders" / "dinov2.py", out / "dinov2_core.py")
    for name in SUBMISSION_FILES:
        shutil.copy2(REPO / "cli" / "submission" / name, out / "submission" / name)
    shutil.copy2(REFINER, out / "weights" / "refiner.safetensors")
    sd = load_file(str(ae.BASELINE_FILE))
    save_file(
        {k[5:]: v.contiguous() for k, v in sd.items() if k.startswith("head.")},
        str(out / "weights" / "h0.safetensors"),
        metadata={"source_sha256": BASELINE_SHA},
    )
    (out / "weights" / "encoder_tensors.sha256").write_text(
        f"{encoder_hash(out)}  {ae.VIT_NAME} img_size {ae.IMG_SIZE}\n"
    )
    if with_encoder:
        shutil.copy2(ae.ENCODER_FILE, out / "weights" / "encoder.safetensors")
    shutil.rmtree(out / "__pycache__", ignore_errors=True)  # left by encoder_hash's import; not part of the hand-in
    files =sorted(p for p in out.rglob("*") if p.is_file())
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
    print(f"MIDWAY_PACKAGE_DONE {out} zip {archive} ({Path(archive).stat().st_size / 2**20:.1f} MiB)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--with-encoder", action="store_true")
    a = p.parse_args(argv)
    build(a.out, a.with_encoder)


if __name__ == "__main__":
    main()
