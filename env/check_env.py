"""Fail loudly if the team env drifted. Run: python env/check_env.py [--gpu]

Checks the things that silently broke before: a CPU-only torch replacing the CUDA build,
and staff-pinned versions changing. Prints ENV_OK on success, exits 1 otherwise.
"""
import argparse
import sys
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPECTED = {"torchvision": "0.21.0", "timm": "1.0.30"}


def staff_pins():
    pins = {}
    for line in (REPO / "cli" / "requirements.txt").read_text().splitlines():
        name, _, version = line.strip().partition("==")
        if name:
            pins[name] = version
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="also require a visible CUDA device")
    args = parser.parse_args()
    problems = []
    if sys.version_info[:2] != (3, 12):
        problems.append(f"python {sys.version.split()[0]}, expected 3.12")
    for name, version in {**staff_pins(), **EXPECTED}.items():
        try:
            found = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"{name} missing")
            continue
        if found.split("+")[0] != version:
            problems.append(f"{name} {found}, expected {version}")

    import torch
    if torch.version.cuda != "12.4":
        problems.append(f"torch {torch.__version__} has CUDA {torch.version.cuda}, expected 12.4 "
                        "(a conda install probably replaced the pip wheel)")
    installer = Path(metadata.distribution("torch")._path, "INSTALLER")  # noqa: SLF001
    if installer.exists() and installer.read_text().strip() != "pip":
        problems.append(f"torch installed by {installer.read_text().strip()}, expected pip")
    if args.gpu and not torch.cuda.is_available():
        problems.append("--gpu given but no CUDA device is visible")

    try:
        import timm
    except ImportError:
        problems.append("timm cannot be imported")
    else:
        for pattern in ("vit_base_patch14_dinov2*", "*dinov3*sat493m*", "convnext_tiny*"):
            if not timm.list_models(pattern, pretrained=True):
                problems.append(f"timm {timm.__version__} lists no pretrained model for {pattern}")

    for p in problems:
        print("ENV_PROBLEM:", p)
    print("torch", torch.__version__, "cuda", torch.version.cuda,
          "| gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
    print("ENV_OK" if not problems else "ENV_FAIL")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
