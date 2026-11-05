#!/usr/bin/env python3
"""Draw the looped refiner as a block diagram (PNG + PDF).

Every label comes from configs/refiner_v1.json or from the code: the LoopRefiner is built from the
config and its modules are inspected (stride, token widths, depth, heads, window, shifts, global
tokens); the update cap and the tanh scaling are parsed out of LoopRefiner.step; the encoder name from
roadseg.active_encoder. A label that cannot be derived raises instead of falling back to a typed value.
With --model submission the submitted midway model (cli/submission/model.py RECIPE: v1 plus the strip local
mixer before attention in every block, cli/submission/v2.py) is drawn instead, to
method_diagram_submission.{png,pdf}; model sizes then come from the MIDWAY recipe (the submitted midway
model) built by build_refiner.
Without the flag the output is the v1 figure.
Usage: method_diagram.py [--config configs/refiner_v1.json] [--out-dir docs/figures] [--model v1|submission]
"""
import argparse
import inspect
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap
from submission.model import MIDWAY, build_refiner  # noqa: E402
from submission.refiner import LoopRefiner  # noqa: E402  (staff cli/ on the path via _bootstrap)
from submission.v2 import LOCAL_KERNELS  # noqa: E402

from roadseg import active_encoder  # noqa: E402

_ = _bootstrap
REPO = Path(__file__).resolve().parents[1]


def _fmt(ws):
    return ", ".join(f"{w:g}" for w in ws)


def _step_constants():
    """(tanh scale inside the tokeniser, update cap) parsed from LoopRefiner.step's source."""
    src = inspect.getsource(LoopRefiner.step)
    tok = re.search(r"torch\.tanh\(previous_logits / (\d+)\)", src)
    upd = re.search(r"previous_logits \+ (\d+) \* torch\.tanh\(delta / (\d+)\)", src)
    if not tok or not upd or upd.group(1) != upd.group(2):
        raise RuntimeError("LoopRefiner.step no longer matches the parser in method_diagram.py")
    return tok.group(1), upd.group(1)


def _n_params(module):
    return sum(p.numel() for p in module.parameters())


def labels(cfg, submission=False):
    """Label strings of the diagram, keyed by box; derived from cfg and from a LoopRefiner built from it.
    submission=True: sizes from the MIDWAY recipe (strip s13, D020) built by `build_refiner`; adds the keys
    mix / attn / mlp / core_title."""
    m = MIDWAY["model"] if submission else cfg["model"]
    if submission:
        net = build_refiner(8, MIDWAY)
    else:
        net = LoopRefiner(feature_channels=8, d=m["d"], depth=m["depth"], heads=m["heads"],
                          window=m["window"], n_global=m["n_global"])
    blocks = net.core.blocks
    stride = net.stride
    tok_scale, cap = _step_constants()
    shifts = sorted({b.shift for b in blocks})
    lw = cfg["loss_weights"]
    k_a, k_b = len(cfg["step_weights"]), len(cfg["step_weights_k6"])
    lab = {
        "image": "image x",
        "encoder": f"frozen encoder E\n{active_encoder.VIT_NAME}\nfeatures at 1/{stride} resolution",
        "feat": "features f",
        "head": "frozen head H0",
        "y0": "initial logits y0",
        "fproj": f"fproj: Conv 1x1 + GroupNorm\n(f to d={net.d}), every step",
        "ytok": (f"answer tokeniser\nPixelUnshuffle({stride}) of tanh(y/{tok_scale})\n"
                 f"Linear({net.ytok.in_features} to d={net.d})"),
        "core": (f"shared core R_theta (same weights at every step)\n"
                 f"{len(blocks)} blocks, {blocks[0].h} heads, d={net.d}\n"
                 f"window {m['window']} attention (shifts {', '.join(map(str, shifts))}) "
                 f"+ {net.global_tokens.shape[0]} global tokens"),
        "state": (f"carried state z_t\n{net.global_tokens.shape[0]} global tokens\n"
                  f"+ one token per\n1/{stride} cell, d={net.d}"),
        "readout": (f"readout Linear(d={net.d} to {net.readout.out_features})\n"
                    f"PixelShuffle({stride}) gives delta"),
        "update": f"y(t+1) = y(t) + {cap} tanh(delta/{cap})",
        "loop": f"K times, same weights\n(training K = {k_a}; K = {k_b} with p(K={k_b})={cfg['p_k6']:g})",
        "loss": (f"loss at every step: L_t = {lw[0]:g} BCE + {lw[1]:g} Lovasz + {lw[2]:g} soft clDice\n"
                 f"step weights w_t = {_fmt(cfg['step_weights'])} (t = 1 to {k_a})\n"
                 f"with p(K={k_b})={cfg['p_k6']:g}: w_t = {_fmt(cfg['step_weights_k6'])}"),
        "znext": "z(t+1)",
    }
    if submission:
        kh = LOCAL_KERNELS[MIDWAY["v2"]["local"]]
        blk = blocks[0]
        lab["core_title"] = (f"shared core R_theta (same weights at every step): {len(blocks)} blocks, "
                             f"d={net.d}, {_n_params(net.core) / 1e6:.2f} M parameters")
        lab["mix"] = (f"strip local mixer (grid tokens)\nLayerNorm\n"
                      f"depthwise {kh[0][0]}x{kh[0][1]} + {kh[1][0]}x{kh[1][1]}\n"
                      f"zero-init Linear(d, d), residual\n"
                      f"{_n_params(blk.local) / 1e3:.0f} k parameters per block")
        lab["attn"] = (f"window attention\n{blk.h} heads, window {m['window']}\n"
                       f"shift {shifts[-1]} on odd blocks\n"
                       f"+ {net.global_tokens.shape[0]} global tokens\nresidual")
        lab["mlp"] = f"MLP\nd to {blk.mlp[0].out_features}\nto d\nresidual"
        lab["core"] = "\n".join((lab["core_title"], lab["mix"], lab["attn"], lab["mlp"]))
    return lab


def _box(ax, xy, wh, text, fc="#e8eef7", ec="#33415c", fs=9, bold=False):
    x, y = xy
    w, h = wh
    style = "round,pad=0.01,rounding_size=0.015"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def _arrow(ax, p, q, rad=0.0, color="#33415c", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.4, color=color, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))


def _core_blocks(ax, lab, trained):
    """Submitted model: the core as a container with one block's three stages (mixer, attention, MLP)."""
    _box(ax, (0.17, 0.33), (0.50, 0.21), "", fc="#fdf5e6")
    ax.text(0.42, 0.515, lab["core_title"] + "\nevery block: strip mixer, then attention, then MLP",
            ha="center", va="center", fontsize=8.5, linespacing=1.3)
    for x, w, key in ((0.18, 0.15, "mix"), (0.35, 0.18, "attn"), (0.555, 0.10, "mlp")):
        _box(ax, (x, 0.345), (w, 0.13), lab[key], fc=trained, fs=6.8)
    _arrow(ax, (0.335, 0.41), (0.35, 0.41))
    _arrow(ax, (0.535, 0.41), (0.555, 0.41))


def _state_feedback(ax, lab):
    """Submitted model: the core output (after the last block and the final norm) feeds the readout and, as
    z(t+1), the carried-state box that enters the core at the next step (LoopRefiner.step returns z, y)."""
    y = 0.315
    ax.plot([0.58], [y], "o", color="#33415c", ms=4)  # branch point on the core-output arrow
    ax.plot([0.58, 0.075], [y, y], ls="--", lw=1.4, color="#33415c")
    _arrow(ax, (0.075, y), (0.075, 0.35), ls="--")
    ax.text(0.09, y - 0.008, lab["znext"] + " = core output", fontsize=8.5, va="top", ha="left")


def draw(lab, submission=False):
    fig, ax = plt.subplots(figsize=(15, 8.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    frozen, trained, loss = "#dfe6ee", "#fbe9c9", "#f6d5d5"
    # row 1: frozen staff front end
    _box(ax, (0.02, 0.84), (0.09, 0.09), lab["image"], fc="white")
    _box(ax, (0.15, 0.82), (0.24, 0.13), lab["encoder"], fc=frozen, fs=8)
    _box(ax, (0.43, 0.84), (0.09, 0.09), lab["feat"], fc="white")
    _box(ax, (0.58, 0.84), (0.13, 0.09), lab["head"], fc=frozen)
    _box(ax, (0.77, 0.84), (0.14, 0.09), lab["y0"], fc="white")
    _arrow(ax, (0.11, 0.885), (0.15, 0.885))
    _arrow(ax, (0.39, 0.885), (0.43, 0.885))
    _arrow(ax, (0.52, 0.885), (0.58, 0.885))
    _arrow(ax, (0.71, 0.885), (0.77, 0.885))
    # row 2: tokenisers
    _box(ax, (0.17, 0.62), (0.24, 0.10), lab["fproj"], fc=trained)
    _box(ax, (0.62, 0.62), (0.29, 0.10), lab["ytok"], fc=trained)
    _arrow(ax, (0.47, 0.84), (0.34, 0.72))              # f to fproj
    _arrow(ax, (0.84, 0.84), (0.80, 0.72))              # y0 to the answer tokeniser (first step)
    # row 3: core with carried state
    if submission:
        _core_blocks(ax, lab, trained)
    else:
        _box(ax, (0.17, 0.35), (0.50, 0.15), lab["core"], fc=trained, bold=False, fs=10)
    top = 0.54 if submission else 0.50
    _arrow(ax, (0.29, 0.62), (0.29, top))
    _arrow(ax, (0.76, 0.62), (0.60, top), rad=0.0)
    _box(ax, (0.02, 0.35), (0.11, 0.15), lab["state"], fc="white", fs=8)
    _arrow(ax, (0.13, 0.425), (0.17, 0.425))
    if submission:
        _state_feedback(ax, lab)
    else:
        _arrow(ax, (0.30, 0.35), (0.30, 0.28), rad=0.0, ls="--")
        ax.text(0.31, 0.30, lab["znext"], fontsize=9, va="center")
    # row 4: readout and update
    _box(ax, (0.40, 0.19), (0.20, 0.11), lab["readout"], fc=trained)
    if submission:
        _arrow(ax, (0.58, 0.345), (0.58, 0.30))  # core output (last block, final norm)
    else:
        _arrow(ax, (0.50, 0.35), (0.50, 0.30))
    _box(ax, (0.66, 0.19), (0.25, 0.11), lab["update"], fc=trained, fs=10)
    _arrow(ax, (0.60, 0.245), (0.66, 0.245))
    # loss and loop
    _box(ax, (0.50, 0.01), (0.41, 0.11), lab["loss"], fc=loss, fs=8.5)
    _arrow(ax, (0.785, 0.19), (0.785, 0.12))
    ax.add_patch(FancyArrowPatch((0.93, 0.245), (0.93, 0.67), arrowstyle="-|>", mutation_scale=16, lw=2.2,
                                 color="#b5472f", connectionstyle="arc3,rad=0.0"))
    _arrow(ax, (0.91, 0.245), (0.93, 0.245), color="#b5472f")
    _arrow(ax, (0.93, 0.67), (0.91, 0.67), color="#b5472f")
    ax.text(0.945, 0.46, lab["loop"], rotation=90, fontsize=9.5, color="#b5472f", ha="center", va="center")
    # legend
    for i, (c, t) in enumerate(((frozen, "frozen (staff)"), (trained, "trained"), (loss, "training only"))):
        ax.add_patch(FancyBboxPatch((0.02, 0.17 - 0.05 * i), 0.025, 0.03, boxstyle="round,pad=0.003", fc=c,
                                    ec="#33415c"))
        ax.text(0.055, 0.185 - 0.05 * i, t, fontsize=9, va="center")
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "refiner_v1.json")
    p.add_argument("--out-dir", type=Path, default=REPO / "docs" / "figures")
    p.add_argument("--model", choices=("v1", "submission"), default="v1")
    a = p.parse_args(argv)
    cfg = json.loads(a.config.read_text())
    sub = a.model == "submission"
    fig = draw(labels(cfg, submission=sub), submission=sub)
    stem = "method_diagram_submission" if sub else "method_diagram"
    a.out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ext in ("png", "pdf"):
        path = a.out_dir / f"{stem}.{ext}"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        written.append(path)
    plt.close(fig)
    return written


if __name__ == "__main__":
    main()
