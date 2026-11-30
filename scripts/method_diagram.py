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
With --model final the FINAL model is drawn (docs/results/final_model/run.json, the committed copy of the
final run; built with roadseg.v2.build_v2 as scripts/run_eval.py builds a v2 refiner) to
method_diagram_final.{png,pdf}: DINOv3-L/16 encoder (pinned download, from
build_final_package.ENCODER_DOWNLOADS), our all-data H0, the v2 core (depthwise-7x7 mixer, MixFFN),
smoother, RGB guide, and the final loss terms. Labels come from the run
config and the code, as above.
Without the flag the output is the v1 figure.
Usage: method_diagram.py [--config configs/refiner_v1.json] [--out-dir docs/figures]
                         [--model v1|submission|final]  (--config default: run.json for final)
"""
import argparse
import inspect
import json
import re
import sys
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
from submission.v2 import LOCAL_KERNELS, MixFFN  # noqa: E402

from roadseg import active_encoder  # noqa: E402
from roadseg.encoders import side_v3l  # noqa: E402
from roadseg.v2 import V2Refiner, bounded_update, build_v2  # noqa: E402

if str(Path(__file__).parent) not in sys.path:  # train_refiner does a plain `import _bootstrap`
    sys.path.insert(0, str(Path(__file__).parent))
import train_refiner  # noqa: E402
from build_final_package import ENCODER_DOWNLOADS  # noqa: E402

_ = _bootstrap
REPO = Path(__file__).resolve().parents[1]
FINAL_RUN = REPO / "docs" / "results" / "final_model" / "run.json"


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


def _v2_step_constants(opts):
    """(tanh scale inside the tokeniser, update cap) of the v2 refiner: the scale parsed from
    V2Refiner._answer_input, the cap from V2Options (bounded_update's source is checked; damp must be 1)."""
    tok = re.search(r"torch\.tanh\(previous_logits / (\d+)\)", inspect.getsource(V2Refiner._answer_input))
    upd = re.search(r"cap \* torch\.tanh\(delta / cap\)", inspect.getsource(bounded_update))
    if not tok or not upd or opts.damp != 1.0 or opts.state != "carry":
        raise RuntimeError("v2 step (answer tokeniser, bounded_update, damp, state) no longer matches the "
                           "parser in method_diagram.py")
    return tok.group(1), f"{opts.cap:g}"


def final_labels(run_cfg):
    """Label strings of the FINAL model diagram, from the run config (docs/results/final_model/run.json
    "config") and a V2Refiner built from it at the encoder's channel count."""
    if run_cfg["variant"] != "v2" or run_cfg["encoder"] != side_v3l.NAME:
        raise RuntimeError(f"final diagram draws variant v2 on encoder {side_v3l.NAME}; config has "
                           f"variant {run_cfg['variant']!r}, encoder {run_cfg['encoder']!r}")
    m = run_cfg["model"]
    net = build_v2(side_v3l.CHANNELS, m, run_cfg["v2"])
    if net.rgb is None or net.smooth is None or not isinstance(net.core.blocks[0].mlp, MixFFN):
        raise RuntimeError("final diagram draws rgb_readout, smooth and mixffn; the built model lacks one")
    blocks, stride, ng = net.core.blocks, net.stride, net.global_tokens.shape[0]
    tok_scale, cap = _v2_step_constants(net.opts)
    shifts = sorted({b.shift for b in blocks})
    dl = ENCODER_DOWNLOADS[side_v3l.VIT_NAME]
    h0 = train_refiner.run_baseline_file(run_cfg).stem
    lw, st = run_cfg["loss_weights"], run_cfg["step_weights"]
    prog, ih = run_cfg["progress"], run_cfg["interior_w"]
    tv, k_a, k_b = run_cfg["tversky"], len(st), len(run_cfg["step_weights_k6"])
    kh = LOCAL_KERNELS[run_cfg["v2"]["local"]]
    blk = blocks[0]
    pc = _n_params(net.core)
    c1, c2 = net.rgb.stem[0].out_channels, net.rgb.stem[2].out_channels
    lab = {
        "image": "image x",
        "encoder": (f"frozen encoder E: DINOv3-L/16\n"
                    f"{side_v3l.IMG_SIZE} px, {side_v3l.GRID}x{side_v3l.GRID} grid, features at 1/{stride}\n"
                    f"not bundled: downloaded from Hugging Face\n{dl['repo']}\n"
                    f"revision {dl['revision'][:8]}, or --encoder-weights"),
        "feat": f"features f\n{side_v3l.CHANNELS} channels",
        "head": f"head H0, frozen (trained by us)\nall-data head\n{h0}",
        "y0": "initial logits y0",
        "fproj": f"fproj: Conv 1x1 + GroupNorm\n(f to d={net.d}), every step",
        "ytok": (f"answer tokeniser\nPixelUnshuffle({stride}) of tanh(y/{tok_scale})\n"
                 f"Linear({net.ytok.in_features} to d={net.d})"),
        "state": (f"carried state z_t\n{ng} global tokens\n+ one token per\n1/{stride} cell, d={net.d}"),
        "readout": (f"readout Linear(d={net.d} to {net.readout.out_features}), PixelShuffle({stride})\n"
                    f"gives delta; smoother Conv{net.smooth.kernel_size[0]}x{net.smooth.kernel_size[1]}\n"
                    f"+ RGB term Conv3x3(g * delta)"),
        "rgb": (f"RGB guide g (once per image)\nConv3x3(3 to {c1}), GELU,\n"
                f"Conv3x3({c1} to {c2})\non the full-res image"),
        "update": f"y(t+1) = y(t) + {cap} tanh(delta/{cap})",
        "loop": f"K times, same weights\n(training K = {k_a}; K = {k_b} with p(K={k_b})={run_cfg['p_k6']:g})",
        "loss": (f"loss at every step: L_t = {lw[0]:g} BCE + {lw[1]:g} Lovasz + {lw[2]:g} soft clDice\n"
                 f"+ {tv['w']:g} Tversky(alpha {tv['alpha']:g}, beta {tv['beta']:g}) "
                 f"+ {ih['lam']:g} interior-hole (r={ih['r']})\n"
                 f"orientation auxiliary head, weight {run_cfg['aux']['orient_w']:g}\n"
                 f"step weights w_t = {_fmt(st)} (t = 1 to {k_a}); "
                 f"with p(K={k_b})={run_cfg['p_k6']:g}: {_fmt(run_cfg['step_weights_k6'])}\n"
                 f"progress loss prog{prog['m']}: n of up to {prog['m']} steps without gradient, then up to "
                 f"{prog['window']} with gradient,\nweight alpha = {prog['alpha']:g} "
                 f"(total = {1 - prog['alpha']:g} L_unroll + {prog['alpha']:g} L_prog)"),
        "znext": "z(t+1)",
        "core_title": (f"shared core R_theta (same weights at every step): {len(blocks)} blocks, d={net.d}, "
                       f"{pc / 1e6:.2f} M parameters"),
        "mix": (f"local mixer (grid tokens)\nLayerNorm\ndepthwise {kh[0][0]}x{kh[0][1]}\n"
                f"zero-init Linear(d, d), residual\n{_n_params(blk.local) / 1e3:.0f} k parameters per block"),
        "attn": (f"window attention\n{blk.h} heads, window {m['window']}\nshift {shifts[-1]} on odd blocks\n"
                 f"+ {ng} global tokens\nresidual"),
        "mlp": (f"MixFFN\nd to {blk.mlp.fc1.out_features},\ndepthwise {blk.mlp.dw.kernel_size[0]}x"
                f"{blk.mlp.dw.kernel_size[1]},\nGELU, to d\nresidual"),
    }
    lab["core_sub"] = "every block: local mixer, then attention, then MixFFN"
    lab["core"] = "\n".join((lab["core_title"], lab["mix"], lab["attn"], lab["mlp"]))
    lab["core_params"] = f"{pc:,}"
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


def _core_blocks(ax, lab, trained, fs=6.8):
    """Submitted model: the core as a container with one block's three stages (mixer, attention, MLP)."""
    _box(ax, (0.17, 0.33), (0.50, 0.21), "", fc="#fdf5e6")
    sub = lab.get("core_sub", "every block: strip mixer, then attention, then MLP")
    ax.text(0.42, 0.515, lab["core_title"] + "\n" + sub,
            ha="center", va="center", fontsize=8.5, linespacing=1.3)
    for x, w, key in ((0.18, 0.15, "mix"), (0.35, 0.18, "attn"), (0.555, 0.10, "mlp")):
        _box(ax, (x, 0.345), (w, 0.13), lab[key], fc=trained, fs=fs)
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


def draw_final(lab):
    """The final model: public frozen DINOv3-L encoder, our frozen H0, the v2 core, the RGB guide."""
    fig, ax = plt.subplots(figsize=(15, 9.5))
    ax.set_xlim(-0.02, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    pretrained, ours_frozen, trained, loss = "#dfe6ee", "#e3f0dc", "#fbe9c9", "#f6d5d5"
    _box(ax, (0.02, 0.84), (0.09, 0.09), lab["image"], fc="white")
    _box(ax, (0.14, 0.81), (0.27, 0.15), lab["encoder"], fc=pretrained, fs=8)
    _box(ax, (0.45, 0.84), (0.08, 0.09), lab["feat"], fc="white", fs=8.5)
    _box(ax, (0.57, 0.82), (0.17, 0.13), lab["head"], fc=ours_frozen, fs=8)
    _box(ax, (0.78, 0.84), (0.13, 0.09), lab["y0"], fc="white")
    _arrow(ax, (0.11, 0.885), (0.14, 0.885))
    _arrow(ax, (0.41, 0.885), (0.45, 0.885))
    _arrow(ax, (0.53, 0.885), (0.57, 0.885))
    _arrow(ax, (0.74, 0.885), (0.78, 0.885))
    _box(ax, (0.17, 0.62), (0.24, 0.10), lab["fproj"], fc=trained, fs=9)
    _box(ax, (0.62, 0.62), (0.29, 0.10), lab["ytok"], fc=trained, fs=9)
    _arrow(ax, (0.49, 0.84), (0.34, 0.72))
    _arrow(ax, (0.84, 0.84), (0.80, 0.72))
    _core_blocks(ax, lab, trained, fs=7.8)
    _arrow(ax, (0.29, 0.62), (0.29, 0.54))
    _arrow(ax, (0.76, 0.62), (0.60, 0.54))
    _box(ax, (0.02, 0.35), (0.11, 0.15), lab["state"], fc="white", fs=8)
    _arrow(ax, (0.13, 0.425), (0.17, 0.425))
    _state_feedback(ax, lab)
    _box(ax, (0.17, 0.19), (0.21, 0.09), lab["rgb"], fc=trained, fs=7.5)
    _box(ax, (0.41, 0.19), (0.25, 0.09), lab["readout"], fc=trained, fs=8)
    _arrow(ax, (0.58, 0.33), (0.58, 0.28))
    _arrow(ax, (0.38, 0.235), (0.41, 0.235))
    ax.plot([-0.005, 0.01], [0.885, 0.885], lw=1.4, color="#33415c")   # image to the RGB guide
    ax.plot([-0.005, -0.005], [0.885, 0.235], lw=1.4, color="#33415c")
    _arrow(ax, (-0.005, 0.235), (0.17, 0.235))
    _box(ax, (0.70, 0.19), (0.21, 0.09), lab["update"], fc=trained, fs=10)
    _arrow(ax, (0.66, 0.235), (0.70, 0.235))
    _box(ax, (0.20, 0.02), (0.71, 0.12), lab["loss"], fc=loss, fs=8.5)
    _arrow(ax, (0.805, 0.19), (0.805, 0.14))
    ax.add_patch(FancyArrowPatch((0.93, 0.235), (0.93, 0.67), arrowstyle="-|>", mutation_scale=16, lw=2.2,
                                 color="#b5472f", connectionstyle="arc3,rad=0.0"))
    _arrow(ax, (0.91, 0.235), (0.93, 0.235), color="#b5472f")
    _arrow(ax, (0.93, 0.67), (0.91, 0.67), color="#b5472f")
    ax.text(0.945, 0.46, lab["loop"], rotation=90, fontsize=9.5, color="#b5472f", ha="center", va="center")
    entries = ((pretrained, "frozen, public pretrained\n(downloaded, not bundled)"),
               (ours_frozen, "frozen, trained by us\n(all-data head)"), (trained, "trained (refiner)"),
               (loss, "training only"))
    for i, (c, t) in enumerate(entries):
        y = 0.50 - 0.055 * i
        ax.add_patch(FancyBboxPatch((0.70, y - 0.012), 0.025, 0.03, boxstyle="round,pad=0.003", fc=c,
                                    ec="#33415c"))
        ax.text(0.735, y + 0.003, t, fontsize=8.5, va="center")
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=None,
                   help="refiner config (v1, submission) or run.json (final); default per --model")
    p.add_argument("--out-dir", type=Path, default=REPO / "docs" / "figures")
    p.add_argument("--model", choices=("v1", "submission", "final"), default="v1")
    a = p.parse_args(argv)
    sub = a.model == "submission"
    if a.model == "final":
        fig = draw_final(final_labels(json.loads((a.config or FINAL_RUN).read_text())["config"]))
    else:
        cfg = json.loads((a.config or REPO / "configs" / "refiner_v1.json").read_text())
        fig = draw(labels(cfg, submission=sub), submission=sub)
    stem = {"v1": "method_diagram", "submission": "method_diagram_submission",
            "final": "method_diagram_final"}[a.model]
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
