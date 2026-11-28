#!/usr/bin/env python3
"""v2 ablation screen (DECISIONS D018 + amendment): arm table, configs, manifests, array-task stages,
promotion and smoke helpers.

Subcommands:
  make-configs [--out DIR] [--wave 1|2|3|4 | --arms a,b]
                                             write <arm>.json (overrides deep-merged on refiner_v1.json) into
                                             $TEAM/runs/screen/cfg/; refuses to change an existing file
  manifest --seeds 11[,12,13] --tag T [--arms a,b | --wave 2|3] [--exclude a,b]
                                             write $TEAM/runs/screen/manifest_<T>.tsv (a header line,
                                             then one row per task: arm seed config run variant
                                             config_sha256)
  task-line --manifest M --index N           print "arm seed config run variant eval_manifest eval_name" of
                                             task N (1-based) after checking the config's sha256 (CV rows:
                                             and the eval manifest's) against the manifest; screen rows: dev
                                             into eval_dev, CV rows: their fold manifest into eval_cv
  eval-baseline --manifest M --index N       print the baseline file of task N: the default baseline for a
                                             screen row; for a CV row encoder + head x{k}, built once, checked
  train-action RUN_DIR                       print skip | resume | fresh (amendment B1)
  prep-eval [--eval-name eval_dev] RUN_DIR   print skip | run; moves an eval dir without report.json to
                                             <eval-name>.partial.<epoch seconds> (amendment I3)
  cv-fold-manifests                          write splits/manifests/cv5_v1_fold{0..4}.json (staff format,
                                             every labelled tile of the fold); refuses to change a file
  cv-make-configs [--arms] [--rounds 0,..,4|final] [--out DIR]
                                             write cv5_<arm>_r<k>.json / cv5_<arm>_final.json (arm config +
                                             fold_scheme cv5_v1 + cv_round) into $TEAM/runs/screen/cfg/
  cv-manifest --tag T [--arms] [--rounds]    write $TEAM/runs/screen/manifest_<T>.tsv with CV_MANIFEST_COLS
                                             (seed 11, round-major), run by scripts/qsub/screen_run.qsub
  promote [--runs DIR] [--arms a,b] [--wave 1|3] [--names]
                                             s11 score >= mean(base s11-s13 score) - margin(); a missing
                                             report (or a null score) is the state `missing`, never
                                             promoted or dropped
  list-arms [--wave 1|2|3|4|5] [--exclude a,b]   print the arm names of a wave (default 1), space-separated
  smoke-prep --out DIR [--arms a,b]          write <arm>_probe.json (p_k6 = 1, largest progress draw) and the
                                             4-tile dev manifest smoke_dev4.json
  smoke-check RUN_DIR PROBE_DIR ARM          print SMOKE_OK / SMOKE_FAIL <arm> with peak CUDA GiB
  compare-logs RUN_A RUN_B                   M5: loss_log.json equality (and EMA weight sha256)

`base` (v1, trained from 893cffe by jobs 8280322-4) is never in ARMS or a manifest. Wave 2 (plan
docs/history/plans/2026-10-28-wave2-loo.md): WAVE2 = kitchen with one change each; its arms are picked
by name (--arms, or list-arms --wave 2) and are never in a default (all-arms) selection. Wave 3 (plan
docs/history/plans/2026-10-28-wave3.md, D021): WAVE3 = W3_REF's overrides with one change each (--wave 3;
promote --wave 3 thresholds on W3_REF); the reference arm itself is made with its own wave. Wave 4: WAVE4 =
W4_REF (w3_gridd4) with one change each (--wave 4), plus two placebos for the pooled controls. W-loop
("wave 5", Rocio's own track, D037): WAVE5 = W5_REF (w4_rgb) with one change each (--wave 5), 10-epoch short
screen only so far; promote() does not support wave 5 (D026 verdicts have always been read by hand).
"""
import argparse
import copy
import enum
import hashlib
import importlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from scripts import _bootstrap
except ImportError:
    import _bootstrap

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from roadseg import data, paths, train
from roadseg.encoder_select import active_encoder as ae  # ROADSEG_ENCODER_MODULE; never import it directly
from roadseg.encoders import dinov2
from roadseg.v2 import V2Options

REPO = _bootstrap.REPO
V1_CONFIG = REPO / "configs" / "refiner_v1.json"
SCREEN = paths.TEAM / "runs" / "screen"
RUNS = paths.TEAM / "runs"
SEEDS = (11, 12, 13)
BASE = "base"
NON_TRAINING = frozenset({"name", "model", "v2", "variant"})  # read by the builder / run log, not by fit
MANIFEST_COLS = ("arm", "seed", "config", "run", "variant", "config_sha256")
# T10 CV rows add the scored fold and its eval manifest (path relative to the repo root, the job's cwd)
CV_MANIFEST_COLS = MANIFEST_COLS + ("cv_round", "eval_manifest", "eval_manifest_sha256")
# what encoder_select loads when ROADSEG_ENCODER_MODULE is unset, and its NAME; a manifest or run.json
# without a recorded encoder is taken to be this one
DEFAULT_ENCODER_MODULE = "roadseg.active_encoder"
DEFAULT_ENCODER = importlib.import_module(DEFAULT_ENCODER_MODULE).NAME
DEV_MANIFEST = "splits/manifests/dev.json"  # screen rows: eval on dev with the default baseline into eval_dev

# Arm name -> overrides, deep-merged on configs/refiner_v1.json (dicts merge, everything else replaces).
ARMS: dict[str, dict] = {
    # simplify (nostate: diagnostic only, D018 amendment)
    "nostate": {"v2": {"state": "none"}},
    "noglobal": {"model": {"n_global": 0}},
    "depth1": {"model": {"depth": 1}},
    "d96": {"model": {"d": 96}},
    "window4": {"model": {"window": 4}},
    "nocldice": {"loss_weights": [1.0, 1.0, 0.0]},
    # readout
    "smooth": {"v2": {"smooth": True}},
    "icnr": {"v2": {"readout": "icnr"}},
    "convex": {"v2": {"readout": "convex"}},
    "twostage": {"v2": {"readout": "twostage"}},
    # architecture additions
    "gate": {"v2": {"gate": True}},
    "mixffn": {"v2": {"ffn": "mixffn"}},
    "dw7": {"v2": {"local": "dw7"}},
    "strip": {"v2": {"local": "strip"}},
    "axial": {"v2": {"axial": True}},
    "global16": {"model": {"n_global": 16}},
    "depth6": {"model": {"depth": 6}},
    "d256": {"model": {"d": 256, "heads": 8}},
    "cap16": {"v2": {"cap": 16.0}},
    # training additions
    "y0noise": {"y0_noise": {"p": 0.5}},
    "progress": {"progress": {"m": 6, "alpha": 0.5}},
    "edgeloss": {"edge_w": 30.0},  # owner ruling 2026-10-26 (10 measured 9.9% loss share; plan wanted 20-30%)
    "detach": {"detach_y": True},
    "latew": {"step_weights": [0.1, 0.2, 0.3, 0.4]},
    "randk": {"random_k": {"kmax": 6}, "p_k6": 0.0},
    "subset": {"answer_subset": {"pmax": 0.5}},
    "fixedpoint": {"fixed_point_w": 0.2},
    "orient": {"aux": {"orient_w": 0.5, "conn_w": 0.0}},
    "conn": {"aux": {"orient_w": 0.0, "conn_w": 0.5}},
    "skelrecall": {"skel_recall_w": 0.5},
    "long60": {"epochs": 60},
    "stress50": {"stress_fraction": 0.5},
    "gridflip": {"grid_flip": {"p": 0.5}},
    "flipcache": {"flip_cache": {"p": 0.5}},
    "featmask": {"feat_mask": {"p": 0.5}},
    "cldice03": {"loss_weights": [1.0, 1.0, 0.3]},
    # combinations (reported, no verdict)
    "kitchen": {"v2": {"smooth": True, "gate": True, "ffn": "mixffn", "local": "dw7"},
                "y0_noise": {"p": 0.5}, "progress": {"m": 6, "alpha": 0.5}, "edge_w": 30.0,
                "aux": {"orient_w": 0.5, "conn_w": 0.0}},
    "big": {"model": {"d": 256, "heads": 8, "depth": 6, "n_global": 16}, "v2": {"readout": "convex"}},
    # placebos (their d_s is the seed-paired null spread)
    "placebo_draw": {"placebo_draw": True},
    "placebo_param": {"v2": {"placebo_param": True}},
}

KINDS: dict[str, str] = {
    "nostate": "diagnostic",
    **{a: "simplify" for a in ("noglobal", "depth1", "d96", "window4", "nocldice")},
    **{a: "readout" for a in ("smooth", "icnr", "convex", "twostage")},
    **{a: "addition" for a in ("gate", "mixffn", "dw7", "strip", "axial", "global16", "depth6", "d256",
                               "cap16", "y0noise", "progress", "edgeloss", "detach", "latew", "randk",
                               "subset", "fixedpoint", "orient", "conn", "skelrecall", "long60", "stress50",
                               "gridflip", "flipcache", "featmask", "cldice03")},
    "kitchen": "combo", "big": "combo",
    "placebo_draw": "placebo", "placebo_param": "placebo",
}




def _without(over, *path):
    """A deep copy of `over` with the key at `path` removed (a part left out of kitchen)."""
    out = copy.deepcopy(over)
    node = out
    for p in path[:-1]:
        node = node[p]
    del node[path[-1]]
    return out


def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# Wave 2: leave-one-out from kitchen (each = the kitchen overrides with exactly one change).
_K = ARMS["kitchen"]
WAVE2: dict[str, dict] = {
    "k_nosmooth": _without(_K, "v2", "smooth"),
    "k_nogate": _without(_K, "v2", "gate"),
    "k_nomixffn": _without(_K, "v2", "ffn"),
    "k_nolocal": _without(_K, "v2", "local"),
    "k_strip": {**_K, "v2": {**_K["v2"], "local": "strip"}},
    "k_noy0noise": _without(_K, "y0_noise"),
    "k_noprogress": _without(_K, "progress"),
    "k_noedge": _without(_K, "edge_w"),
    "k_noorient": _without(_K, "aux"),
    "k_placebo": {**_K, "placebo_draw": True},
    # D018 amendment-2 outcome (2026-10-29): kitchen minus the removable parts (gate, edge loss); dw7 stays
    "k_final": _without(_without(_K, "v2", "gate"), "edge_w"),
}
KINDS2: dict[str, str] = {**{a: "loo" for a in WAVE2}, "k_strip": "swap", "k_placebo": "placebo",
                          "k_final": "final"}
# Wave 3 (plan docs/history/plans/2026-10-28-wave3.md, D021): every arm = the reference recipe W3_REF with
# one change. W3_REF is the one place to flip if the wave-2 recipe verdict changes (k_final -> kitchen).
W3_REF = "k_final"
# y0strong: signals.corrupt_y0 defaults are erase_px (32,128), gap_px (4,16), blob_px (16,64), width (4,12);
# all four size ranges x1.5 (counts of erasures / blobs and p_wipe unchanged), p 0.5 -> 0.8.
Y0_STRONG = {"p": 0.8, "erase_px": [48, 192], "gap_px": [6, 24], "blob_px": [24, 96], "width": [6, 18]}


def build_wave3(ref):
    """(arms, kinds) of wave 3 for reference arm `ref`. Each arm is the reference overrides deep-merged with
    one change, except the identification pair (relative to v1, from kitchen). w3_edge10 exists only when
    the reference keeps the edge loss."""
    r = {**ARMS, **WAVE2}[ref]
    one = lambda change: _merge(r, change)  # noqa: E731
    k = ARMS["kitchen"]
    arms = {
        # A. mirrors, rotations
        "w3_gridflip": ("addition", one({"grid_flip": {"p": 0.5}})),
        "w3_gridd4": ("addition", one({"grid_flip": {"p": 0.5, "group": "d4"}})),
        "w3_flipcache": ("addition", one({"flip_cache": {"p": 0.5}})),
        "w3_rotcache": ("addition", one({"rot_cache": {"p": 0.5}})),
        # B. withholding, prediction
        "w3_featmask": ("addition", one({"feat_mask": {"p": 0.5}})),
        "w3_y0strong": ("addition", one({"y0_noise": Y0_STRONG})),
        "w3_subsetroad": ("addition", one({"answer_subset": {"pmax": 0.5, "mode": "road"}})),
        "w3_znoise": ("addition", one({"state_noise": {"p": 0.5, "sigma": 0.5}})),
        "w3_resid": ("addition", one({"resid_focus": {"lam": 1.0}})),
        "w3_stress50": ("addition", one({"stress_fraction": 0.5})),
        # C. road prediction, connectors
        "w3_conn": ("addition", one({"aux": {"conn_w": 0.5}})),
        "w3_dirfield": ("addition", one({"aux": {"dir_w": 0.5}})),
        "w3_skelrecall": ("addition", one({"skel_recall_w": 0.5})),
        "w3_skeltok": ("addition", one({"v2": {"ytok": "skel"}})),
        "w3_cldice07": ("addition", one({"loss_weights": [1.0, 1.0, 0.7]})),
        # D. readout, smoothing (judged on fill16)
        "w3_icnr": ("readout", one({"v2": {"readout": "icnr"}})),
        "w3_convex": ("readout", one({"v2": {"readout": "convex"}})),
        "w3_twostage": ("readout", one({"v2": {"readout": "twostage"}})),
        "w3_smooth5": ("readout", one({"v2": {"smooth_k": 5}})),
        **({"w3_edge10": ("readout", one({"edge_w": 10.0}))} if "edge_w" in r else {}),
        # E. architecture, small -> big
        "w3_depth1": ("simplify", one({"model": {"depth": 1}})),
        "w3_noglobal": ("simplify", one({"model": {"n_global": 0}})),
        "w3_d96": ("simplify", one({"model": {"d": 96}})),
        "w3_window4": ("simplify", one({"model": {"window": 4}})),
        "w3_axial": ("addition", one({"v2": {"axial": True}})),
        "w3_d256": ("addition", one({"model": {"d": 256, "heads": 8}})),
        "w3_depth6": ("addition", one({"model": {"depth": 6}})),
        "w3_global16": ("addition", one({"model": {"n_global": 16}})),
        # grad_accum 2: the worst-case probe (K 6 + largest progress draw) ran out of memory on a 44 GiB L40S
        # (smoke 8340549); compute-only, but not the exact full-batch gradient (train.py batch_step docstring)
        "w3_big": ("addition", one({"model": {"d": 256, "heads": 8, "depth": 6, "n_global": 16},
                                    "v2": {"axial": True}, "grad_accum": 2})),
        # F. identification: kitchen's training-only half / architecture half, relative to v1
        "w3_ktrain": ("ident", _without(k, "v2")),
        "w3_karch": ("ident", {"v2": copy.deepcopy(k["v2"])}),
        # G. null
        "w3_placebo_draw": ("placebo", one({"placebo_draw": True})),
        "w3_placebo_param": ("placebo", one({"v2": {"placebo_param": True}})),
    }
    return {a: o for a, (_, o) in arms.items()}, {a: kind for a, (kind, _) in arms.items()}


WAVE3, KINDS3 = build_wave3(W3_REF)
# Wave 4 (owner 2026-11-02, cheap first): reference = the best wave-3 arm (w3_gridd4, 51.28); each arm is that
# recipe with one change; the two placebos plus the reference seeds are the pooled controls (D021 rule).
W4_REF = "w3_gridd4"
W4_SHORT_EPOCHS = 10  # one third of the full 30 (owner 2026-11-02)
# T6 enrichment ranges (roadseg/enrich.py; the smoke job 8396650 used these: 0.73 s/step vs 0.74 cached)
W4_ENRICH = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.3, "hue": 0.05, "noise": 0.03, "blur": 1.0}
# owner 2026-11-02: w4s_enrich failed the 10-epoch screen (-0.33): half strength, run beside full length
W4_ENRICH_HALF = {k: v / 2 for k, v in W4_ENRICH.items()}
# (arm suffix, copies geometry, copies colour) of the two-copies arms x2_* (owner 2026-11-06)
X2_ARMS = (("dup", "none", False), ("color", "none", True), ("mirror", "mirror", False),
           ("rotate", "rotate", False), ("mirror_color", "mirror", True), ("rotate_color", "rotate", True),
           ("gridmirror", "grid_mirror", False))


def build_wave4(ref):
    """(arms, kinds) of wave 4 for reference arm `ref` (a wave-3 arm)."""
    one = lambda change: _merge(WAVE3[ref], change)  # noqa: E731
    short = lambda change: one({**change, "epochs": W4_SHORT_EPOCHS})  # noqa: E731
    arms = {
        "w4_window4": ("addition", one({"model": {"window": 4}})),
        "w4_placebo_draw": ("placebo", one({"placebo_draw": True})),
        "w4_placebo_param": ("placebo", one({"v2": {"placebo_param": True}})),
        # 10-epoch screen (owner 2026-11-02): the reference and both placebos at W4_SHORT_EPOCHS are the short
        # controls; a candidate passes on if it is not worse than them (plan 2026-11-02-wave4, T3)
        "w4s_ref": ("short_control", short({})),
        "w4s_placebo_draw": ("short_control", short({"placebo_draw": True})),
        "w4s_placebo_param": ("short_control", short({"v2": {"placebo_param": True}})),
        # T6: enrichment replaces the grid flips (it does d4 on the RGB itself; check_signals forbids both)
        "w4s_enrich": ("short_addition", _merge(_without(short({}), "grid_flip"), {"enrich": W4_ENRICH})),
        "w4_enrich": ("addition", _merge(_without(one({}), "grid_flip"), {"enrich": W4_ENRICH})),
        "w4s_enrich_half": ("short_addition",
                            _merge(_without(short({}), "grid_flip"), {"enrich": W4_ENRICH_HALF})),
        # owner 2026-11-03: colour-only enrichment keeping the grid flips; tests whether the pixel d4
        # caused the enrich loss
        "w4s_enrich_color": ("short_addition", short({"enrich": {**W4_ENRICH, "d4": False}})),
        # owner 2026-11-06: pixel mirrors (horizontal, vertical, both diagonals) before the encoder, alone and
        # together with the grid flips
        "w4s_enrich_mirror": ("short_addition", _without(short({"enrich": {**W4_ENRICH, "d4": "mirrors"}}),
                                                         "grid_flip")),
        "w4s_enrich_mirror_grid": ("short_addition", short({"enrich": {**W4_ENRICH, "d4": "mirrors"}})),
        # T5 RGB readout (cli/submission/v2.py RGBGuide): 10-epoch screen arm and its full-length run
        "w4s_rgb": ("short_addition", short({"v2": {"rgb_readout": True}})),
        "w4_rgb": ("addition", one({"v2": {"rgb_readout": True}})),
        # T4 step counter in z (cli/submission/v2.py LoopExtras): 10-epoch screen arm
        "w4s_stepcount": ("short_addition", short({"v2": {"step_count": True}})),
        # owner 2026-11-03: the RGB readout is the new base (w4_rgb confirmed +0.318). Colour-only enrichment
        # on it, grid flips kept (enrich d4 False permits grid_flip)
        "w4_rgb_enrich_color": ("addition",
                                one({"v2": {"rgb_readout": True}, "enrich": {**W4_ENRICH, "d4": False}})),
        # With the 3 w4_rgb seeds these two form the RGB-base pooled controls (D021: an arm is judged only
        # against its own base's pool). Kind "rgb_placebo", not "placebo": pooled_controls() pools every
        # kind=="placebo" row, which would mix them into the w3_gridd4 base's controls.
        "w4_rgb_placebo_draw": ("rgb_placebo", one({"v2": {"rgb_readout": True}, "placebo_draw": True})),
        "w4_rgb_placebo_param": ("rgb_placebo", one({"v2": {"rgb_readout": True, "placebo_param": True}})),
        # owner 2026-11-03: combinations of the wave-4 survivors on the RGB base, seed 11 first; the good ones
        # get 3 seeds plus RGB-base placebos later
        "w4_rgb_window4": ("addition", one({"v2": {"rgb_readout": True}, "model": {"window": 4}})),
        "w4_rgb_stepcount": ("addition", one({"v2": {"rgb_readout": True, "step_count": True}})),
        "w4_rgb_window4_stepcount": ("addition", one({"v2": {"rgb_readout": True, "step_count": True},
                                                      "model": {"window": 4}})),
        # owner 2026-11-04: third T10 CV candidate, RGB + colour enrichment + step counter
        "w4_rgb_enrich_color_stepcount": ("addition", one({"v2": {"rgb_readout": True, "step_count": True},
                                                           "enrich": {**W4_ENRICH, "d4": False}})),
        # owner 2026-11-06, T9 long-run curve (seed 11): 60 epochs, one cosine over all 60, dev validation
        # after every epoch on all 1112 dev tiles (roadseg/devval.py) keeping the best-A_K4 EMA beside it
        # Kind "diagnostic": no verdict, no pool, not in RULE_KINDS.
        "w4_rgb_e60": ("diagnostic", one({"v2": {"rgb_readout": True}, "epochs": 60, "val_every": 1})),
        "w4_rgb_enrich_color_e60": ("diagnostic", one({"v2": {"rgb_readout": True},
                                                       "enrich": {**W4_ENRICH, "d4": False},
                                                       "epochs": 60, "val_every": 1})),
        # owner 2026-11-11: window-4 attention re-tested on the current recipe (+0.446 on k_final and +0.223
        # on w3_gridd4, 3 seeds each; dropped after one seed on the plain RGB base). Kind "addition" like the
        # other architecture arms (w4_rgb_window4), 30 epochs, no val_every.
        "w4_rgb_enrich_color_window4": ("addition", one({"v2": {"rgb_readout": True},
                                                         "enrich": {**W4_ENRICH, "d4": False},
                                                         "model": {"window": 4}})),
        # owner 2026-11-11 (anomaly finding F2): is the 60-epoch gain the learning-rate position in the cosine
        # rather than the epoch count? The 30-epoch cosine stopped after epoch 15 / 22 (cosine position 0.50 /
        # 0.73, the position of epoch 30 / 44 of the 60-epoch run) has the epoch count of the 30-epoch recipe
        # at an unfinished LR. Dev validation every epoch as the e60 arms. Kind "diagnostic": no verdict.
        **{f"w4_rgb_enrich_color_e30s{stop}": ("diagnostic", one({"v2": {"rgb_readout": True},
                                                                  "enrich": {**W4_ENRICH, "d4": False},
                                                                  "epochs": 30, "stop_epoch": stop,
                                                                  "val_every": 1}))
           for stop in (15, 22)},
        # owner 2026-11-07: the CV epoch choice for the final all-data model. Each CV round trains the
        # 60-epoch cosine but stops after epoch 45 (stop_epoch) and validates its held-out fold after every
        # epoch (train_refiner.dev_validator); the final model runs the same schedule, stopped at the chosen
        # epoch.
        "w4_rgb_enrich_color_e60s45": ("diagnostic", one({"v2": {"rgb_readout": True},
                                                          "enrich": {**W4_ENRICH, "d4": False},
                                                          "epochs": 60, "stop_epoch": 45, "val_every": 1})),
        # owner 2026-11-09: the final all-data model: the same recipe on the same 60-epoch cosine, stopped at
        # epoch 33. No val_every: round "final" has no held-out tile (train_refiner.dev_validator refuses it).
        "w4_rgb_enrich_color_e60s33": ("diagnostic", one({"v2": {"rgb_readout": True},
                                                          "enrich": {**W4_ENRICH, "d4": False},
                                                          "epochs": 60, "stop_epoch": 33})),
        # owner 2026-11-06: does ADDING an enriched copy of each tile help? config copies: two items per tile
        # per epoch (copy 0 the plain tile, copy 1 enriched), so twice the steps; grid_flip off (it moves the
        # whole batch). x2_dup (copy 1 = the plain tile again) is the step-count control. Seed 11, no verdict.
        **{f"x2_{name}": ("diagnostic", _without(short({"enrich": {**W4_ENRICH, "d4": False},
                                                        "copies": {"n": 2, "geometry": geometry,
                                                                   "colour": colour}}), "grid_flip"))
           for name, geometry, colour in X2_ARMS},
        # does a feature-grid-mirrored second copy help on the real recipe (w4_rgb_enrich_color, 30
        # epochs, grid flips off as copies need)? x2r_dup is the control: the same colour-changed second copy
        # without the mirror.
        # Dev validation every epoch as the e60 arms. Seed 11, no verdict.
        **{f"x2r_{name}": ("diagnostic", _merge(_without(one({"v2": {"rgb_readout": True},
                                                              "enrich": {**W4_ENRICH, "d4": False}}),
                                                         "grid_flip"),
                                                {"copies": {"n": 2, "geometry": geometry, "colour": True},
                                                 "val_every": 1}))
           for name, geometry in (("dup", "none"), ("gridmirror", "grid_mirror"))},
        # Four copies (list form: entry c-1 is copy c), 15 epochs: 15 x 1261 = 18915 steps vs the one-copy
        # control w4_rgb_enrich_color_e60's 60 x 315 = 18900 (0.08% more: drop_last rounds after the copies).
        "x4r_combo": ("diagnostic", _merge(_without(one({"v2": {"rgb_readout": True},
                                                         "enrich": {**W4_ENRICH, "d4": False}}), "grid_flip"),
                                           {"copies": {"n": 4, "colour": [True, True, True],
                                                       "geometry": ["grid_mirror", "rotate", "mirror"]},
                                            "val_every": 1, "epochs": 15})),
    }
    return {a: o for a, (_, o) in arms.items()}, {a: kind for a, (kind, _) in arms.items()}


WAVE4, KINDS4 = build_wave4(W4_REF)
# W-loop (Rocio's own track, D037): does an extra loop step improve quality at all (A4-A1 CIs include 0 on
# every main seed, docs/RESULTS_TABLES.md §5b)? W5_REF is the reference recipe (D031), not W4_REF: wave 4's
# w4s_* short controls predate the RGB base, so a 10-epoch RGB-base control is new here.
W5_REF = "w4_rgb"


def build_wave5(ref):
    """(arms, kinds) of W-loop for reference arm `ref` (a wave-4 arm): each arm is that recipe with one
    change, 10-epoch short screen (D026 rule) against the new RGB-base short controls below."""
    one = lambda change: _merge(WAVE4[ref], change)  # noqa: E731
    short = lambda change: one({**change, "epochs": W4_SHORT_EPOCHS})  # noqa: E731
    arms = {
        "w5s_ref": ("short_control", short({})),
        "w5s_placebo_draw": ("short_control", short({"placebo_draw": True})),
        "w5s_placebo_param": ("short_control", short({"v2": {"placebo_param": True}})),
        # #2: per-pixel sigmoid gate on the bounded logit update (roadseg/v2.py V2Options.delta_gate);
        # zero-init weight / +5 bias, so it starts within 1% of the ungated update
        # (test_delta_gate_near_identity_at_init). Targets the P3 perfect-y0 decay to ~0.70 by K4.
        "w5s_deltagate": ("short_addition", short({"v2": {"delta_gate": True}})),
        # #4: equal-weighted random K in {1..8} (roadseg/train.py pick_weights; config key already existed).
        # Near-duplicate of the dropped "randk" arm (kmax 6, on the pre-RGB, pre-gridd4 base; failed hard at
        # s11 alone, -0.555, docs/SCREEN_RESULTS.md) -- rerun here on today's base, 3 seeds, framed against
        # that prior result, not as if it were untested. GPU note: K=8 draws roughly double the K=4 unrolled
        # activation memory on top of the RGB readout's own ~30 GiB (KL-116); probe_config/smoke_check before
        # a full submission, grad_accum=2 if the smoke OOMs.
        # grad_accum 2: the worst-case K=8 draw measured 39.3 GiB peak at grad_accum 1 (smoke 8541124),
        # over the 32 GiB training target; same gradient, lower peak memory (w3_big's precedent)
        "w5s_randk8": ("short_addition", short({"random_k": {"kmax": 8}, "p_k6": 0.0, "grad_accum": 2})),
        # #5: clDice (loss_weights[2]) zeroed for steps before index 2 of 4 (roadseg/train.py
        # cldice_from_step, new). Distinct from the already-tested, failed global-weight sweeps (cldice03,
        # w3_cldice07, nocldice): those changed clDice's weight at every step including the first; this
        # changes which steps get it at all.
        "w5s_cldice2": ("short_addition", short({"cldice_from_step": 2})),
    }
    return {a: o for a, (_, o) in arms.items()}, {a: kind for a, (kind, _) in arms.items()}


# Wave 5 empty tiles (owner 2026-11-11; investigator findings w5p-empty-tiles): tiles without GT road must
# stay empty across the loop. Reference = the current recipe w4_rgb_enrich_color (a wave-4 arm), so every arm
# is WAVE4[W5E_REF] (rgb_readout, colour enrichment with d4 False, grid flips d4) plus one change, at
# W4_SHORT_EPOCHS. No 10-epoch control of that recipe existed: w5e_ref and the two placebos are its short
# controls (w4s_* are on the w3_gridd4 base). Judged under D039: total score not worse than the controls AND,
# for a loop arm, a per-seed A4-A1 gain above the controls'.
W5E_REF = "w4_rgb_enrich_color"
# the new empty-tile options (roadseg/train.py unroll_loss, roadseg/signals.py corrupt_y0)
W5E_NEG_TOPK = {"lam": 1.0, "frac": 0.001}
W5E_WIPE_ROAD = 0.3
# random_k kmax 8 as Rocio's w5s_randk8 (origin/feat/refiner-rrquiroz): grad_accum 2 because a K=8 draw
# measured 39.3 GiB at grad_accum 1 on the w4_rgb base (smoke 8541124)
W5E_K8 = {"random_k": {"kmax": 8}, "p_k6": 0.0, "grad_accum": 2}
# wave 5b road blanking (owner 2026-11-11; investigator findings w5b-blanking; roadseg/blank.py): the same
# controls. w5b_empty40_wipe30 waits on w5e_wipe30's result and is not an arm yet.
W5B_EMPTY_SHARE = 0.40
W5B_MOSAIC = {"mode": "mosaic", "p": 0.3, "types": [0.6, 0.2, 0.2], "cell": 512}
# wave 5 loss mix (owner 2026-11-11; findings w5r-training-scan-investigator ideas 1 and 2; same controls).
# The recipe's loss_weights are [1.0, 1.0, 0.5] (configs/refiner_v1.json: BCE, Lovasz, clDice).
W5L_LOVASZ_W = [1.0, 0.3, 0.5]
W5L_LS = 0.02  # BCE-optimal logit at targets 0.01 / 0.99 is +-4.6
W5L_CEIL = {"lam": 0.01, "c": 6.0}
# wave 5 SAM / self-distillation (owner 2026-11-11; findings w5r-training-scan-investigator ideas 3 and 6;
# the w5e controls; roadseg/train.py sam_backward, unroll_loss self_distill). rho 0.05 is Foret et al.'s SAM
# default, rho 0.5 with adaptive Kwon et al.'s ASAM setting (both unverified for this model).
W5S_SAM = {"rho": 0.05, "adaptive": False}
W5S_ASAM = {"rho": 0.5, "adaptive": True}
W5S_DISTILL = {"lam": 0.5, "steps": [1, 2], "tau": 1.0}
# wave 5 readout detail (owner 2026-11-12; findings readout-options-investigator item 1; the w5e controls):
# v2 rgb_detail replaces the rgb_readout guide (3x3 stem, receptive field 7 px) with a half-resolution dilated
# stem (receptive field 3 + 2 * 2 * (2 + 4 + 8) = 59 full-res px before the per-step convs) whose per-step
# term is gated by the update delta and the core output c (cli/submission/v2.py RGBDetail).
W5R_DETAIL = {"width": 16, "res": 2, "dilations": [2, 4, 8]}
W5R_DETAIL_SMALL = {**W5R_DETAIL, "width": 8}
# wave 5k loop shaping (owner 2026-11-16, after the professor asked that quality rise with K; findings
# looped-k-curve-investigator items 1-2; the w5e controls; roadseg/train.py progress_loss window, unroll_loss
# late_fixed_point). Long progress: depth n + k up to 16 (n detached, k <= 4 with gradient, loss on the last
# step), alpha kept at the recipe's 0.5. Late fixed point: after n ~ U{0..11} detached steps the GT is fed as
# the answer and lam * the probability change of one more step is penalised (losses.settle_loss); effective
# weight lam * (1 - alpha) = 0.5 under the recipe's progress term.
W5K_PROG16 = {"m": 16, "window": 4}
W5K_LATE_FP = {"lam": 1.0, "nmax": 11}
# owner 2026-11-25: the best DINOv3-L recipe (w6_lr5e4_hole2, D053, 54.170) and the w9 Tversky term
W9_BEST_V3L = {"progress": W5K_PROG16, "log_gnorm": True, "lr": 5e-4, "interior_w": {"lam": 2.0, "r": 2}}
W9_TVERSKY = {"w": 1.0, "alpha": 0.3, "beta": 0.7}


def build_wave5e(ref):
    """(arms, kinds) of the wave-5 empty-tile screen for reference arm `ref` (a wave-4 arm): each arm is that
    recipe with one change (w5e_wipe30_negtopk: two), 10-epoch short screen. The w5b_* road-blanking arms
    share its controls."""
    short = lambda change: _merge(WAVE4[ref], {**change, "epochs": W4_SHORT_EPOCHS})  # noqa: E731
    full = lambda change: _merge(WAVE4[ref], change)  # noqa: E731
    final = lambda change: _merge(WAVE4[ref], {**change, "epochs": 60, "stop_epoch": 33})  # noqa: E731
    y0n = WAVE4[ref]["y0_noise"]
    arms = {
        "w5e_ref": ("short_control", short({})),
        "w5e_placebo_draw": ("short_control", short({"placebo_draw": True})),
        "w5e_placebo_param": ("short_control", short({"v2": {"placebo_param": True}})),
        # Not a loop arm: hard-negative BCE on the top 0.1% logits of GT-empty tiles at every weighted step
        # (acts at K1 too, so A4-A1 may shrink; judged on the total score)
        "w5e_negtopk": ("short_addition", short({"neg_topk": W5E_NEG_TOPK})),
        "w5e_negtopk03": ("short_addition", short({"neg_topk": {**W5E_NEG_TOPK, "lam": 0.3}})),
        # Not a loop arm: y0 wipe probability 0.3 on tiles with GT road (p_wipe 0.1 kept for the others), so
        # an empty first guess is more often wrong in training, as on dev
        "w5e_wipe30": ("short_addition", short({"y0_noise": {**y0n, "p_wipe_road": W5E_WIPE_ROAD}})),
        "w5e_wipe30_negtopk": ("short_addition", short({"y0_noise": {**y0n, "p_wipe_road": W5E_WIPE_ROAD},
                                                        "neg_topk": W5E_NEG_TOPK})),
        # Loop arm: stay-put anchor on GT-empty tiles at every step, with K ~ U{1..8} and weight 1/K on every
        # step (random_k), so steps 5-8 are supervised when drawn
        "w5e_stay_k8": ("short_addition", short({**W5E_K8, "stay_w": 1.0})),
        # Control for w5e_stay_k8: the same K ~ U{1..8} schedule without the anchor, so the anchor's effect is
        # w5e_stay_k8 - w5e_k8 (the schedule alone moves step weight away from step 4)
        "w5e_k8": ("short_addition", short(W5E_K8)),
        # Not a loop arm: clDice per image instead of batch-pooled (an empty tile keeps its own gradient)
        "w5e_cldice_img": ("short_addition", short({"cldice_per_image": True})),
        # Not a loop arm (D039: judged on the total score): GT-empty tiles drawn at share 0.40 instead of the
        # natural ~0.25, steps per epoch unchanged (blank.EmptySampler)
        "w5b_empty40": ("short_addition", short({"empty_sampler": {"share": W5B_EMPTY_SHARE}})),
        # Not a loop arm (D039): 30% of items are 2 x 2 mosaics of 512-px same-fold windows built before
        # encoding, kinds E/F/M = 0.6/0.2/0.2 (four road-free / three road-free + one faint-road / random)
        "w5b_mosaic": ("short_addition", short({"blank": W5B_MOSAIC})),
        # Not a loop arm (D039: judged on the total score; every step's loss has the same form): Lovasz
        # weight 0.3 instead of 1.0 at every step (config only)
        "w5l_lovasz03": ("short_addition", short({"loss_weights": W5L_LOVASZ_W})),
        # Loop arm (D039: it changes the per-step losses, so A4-A1 per seed is judged too): Lovasz only on
        # the last weighted step (K-1 of the K drawn weights), BCE + clDice on every earlier step. The
        # progress term L_prog (alpha 0.5 in the recipe) is one last step per draw and keeps the full loss.
        "w5l_lovasz_last": ("short_addition", short({"lovasz_last": True})),
        # Defined, NOT submitted: submit only if the flip probe (scripts/logit_flip_probe.py) shows most FN at
        # |logit| >= 4. w5l_ls02 is not a loop arm (every step's loss keeps its form, smoothed targets);
        # w5l_ceil6 is one (a penalty on the steps before the last, D039: judge A4-A1 too).
        "w5l_ls02": ("short_addition", short({"label_smoothing": W5L_LS})),
        "w5l_ceil6": ("short_addition", short({"logit_ceiling": W5L_CEIL})),
        # Not a loop arm (D039: judged on the total score; every step's loss keeps its form): sharpness-aware
        # minimisation, two forward/backward passes per step (about 2x step time), one ascent per optimizer
        # step from the whole batch's gradient
        "w5s_sam": ("short_addition", short({"sam": W5S_SAM})),
        # Not a loop arm: ASAM (scale-adaptive ascent, |w|-scaled), otherwise as w5s_sam
        "w5s_asam": ("short_addition", short({"sam": W5S_ASAM})),
        # Loop arm (D039: it changes the per-step training of steps 1-2, so A4-A1 per seed is judged too):
        # steps 1 and 2 also fit the same unroll's detached last-weighted-step logits (KL, tau 1), which pulls
        # K1/K2 towards K4 and may shrink A4-A1 without any K4 gain
        "w5s_distill": ("short_addition", short({"self_distill": W5S_DISTILL})),
        # Not loop arms (D039: judged on the total score): the RGB detail module changes only the readout of
        # each step (the term added to delta; z, the core and its inputs are unchanged, the guide is computed
        # once in initialize). Its effect on later steps goes only through y, like any readout change.
        "w5r_detail": ("short_addition", short({"v2": {"rgb_detail": W5R_DETAIL}})),
        # size variant: half the guide width (8 channels), same field
        "w5r_detail_small": ("short_addition", short({"v2": {"rgb_detail": W5R_DETAIL_SMALL}})),
        # Loop arms (D039, both bars: they change how the steps are trained, so A4-A1 per seed is judged too;
        # the K-curve to K=16 is the point, judged on A8-A4 and beyond): progress supervises depths up to 16
        # through a 4-step window instead of up to 6 (w5k_prog16); a late-state GT-fed step must leave the
        # answer unchanged (w5k_latefp); both (w5k_prog16_latefp)
        "w5k_prog16": ("short_addition", short({"progress": W5K_PROG16})),
        "w5k_latefp": ("short_addition", short({"late_fixed_point": W5K_LATE_FP})),
        "w5k_prog16_latefp": ("short_addition", short({"progress": W5K_PROG16,
                                                       "late_fixed_point": W5K_LATE_FP})),
        # Loop arms (D039, both bars; they change every step's update, so A4-A1 per seed is judged too):
        # damped step size y <- y + 0.9^t * 4 tanh(delta / 4) (roadseg/v2.py damp; z becomes a LoopState),
        # and the RAFT-style convex upsampling readout on the current recipe (findings item 5, KL-094 lattice)
        "w5k_damp": ("short_addition", short({"v2": {"damp": 0.9}})),
        "w5k_convex": ("short_addition", short({"v2": {"readout": "convex"}})),
        # Full-length (the recipe's 30 epochs) confirmation runs, owner 2026-11-12, compared with the existing
        # 30-epoch reference runs v2s_w4_rgb_enrich_color_s1{1,2,3}. Loop arms (D039, both bars): the two that
        # passed the short screen and their combination
        "w5f_cldice_img": ("addition", full({"cldice_per_image": True})),
        "w5f_lovasz_last": ("addition", full({"lovasz_last": True})),
        "w5f_cldice_lovasz": ("addition", full({"cldice_per_image": True, "lovasz_last": True})),
        # Not loop arms: the empty-tile fixes (KL-133) at full length, because the false-road loss was
        # measured on 30-epoch models; no 30-epoch K8 control (w5e_k8 equalled the reference at 10 epochs)
        "w5f_negtopk03": ("addition", full({"neg_topk": {**W5E_NEG_TOPK, "lam": 0.3}})),
        "w5f_stay_k8": ("addition", full({**W5E_K8, "stay_w": 1.0})),
        # Not a loop arm by construction, but it passed both D039 bars in the short screen (owner 2026-11-13):
        # ASAM at full length; about 1.9x step time
        "w5f_asam": ("addition", full({"sam": W5S_ASAM})),
        # Loop arm (D039): the long progress loss passed the short screen (professor 2026-11-16: quality must
        # rise with K); full-length confirmation
        "w5f_prog16": ("addition", full({"progress": W5K_PROG16})),
        # Final-schedule check (owner 2026-11-17): 60-epoch cosine stopped at 33 (D040); long progress loss
        # alone and with the stay-put penalty, vs the reference w4_rgb_enrich_color_e60s33
        "w5g_prog16": ("addition", final({"progress": W5K_PROG16})),
        "w5g_prog16_stay": ("addition", final({"progress": W5K_PROG16, **W5E_K8, "stay_w": 1.0})),
        # Optimisation settings never varied (research-optimization-training P1-P4), on the w5g_prog16 base
        "w6_wd02x": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "wd_exclude": True,
                                          "weight_decay": 0.2})),
        "w6_wd05x": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "wd_exclude": True,
                                          "weight_decay": 0.5})),
        "w6_lr2e4": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "lr": 2e-4})),
        "w6_lr5e4": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "lr": 5e-4})),
        "w6_ema9995": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "ema_decay": 0.9995})),
        "w6_cool5": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "cooldown_epochs": 5})),
        # Interior-hole loss (owner 2026-11-20: pinhole lattice after K7), on the w5g_prog16 base
        "w6_hole05": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True,
                                          "interior_w": {"lam": 0.5, "r": 2}})),
        "w6_hole2": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True,
                                         "interior_w": {"lam": 2.0, "r": 2}})),
        # owner 2026-11-24 ("60 epochs ... not fixing epoch 33 but the behaviour behind it"): re-choose the
        # stop epoch by 5-fold CV, repeating the DECISIONS D040 procedure (scripts/cv_epoch.py --arm). Run
        # rounds 0..4 on DINOv3-L (ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l); the config itself is
        # encoder-agnostic. No stop_epoch: all 60 epochs run so the whole curve is seen; val_every 1. Round
        # "final" has no held-out tile (train_refiner.dev_validator refuses val_every), so the all-data arm
        # is added once the stop epoch is known. The no-hole twin keeps the hole-loss question open.
        "w8_cv_prog16_hole2": ("diagnostic", full({"progress": W5K_PROG16, "log_gnorm": True,
                                                    "interior_w": {"lam": 2.0, "r": 2},
                                                    "epochs": 60, "val_every": 1})),
        "w8_cv_prog16": ("diagnostic", full({"progress": W5K_PROG16, "log_gnorm": True,
                                              "epochs": 60, "val_every": 1})),
        # owner 2026-11-21: the two best w6 candidates combined, meant for the DINOv3-L base
        # (run with ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l, as v2s_w5g_prog16_v3l_*)
        "w6_lr5e4_hole2": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "lr": 5e-4,
                                               "interior_w": {"lam": 2.0, "r": 2}})),
        # owner 2026-11-22: architecture re-test on the current recipe (research-architecture-retest.md)
        # and the always-active grad clip (pre-clip norm > 1.0 on 85-99% of logged steps). All on the
        # w5g_prog16 base; the same arms run on DINOv3-L with
        # ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l.
        "w7_arch_win4": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True,
                                            "model": {"window": 4}})),
        "w7_arch_win16": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True,
                                             "model": {"window": 16},
                                             "grad_accum": 2})),  # ga2 keeps window 16 under 32 GiB
        "w7_arch_gate": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True,
                                            "v2": {"gate": True}})),
        "w7_clip3": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "grad_clip": 3.0})),
        "w7_clip10": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True, "grad_clip": 10.0})),
        # owner 2026-11-22: stress50 was positive on 3/3 seeds vs k_final (wave 3) and never re-tested.
        # Its wave-3 sibling w3_znoise cannot be re-tested: check_signals refuses state_noise with
        # rgb_readout (z is a LoopState there), so it needs code first.
        "w7_stress50": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True,
                                           "stress_fraction": 0.5})),
        # owner 2026-11-24: weak-point analysis of the best model has false negatives dominating (FN/union
        # 0.262 vs FP/union 0.133, n=70 dev tiles; findings/2026-11-24/weakpoints/CONTROLLER.md), mostly wide
        # urban roads predicted at about half the GT width. Recall-leaning soft Tversky (Salehi et al. 2017,
        # alpha 0.3 FP, beta 0.7 FN) added to every step loss and to L_prog, on the w5g_prog16 base.
        "w9_tversky": ("addition", final({"progress": W5K_PROG16, "log_gnorm": True,
                                          "tversky": {"w": 1.0, "alpha": 0.3, "beta": 0.7}})),
        # owner 2026-11-25: the best DINOv3-L cell (w6_lr5e4_hole2, D053) is the CV recipe; Tversky is
        # tested on top of it on DINOv3-L (ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l). CV arms
        # (rounds 0..4, D040) run all 60 epochs with val_every 1; the Tversky CV arm runs only if it wins.
        "w9_tversky_lr5e4_hole2": ("addition", final({**W9_BEST_V3L, "tversky": W9_TVERSKY})),
        "w8_cv_prog16_lr5e4_hole2": ("diagnostic", full({**W9_BEST_V3L, "epochs": 60, "val_every": 1})),
        "w9_cv_prog16_lr5e4_hole2_tversky": ("diagnostic", full({**W9_BEST_V3L, "tversky": W9_TVERSKY,
                                                                  "epochs": 60, "val_every": 1})),
        # owner 2026-11-27: the final all-data model (cv_round "final", ROADSEG_ENCODER_MODULE=
        # roadseg.encoders.side_v3l): the CV arm's recipe stopped at epoch 33. The paired one-SE rule on its
        # CV (cv_epoch_w9_cv_prog16_lr5e4_hole2_tversky.json) gave epoch 21 by a hair (gap 0.0048, SE 0.0050;
        # argmax 36); the owner chose 33 (gap 0.0008, SE 0.0014), the epoch of every dev result. No val_every:
        # round "final" has no held-out tile.
        "w10_final_tversky_e60s33": ("diagnostic", full({**W9_BEST_V3L, "tversky": W9_TVERSKY,
                                                          "epochs": 60, "stop_epoch": 33})),
        # owner 2026-11-28: handout "Required comparisons" item 2 -- a retrained no-feedback control on the
        # frozen recipe (DINOv3-L, dev, seeds 11-13): every step is fed y0 instead of its previous output, in
        # the unroll and in L_prog (train.unroll_loss / progress_loss feedback="initial"; the state is still
        # carried), all else equal to w9_tversky_lr5e4_hole2. Evaluated with staff --ablation
        # no-mask-feedback (its trained regime).
        "w11_nofb_tversky_lr5e4_hole2": ("diagnostic", final({**W9_BEST_V3L, "tversky": W9_TVERSKY,
                                                              "feedback": "initial"})),
        # owner 2026-11-28: handout comparison 3 -- the untied-core control on the frozen recipe (DINOv3-L,
        # dev, seeds 11-13): the v2 refiner with 4 untied cores (variant untied_v2, step t runs cores[t]),
        # matched compute at K4 = 4 core calls. prog16 is dropped (progress None, p_k6 0): 4 cores cannot
        # run 16 steps, like the D060 one-step control. All else equal to w9_tversky_lr5e4_hole2.
        # Evaluated with run_eval --variant untied_v2.
        "w11_untied_tversky_lr5e4_hole2": ("diagnostic", final({**W9_BEST_V3L, "tversky": W9_TVERSKY,
                                                                "variant": "untied_v2", "progress": None,
                                                                "p_k6": 0})),
    }
    return {a: o for a, (_, o) in arms.items()}, {a: kind for a, (kind, _) in arms.items()}


WAVE5, KINDS5 = build_wave5(W5_REF)
WAVE5E, KINDS5E = build_wave5e(W5E_REF)
ALL_ARMS = {**ARMS, **WAVE2, **WAVE3, **WAVE4, **WAVE5, **WAVE5E}
ALL_KINDS = {**KINDS, **KINDS2, **KINDS3, **KINDS4, **KINDS5, **KINDS5E}
# T10 cross-validation (plan 2026-11-02-wave4, owner 2026-11-04): each candidate is trained once per scored
# fold (cv_round k: every labelled tile outside fold k, seed CV_SEED in every round), scored on fold k with
# the baseline encoder + head x{k}; round "final" trains on all labelled tiles and is never evaluated here.
CV_SCHEME = "cv5_v1"
CV_ARMS = ("w4_rgb", "w4_rgb_enrich_color", "w4_rgb_enrich_color_stepcount")
CV_SEED = 11
CV_EVAL = "eval_cv"


def margin() -> float:
    """D018: promotion / removability margin in score points (fixed; amendment)."""
    return 0.25


def variant_of(arm):
    over = ALL_ARMS[arm]
    if "variant" in over:  # an arm may name its own builder (untied_v2); unrolled.builder validates it
        return over["variant"]
    return "v2" if ("model" in over or "v2" in over) else "looped"


def make_config(arm):
    """The full training config of `arm`; ValueError if it would not train (unknown key, bad option)."""
    if arm not in ALL_ARMS:
        raise ValueError(f"unknown arm {arm!r}" + (" (base is never a screen arm)" if arm == BASE else ""))
    cfg = _merge(json.loads(V1_CONFIG.read_text()), ALL_ARMS[arm])
    cfg["name"], cfg["variant"] = f"v2s_{arm}", variant_of(arm)
    unknown = set(cfg) - NON_TRAINING - train.CONFIG_KEYS
    if unknown:
        raise ValueError(f"arm {arm}: keys fit does not read: {sorted(unknown)}")
    train.check_signals(cfg)
    V2Options.from_dict(cfg.get("v2", {}))
    return cfg


def _dump(cfg):
    return json.dumps(cfg, indent=2, sort_keys=True) + "\n"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_new_or_same(path, text):
    path = Path(path)
    if path.exists() and path.read_text() != text:
        raise FileExistsError(f"{path} exists with other content; queued tasks may read it (pick a new "
                              "directory / tag, or remove it by hand once no job uses it)")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text)
        tmp.replace(path)
    return path


def make_configs(out_dir, arms=None):
    out_dir = Path(out_dir)
    texts = {a: _dump(make_config(a)) for a in (arms or ARMS)}  # validate all before writing any
    for a, text in texts.items():
        p = out_dir / f"{a}.json"
        if p.exists() and p.read_text() != text:
            raise FileExistsError(f"{p} exists with other content (arm {a}); refusing to change a config "
                                  "a manifest may reference")
    return [_write_new_or_same(out_dir / f"{a}.json", t) for a, t in texts.items()]


def _select(arms=None, exclude=()):
    """arms None = every wave-1 arm; an empty list is refused (an empty --arms must never mean all)."""
    if arms is not None and not list(arms):
        raise ValueError("empty arm list (omit --arms for all arms)")
    names = list(ARMS) if arms is None else list(arms)
    dup = sorted({a for a in names if names.count(a) > 1})
    if dup:
        raise ValueError(f"duplicate arms {dup}")
    for a in [*names, *exclude]:
        if a not in ALL_ARMS:
            raise ValueError(f"unknown arm {a!r}" + (" (base is never in a manifest)" if a == BASE else ""))
    return [a for a in names if a not in set(exclude)]


def manifest_rows(cfg_dir, seeds, arms=None, exclude=()):
    """One row per (seed, arm), seed-major; each config file must equal what make_config produces now."""
    cfg_dir = Path(cfg_dir)
    if not list(seeds) or len(set(seeds)) != len(list(seeds)):
        raise ValueError(f"seeds must be non-empty without duplicates, got {list(seeds)}")
    for s in seeds:
        paths.assert_not_staff_seed(s)
        if s not in SEEDS:
            raise ValueError(f"screen seeds are {SEEDS}, got {s}")
    names = _select(arms, exclude)
    rows = []
    for a in names:
        p = cfg_dir / f"{a}.json"
        if not p.exists() or p.read_text() != _dump(make_config(a)):
            raise ValueError(f"config of arm {a} at {p} is missing or stale: run make-configs first")
    for s in seeds:
        for a in names:
            p = cfg_dir / f"{a}.json"
            rows.append({"arm": a, "seed": int(s), "config": str(p), "run": f"v2s_{a}_s{s}",
                         "variant": variant_of(a), "config_sha256": sha256_file(p)})
    return rows


def git_head():
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def write_manifest(path, rows, head=None, cols=MANIFEST_COLS):
    """Line 1 records the commit the manifest was made at (task_line refuses any other HEAD), line 2 the
    encoder NAME (task_line refuses a process whose active encoder differs; a manifest without the line is
    legacy and only valid under DEFAULT_ENCODER), line 3 the columns (MANIFEST_COLS, or CV_MANIFEST_COLS for
    CV rows)."""
    text = f"#git_head={head or git_head()}\n#encoder={ae.NAME}\n#" + "\t".join(cols) + "\n" + "".join(
        "\t".join(str(r[c]) for c in cols) + "\n" for r in rows)
    return _write_new_or_same(path, text)


def check_manifest_head(manifest, head=None):
    """Lines of a manifest; ValueError unless the current git HEAD is the one it was made at."""
    lines = Path(manifest).read_text().splitlines()
    rec = lines[0].removeprefix("#git_head=") if lines and lines[0].startswith("#git_head=") else None
    now = head or git_head()
    if rec != now:
        raise ValueError(f"manifest {manifest} was made at HEAD {rec}, this checkout is at HEAD {now}: "
                         "run the array job from the worktree the manifest was made in")
    enc = next((ln.removeprefix("#encoder=") for ln in lines[:3] if ln.startswith("#encoder=")), None)
    check_encoder(enc, f"manifest {manifest}")
    return lines


def check_encoder(recorded, what):
    """ValueError unless `recorded` (an encoder NAME; None = a legacy record without one, taken to be
    DEFAULT_ENCODER) is the NAME of the encoder this process runs with (ROADSEG_ENCODER_MODULE)."""
    rec = DEFAULT_ENCODER if recorded is None else recorded
    if rec != ae.NAME:
        legacy = " (no encoder recorded: legacy default)" if recorded is None else ""
        raise ValueError(f"{what} is for encoder {rec!r}{legacy}"
                         f", this process runs encoder {ae.NAME!r}: submit with "
                         f"-v ROADSEG_ENCODER_MODULE=<module> matching the manifest's encoder (unset = "
                         f"{DEFAULT_ENCODER_MODULE})")


def submit_vars(manifest):
    """The -v list of the printed submit line: MANIFEST, plus ROADSEG_ENCODER_MODULE when not the default."""
    mod = os.environ.get("ROADSEG_ENCODER_MODULE", DEFAULT_ENCODER_MODULE)
    extra = "" if mod == DEFAULT_ENCODER_MODULE else f",ROADSEG_ENCODER_MODULE={mod}"
    return f"MANIFEST={manifest}{extra}"


def task_line(manifest, index, head=None):
    """Row `index` (1-based, = $SGE_TASK_ID) of a manifest; ValueError if its config (or, for a CV row, its
    eval manifest) changed since or the current git HEAD is not the one the manifest was made at.
    Every row gets cv_round (None for a screen row), eval_manifest and eval_name (screen: dev, eval_dev)."""
    lines = check_manifest_head(manifest, head)
    hdr = [ln for ln in lines if ln.startswith("#") and not ln.startswith(("#git_head=", "#encoder="))]
    cols = tuple(hdr[0][1:].split("\t")) if hdr else None
    if cols not in (MANIFEST_COLS, CV_MANIFEST_COLS):
        raise ValueError(f"manifest {manifest} header {cols} is neither the screen columns {MANIFEST_COLS} "
                         f"nor the CV columns {CV_MANIFEST_COLS}")
    rows = [ln.split("\t") for ln in lines if ln.strip() and not ln.startswith("#")]
    if not 1 <= index <= len(rows):
        raise IndexError(f"task {index} out of range: {manifest} has {len(rows)} rows")
    row = dict(zip(cols, rows[index - 1], strict=True))
    row["seed"] = int(row["seed"])
    got = sha256_file(row["config"])
    if got != row["config_sha256"]:
        raise ValueError(f"config sha256 mismatch for {row['config']}: manifest {row['config_sha256']}, "
                         f"file {got}")
    if cols == MANIFEST_COLS:
        return {**row, "cv_round": None, "eval_manifest": DEV_MANIFEST, "eval_name": "eval_dev"}
    got = sha256_file(REPO / row["eval_manifest"])
    if got != row["eval_manifest_sha256"]:
        raise ValueError(f"eval manifest sha256 mismatch for {row['eval_manifest']}: manifest "
                         f"{row['eval_manifest_sha256']}, file {got}")
    return {**row, "cv_round": int(row["cv_round"]), "eval_name": CV_EVAL}


class TrainAction(enum.Enum):
    SKIP = "skip"
    RESUME = "resume"
    FRESH = "fresh"


class EvalAction(enum.Enum):
    SKIP = "skip"
    RUN = "run"


def _read_json(path):
    return json.loads(Path(path).read_text())


def train_action(run_dir):
    """B1: skip iff run.json has `metrics` (a finished run); else resume iff resume.pt exists. A finished run
    whose run.json config "encoder" is not the active encoder is refused (ValueError), never skipped."""
    run_dir = Path(run_dir)
    rj = run_dir / "run.json"
    if rj.exists() and "metrics" in _read_json(rj):
        check_encoder(_read_json(rj).get("config", {}).get("encoder"), f"finished run {run_dir}")
        return TrainAction.SKIP
    return TrainAction.RESUME if (run_dir / "resume.pt").exists() else TrainAction.FRESH


def prep_eval(run_dir, now=None, eval_name="eval_dev"):
    """I3: skip iff <eval>/report.json exists; an eval dir without it is moved aside, then run."""
    ev = Path(run_dir) / eval_name
    if (ev / "report.json").exists():
        return EvalAction.SKIP
    if ev.exists():
        dest = ev.with_name(f"{eval_name}.partial.{int(time.time() if now is None else now)}")
        shutil.move(str(ev), str(dest))
        print(f"moved partial {ev} -> {dest}", file=sys.stderr)
    return EvalAction.RUN


class Promotion(enum.Enum):
    PROMOTED = "promoted"
    DROPPED = "dropped"
    MISSING = "missing"  # no report.json, or a report with a null score: never promoted or dropped
    PROMOTED_BY_RULE = "promoted_by_rule"  # kinds in RULE_KINDS: s12/s13 whatever the s11 score


# Controller ruling (ii) / D018 ruling ii: placebos measure the null (need 3 seeds); readout arms are judged
# on fill16, which the staff-score gate would bias by ~0.3; identification arms (wave 3) carry no verdict.
RULE_KINDS = frozenset({"placebo", "rgb_placebo", "readout", "ident"})
GO = (Promotion.PROMOTED, Promotion.PROMOTED_BY_RULE)


@dataclass(frozen=True)
class PromotionResult:
    status: Promotion
    score: float | None
    threshold: float
    score_status: Promotion  # the score-based status (PROMOTED / DROPPED / MISSING), shown for every arm


def _score(runs, run):
    p = Path(runs) / run / "eval_dev" / "report.json"
    if not p.exists():
        return None
    s = _read_json(p).get("score")
    return None if s is None else float(s)


def promote(runs, arms=None, seed=11, wave=1):
    """Promotion to seeds 12/13 (D018 amendment): score(arm, s11) >= mean(reference s11-s13) - margin(); the
    reference is base for wave 1 and W3_REF for wave 3 (default arms: that wave's table)."""
    ref = W3_REF if wave == 3 else BASE
    base = []
    for s in SEEDS:
        sc = _score(runs, f"v2s_{ref}_s{s}")
        if sc is None:
            raise FileNotFoundError(f"no scored report for v2s_{ref}_s{s} under {runs}: the threshold needs "
                                    f"all three {ref} seeds")
        base.append(sc)
    thr = sum(base) / len(base) - margin()
    out = {}
    for a in _select(list(WAVE3) if arms is None and wave == 3 else arms):
        sc = _score(runs, f"v2s_{a}_s{seed}")
        st = Promotion.MISSING if sc is None else (Promotion.PROMOTED if sc >= thr else Promotion.DROPPED)
        by_rule = ALL_KINDS[a] in RULE_KINDS
        out[a] = PromotionResult(Promotion.PROMOTED_BY_RULE if by_rule else st, sc, thr, st)
    return out


def probe_config(arm):
    """I7 peak-memory probe: the arm config with p_k6 = 1 and, with progress, the largest draw [0, m] (with a
    progress window, [0, min(m, window)]: at most `window` steps carry gradient).
    With random_k, p_k6 has no effect (pick_weights returns before reading it), so the worst case is forced
    instead: random_k is dropped and step_weights becomes kmax equal weights, the same unroll length as the
    largest possible draw."""
    cfg = make_config(arm)
    if cfg.get("random_k") is not None:
        kmax = int(cfg["random_k"]["kmax"])
        cfg = {k: v for k, v in cfg.items() if k != "random_k"}
        cfg["step_weights"] = cfg["step_weights_k6"] = [1.0 / kmax] * kmax
    cfg["p_k6"] = 1.0
    if cfg.get("progress") is not None:
        m, win = int(cfg["progress"].get("m", 6)), cfg["progress"].get("window")
        cfg["progress"] = {**cfg["progress"], "force": [0, m if win is None else min(m, int(win))]}
    train.check_signals(cfg)
    return cfg


def smoke_manifest(path, source=REPO / "splits" / "manifests" / "dev.json", per_domain=2):
    rows, seen = [], {}
    for r in _read_json(source):
        if seen.get(r["domain"], 0) < per_domain:
            rows.append(r)
            seen[r["domain"]] = seen.get(r["domain"], 0) + 1
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n")
    return path


def smoke_check(run_dir, probe_dir, eval_name="eval_smoke"):
    run_dir, probe_dir = Path(run_dir), Path(probe_dir)
    res = {"ok": False, "peak_cuda_gib": None, "probe_peak_cuda_gib": None, "score": None, "why": []}
    for key, d in (("peak_cuda_gib", run_dir), ("probe_peak_cuda_gib", probe_dir)):
        rj = d / "run.json"
        if not rj.exists() or "metrics" not in _read_json(rj):
            res["why"].append(f"{d.name}: no finished run.json")
        else:
            res[key] = _read_json(rj).get("peak_cuda_gib")
    rep = run_dir / eval_name / "report.json"
    if not rep.exists():
        res["why"].append(f"no {eval_name}/report.json")
    else:
        res["score"] = _read_json(rep).get("score")
        if res["score"] is None:
            res["why"].append("report score is null")
    res["ok"] = not res["why"]
    return res


def compare_logs(run_a, run_b):
    """M5: loss_log.json of two runs, entry by entry; also whether their EMA weights are byte-identical."""
    la, lb = (_read_json(Path(r) / "loss_log.json") for r in (run_a, run_b))
    diffs = [abs(a["loss"] - b["loss"]) for a, b in zip(la, lb, strict=False)]
    wa, wb = (Path(r) / "refiner_ema.safetensors" for r in (run_a, run_b))
    weq = wa.exists() and wb.exists() and sha256_file(wa) == sha256_file(wb)
    return {"equal": la == lb, "n": (len(la), len(lb)), "max_abs_diff": max(diffs, default=None),
            "weights_equal": weq, "ok": la == lb and weq}


def cv_run_name(arm, cv_round):
    return f"cv5_{arm}_final" if cv_round == "final" else f"cv5_{arm}_r{cv_round}"


def make_cv_config(arm, cv_round):
    """make_config(arm) with fold_scheme CV_SCHEME and cv_round (a fold 0..4, or "final" for the all-data
    model); ValueError for any other round."""
    data.y0_head_folds(CV_SCHEME, cv_round)  # ValueError unless a fold of the scheme or "final"
    return {**make_config(arm), "name": cv_run_name(arm, cv_round), "fold_scheme": CV_SCHEME,
            "cv_round": cv_round}


def make_cv_configs(out_dir, arms, rounds):
    """Write <cv_run_name>.json for every (arm, round); refuses to change an existing file."""
    texts = {cv_run_name(a, k): _dump(make_cv_config(a, k)) for a in arms for k in rounds}
    for name, text in texts.items():
        p = Path(out_dir) / f"{name}.json"
        if p.exists() and p.read_text() != text:
            raise FileExistsError(f"{p} exists with other content; refusing to change a config a manifest "
                                  "may reference")
    return [_write_new_or_same(Path(out_dir) / f"{n}.json", t) for n, t in texts.items()]


def _split_tiles():
    return data.read_split(REPO / "splits" / "roadseg_v1.csv")


def cv_fold_manifest_path(fold):
    return REPO / "splits" / "manifests" / f"{CV_SCHEME}_fold{fold}.json"


def cv_fold_rows(fold, tiles=None):
    """Staff manifest rows of every labelled tile in CV fold `fold` (train, dev and holdout), in split-file
    order."""
    if fold not in range(data.CV_FOLDS[CV_SCHEME]) or isinstance(fold, bool):
        raise ValueError(f"fold {fold!r} is not a fold of {CV_SCHEME}")
    fold_tiles = [t for t in (tiles or _split_tiles()) if data.fold_of(t, CV_SCHEME) == fold]
    splits = sorted({t.split for t in fold_tiles})
    return [r for split in splits for r in data.staff_manifest(fold_tiles, split)]


def cv_fold_text(fold, tiles=None):
    return json.dumps(cv_fold_rows(fold, tiles), indent=2, allow_nan=False) + "\n"  # as staff write_json


def write_cv_fold_manifests():
    tiles = _split_tiles()
    return [_write_new_or_same(cv_fold_manifest_path(k), cv_fold_text(k, tiles))
            for k in range(data.CV_FOLDS[CV_SCHEME])]


def cv_manifest_rows(cfg_dir, arms, rounds, seed=CV_SEED):
    """One row per (round, arm), round-major (paired folds finish together); each config must equal what
    make_cv_config produces now and each fold manifest what cv_fold_text produces now."""
    paths.assert_not_staff_seed(seed)
    if "final" in rounds:
        raise ValueError("round final has no eval (every tile is in training): train it with "
                         "train_refiner.qsub, not in a CV manifest")
    names, tiles = _select(arms), _split_tiles()
    for k in rounds:
        if cv_fold_manifest_path(k).read_text() != cv_fold_text(k, tiles):
            raise ValueError(f"{cv_fold_manifest_path(k)} differs from the fold file: run cv-fold-manifests")
        for a in names:
            p = Path(cfg_dir) / f"{cv_run_name(a, k)}.json"
            if not p.exists() or p.read_text() != _dump(make_cv_config(a, k)):
                raise ValueError(f"config of {a} round {k} at {p} is missing or stale: run cv-make-configs")
    return [{"arm": a, "seed": int(seed), "config": str(Path(cfg_dir) / f"{cv_run_name(a, k)}.json"),
             "run": cv_run_name(a, k), "variant": variant_of(a),
             "config_sha256": sha256_file(Path(cfg_dir) / f"{cv_run_name(a, k)}.json"), "cv_round": k,
             "eval_manifest": str(cv_fold_manifest_path(k).relative_to(REPO)),
             "eval_manifest_sha256": sha256_file(cv_fold_manifest_path(k))}
            for k in rounds for a in names]


def cv_baseline_path(fold):
    return ae.WEIGHTS_DIR / f"baseline_h0_{data.cv_head_tag(CV_SCHEME, (fold,))}.safetensors"


def _st_meta(path):
    with safe_open(str(path), "pt") as f:
        return f.metadata() or {}


def build_cv_baseline(fold, path=None, load_encoder=None, head_tag=None):
    """Encoder + CV head (default x{fold}) as a staff-loadable baseline file (metadata as ae.save_baseline
    plus the head's fold_scheme, excluded_folds, file name and sha256); written to a temp file, renamed.
    ae is the encoder_select module: one with save_baseline_file (side_v3l) writes the file itself, with its
    own preprocess tag and patch; otherwise (active_encoder, DINOv2) dinov2.save_baseline as before."""
    head_tag = head_tag or data.cv_head_tag(CV_SCHEME, (fold,))
    head_path, path = ae.h0_file(head_tag), Path(path or cv_baseline_path(fold))
    if not head_path.is_file():
        raise FileNotFoundError(f"eval baseline of fold {fold} needs head file {head_path} "
                                "(scripts/qsub/train_h0_cv.qsub)")
    hmeta = _st_meta(head_path)
    data.check_cv_head(hmeta, CV_SCHEME, {fold}, head_path)
    head = dinov2.H0Head(ae.CHANNELS)  # the head class both modules' load_baseline build
    head.load_state_dict({n[5:]: v for n, v in load_file(str(head_path)).items()}, strict=True)
    fold_meta = {"fold_scheme": hmeta["fold_scheme"], "excluded_folds": hmeta["excluded_folds"],
                 "head_file": head_path.name, "head_sha256": data.sha256(head_path)}
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")  # tasks share the FS
    vit = (load_encoder or ae.load_encoder)("cpu")
    if hasattr(ae, "save_baseline_file"):
        ae.save_baseline_file(tmp, head, fold_meta, vit=vit)
    else:
        meta = {"vit_name": ae.VIT_NAME, "img_size": str(ae.IMG_SIZE),
                "encoder_sha256": data.sha256(ae.ENCODER_FILE), **fold_meta}
        dinov2.save_baseline(tmp, vit, head, meta)
    os.replace(tmp, path)
    return path


def check_cv_baseline(path, fold):
    """ValueError unless the eval baseline at `path` holds head x{fold}: metadata fold_scheme CV_SCHEME and
    excluded_folds exactly {fold}, every head.* tensor equal to the head file's, the current encoder's
    sha256, and the encoder module's preprocess tag (its load_baseline refuses any other, but only at eval
    time, after training)."""
    meta, tag = _st_meta(path), data.cv_head_tag(CV_SCHEME, (fold,))
    if meta.get("preprocess") != ae.PREPROCESS:
        raise ValueError(f"eval baseline {path} records preprocess {meta.get('preprocess')!r}, encoder "
                         f"module {ae.__name__} needs {ae.PREPROCESS!r}; delete the baseline to rebuild it")
    data.check_cv_head(meta, CV_SCHEME, {fold}, path)
    excluded = sorted(int(k) for k in meta["excluded_folds"].split(","))
    if excluded != [fold]:
        raise ValueError(f"eval baseline {path} records excluded folds {excluded}, but scored fold {fold} "
                         f"must get y0 from head {tag}, trained without only fold {fold}")
    want = load_file(str(ae.h0_file(tag)))
    with safe_open(str(path), "pt") as f:
        got = {k: f.get_tensor(k) for k in f.keys() if k.startswith("head.")}
    if got.keys() != want.keys() or not all(torch.equal(got[k], want[k]) for k in want):
        raise ValueError(f"eval baseline {path}: its head tensors differ from {ae.h0_file(tag)} (compared "
                         "every head.* tensor); delete the baseline to rebuild it")
    enc = data.sha256(ae.ENCODER_FILE)
    if meta.get("encoder_sha256") != enc:
        raise ValueError(f"eval baseline {path} records encoder_sha256 {meta.get('encoder_sha256')}, the "
                         f"encoder file {ae.ENCODER_FILE} has {enc}")


def ensure_cv_baseline(fold, load_encoder=None):
    """The eval baseline of scored fold `fold`, built once (cv_baseline_path) and checked on every call; an
    existing file that fails the check is never rebuilt over."""
    path = cv_baseline_path(fold)
    if not path.exists():
        build_cv_baseline(fold, path, load_encoder)
    check_cv_baseline(path, fold)
    return path


def eval_baseline(row):
    """Baseline file for a task_line row: the default baseline for a screen row, else ensure_cv_baseline."""
    if row["cv_round"] is None:
        if not Path(ae.BASELINE_FILE).is_file():
            raise FileNotFoundError(f"default baseline {ae.BASELINE_FILE} is missing")
        return Path(ae.BASELINE_FILE)
    return ensure_cv_baseline(row["cv_round"])


def _rounds(text):
    return [k if k == "final" else int(k) for k in _list(text)]


def _list(text):
    return [x for x in (text or "").split(",") if x.strip()]


def _wave_arms(wave):
    """The arm names of a wave (None = the default wave-1 selection)."""
    return {1: None, 2: list(WAVE2), 3: list(WAVE3), 4: list(WAVE4), 5: list(WAVE5)}[wave]


def _arms_arg(text):
    """--arms: omitted = all arms (None); an explicitly empty value is an error, never "all"."""
    out = _list(text)
    if not out:
        raise argparse.ArgumentTypeError("empty --arms (omit the option for all arms)")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("make-configs")
    c.add_argument("--out", type=Path, default=SCREEN / "cfg")
    c.add_argument("--wave", type=int, choices=(1, 2, 3, 4, 5), default=1)
    c.add_argument("--arms", type=_arms_arg, default=None, help="these arms instead of --wave's")
    c = sub.add_parser("manifest")
    c.add_argument("--seeds", required=True)
    c.add_argument("--tag", required=True)
    c.add_argument("--arms", type=_arms_arg, default=None)
    c.add_argument("--wave", type=int, choices=(1, 2, 3, 4, 5), default=1)
    c.add_argument("--exclude", default="")
    c.add_argument("--cfg", type=Path, default=SCREEN / "cfg")
    c.add_argument("--out-dir", type=Path, default=SCREEN)
    c = sub.add_parser("task-line")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--index", type=int, required=True)
    sub.add_parser("train-action").add_argument("run_dir", type=Path)
    c = sub.add_parser("prep-eval")
    c.add_argument("run_dir", type=Path)
    c.add_argument("--eval-name", default="eval_dev")
    sub.add_parser("cv-fold-manifests")
    c = sub.add_parser("cv-make-configs")
    c.add_argument("--out", type=Path, default=SCREEN / "cfg")
    c.add_argument("--arms", type=_arms_arg, default=list(CV_ARMS))
    c.add_argument("--rounds", type=_rounds, default=[0, 1, 2, 3, 4])
    c = sub.add_parser("cv-manifest")
    c.add_argument("--tag", required=True)
    c.add_argument("--arms", type=_arms_arg, default=list(CV_ARMS))
    c.add_argument("--rounds", type=_rounds, default=[0, 1, 2, 3, 4])
    c.add_argument("--cfg", type=Path, default=SCREEN / "cfg")
    c.add_argument("--out-dir", type=Path, default=SCREEN)
    c = sub.add_parser("eval-baseline")
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--index", type=int, required=True)
    c = sub.add_parser("promote")
    c.add_argument("--runs", type=Path, default=RUNS)
    c.add_argument("--arms", type=_arms_arg, default=None)
    c.add_argument("--wave", type=int, choices=(1, 3), default=1)
    c.add_argument("--names", action="store_true", help="print only the promoted arms, comma-separated")
    c = sub.add_parser("list-arms")
    c.add_argument("--wave", type=int, choices=(1, 2, 3, 4, 5), default=1)
    c.add_argument("--arms", type=_arms_arg, default=None)
    c.add_argument("--exclude", default="")
    c = sub.add_parser("smoke-prep")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--arms", type=_arms_arg, default=None)
    c = sub.add_parser("smoke-check")
    c.add_argument("run_dir", type=Path)
    c.add_argument("probe_dir", type=Path)
    c.add_argument("arm")
    c = sub.add_parser("compare-logs")
    c.add_argument("run_a", type=Path)
    c.add_argument("run_b", type=Path)
    a = p.parse_args(argv)

    if a.cmd == "make-configs":
        for path in make_configs(a.out, _select(a.arms) if a.arms is not None else _wave_arms(a.wave)):
            print(path)
    elif a.cmd == "manifest":
        rows = manifest_rows(a.cfg, [int(s) for s in _list(a.seeds)],
                             a.arms if a.arms is not None else _wave_arms(a.wave), _list(a.exclude))
        out = write_manifest(a.out_dir / f"manifest_{a.tag}.tsv", rows)
        print(f"{out}\t{len(rows)} tasks (qsub -t 1-{len(rows)} -tc 6 -v {submit_vars(out)} "
              "scripts/qsub/screen_run.qsub)")
    elif a.cmd == "task-line":
        r = task_line(a.manifest, a.index)
        print(r["arm"], r["seed"], r["config"], r["run"], r["variant"], r["eval_manifest"], r["eval_name"])
    elif a.cmd == "train-action":
        print(train_action(a.run_dir).value)
    elif a.cmd == "prep-eval":
        print(prep_eval(a.run_dir, eval_name=a.eval_name).value)
    elif a.cmd == "cv-fold-manifests":
        for path in write_cv_fold_manifests():
            print(path)
    elif a.cmd == "cv-make-configs":
        for path in make_cv_configs(a.out, a.arms, a.rounds):
            print(path)
    elif a.cmd == "cv-manifest":
        rows = cv_manifest_rows(a.cfg, a.arms, a.rounds)
        out = write_manifest(a.out_dir / f"manifest_{a.tag}.tsv", rows, cols=CV_MANIFEST_COLS)
        print(f"{out}\t{len(rows)} tasks (qsub -t 1-{len(rows)} -tc 6 -v {submit_vars(out)} "
              "scripts/qsub/screen_run.qsub)")
    elif a.cmd == "eval-baseline":
        print(eval_baseline(task_line(a.manifest, a.index)))
    elif a.cmd == "promote":
        res = promote(a.runs, a.arms, wave=a.wave)
        missing = [arm for arm, r in res.items() if r.status is Promotion.MISSING]
        if missing:
            print(f"missing ({len(missing)}): {','.join(missing)}", file=sys.stderr)
        if a.names:  # stdout stays empty on failure, so "$(promote --names)" can never become a manifest
            names = [arm for arm, r in res.items() if r.status in GO]
            if missing or not names:
                print("promote --names: " + ("score-gated arms lack an s11 report" if missing
                                             else "no arm promoted"), file=sys.stderr)
                return 1
            print(",".join(names))
        else:
            thr = next(iter(res.values())).threshold if res else float("nan")
            ref = W3_REF if a.wave == 3 else BASE
            print(f"# threshold = mean({ref} s11-s13) - margin() = {thr:.4f} (margin {margin()})")
            print("# arm\tkind\tstatus\tscore_status\ts11_score")
            for arm, r in res.items():
                sc = "NA" if r.score is None else f"{r.score:.4f}"
                print(f"{arm}\t{ALL_KINDS[arm]}\t{r.status.value}\t{r.score_status.value}\t{sc}")
    elif a.cmd == "list-arms":
        arms = a.arms if a.arms is not None else _wave_arms(a.wave)
        print(" ".join(_select(arms, _list(a.exclude))))
    elif a.cmd == "smoke-prep":
        for arm in _select(a.arms):
            path = a.out / f"{arm}_probe.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_dump(probe_config(arm)))
        print(smoke_manifest(a.out / "smoke_dev4.json"))
    elif a.cmd == "smoke-check":
        r = smoke_check(a.run_dir, a.probe_dir)
        tag = "SMOKE_OK" if r["ok"] else "SMOKE_FAIL"
        print(f"{tag} {a.arm} peak_cuda_gib={r['peak_cuda_gib']} "
              f"probe_peak_cuda_gib={r['probe_peak_cuda_gib']} score={r['score']}"
              + ("" if r["ok"] else f" why={'; '.join(r['why'])}"))
        return 0 if r["ok"] else 1
    elif a.cmd == "compare-logs":
        r = compare_logs(a.run_a, a.run_b)
        print(f"{'M5_OK' if r['ok'] else 'M5_FAIL'} loss_log_equal={r['equal']} n={r['n']} "
              f"max_abs_diff={r['max_abs_diff']} ema_weights_equal={r['weights_equal']}")
        return 0 if r["ok"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
