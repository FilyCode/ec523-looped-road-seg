"""Refiner training on cached features. H0 frozen. One EMA checkpoint serves every K."""
import inspect
import json
import math
import os
import random
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from submission.v2 import tokens_of, with_rgb

from roadseg import blank, cache, data, enrich, signals
from roadseg.aux import AuxHeads, aux_loss, batch_targets, targets_from_labels
from roadseg.encoders.dinov2 import h0_logits
from roadseg.losses import (
    ceiling_loss,
    distill_loss,
    interior_hole_loss,
    masked_bce,
    neg_topk_loss,
    settle_loss,
    stay_put_loss,
    step_loss,
    targets,
    tversky_loss,
)

# Every config key read by fit / unroll_loss / pick_weights / TileSet (via scripts/train_refiner.py).
# Model keys ("model", "v2", "variant") are read by unrolled.builder, not here.
CONFIG_KEYS = frozenset({
    # v1
    "seed", "ema_decay", "lr", "weight_decay", "batch_size", "epochs", "warmup_steps", "grad_clip",
    "cldice_iters", "loss_weights", "step_weights", "step_weights_k6", "p_k6", "feedback", "stress_fraction",
    "cldice_from_step",  # int, absent/0 = v1 (clDice weighted at every step); clDice zeroed for step i < this
    # v2 screen training signals (each defaults to v1 behaviour)
    "y0_noise", "answer_subset", "detach_y", "random_k", "progress", "fixed_point_w", "edge_w",
    "skel_recall_w", "grid_flip", "feat_mask", "placebo_draw", "grad_accum",
    "aux",  # sub-keys orient_w, conn_w, optional dir_w (SIGNAL_SUBKEYS)
    # wave 3 (each absent = the screen behaviour, bit for bit)
    "state_noise",  # {"p", "sigma"}: noise on the initial recurrent state (Anil 2022), training only
    "resid_focus",  # {"lam"}: lam * BCE of step i weighted by step i-1's error (steps >= 1)
    "flip_cache",  # sub-key p (SIGNAL_SUBKEYS): TileSet reads the aug_hflip / aug_vflip feature caches
    "rot_cache",  # sub-key p: aug_rot90 / aug_rot180 / aug_rot270 caches (not with flip_cache)
    # wave 4
    "enrich",  # ranges of roadseg.enrich.KEYS (all required): TileSet augments the RGB tile, fit encodes it
    "v2",  # model options (unrolled.builder); fit reads v2.rgb_readout only (needs_rgb: TileSet adds the RGB)
    "wd_exclude",  # w6: true = no weight decay on ndim < 2 params, tokens (decay_split); absent = one group
    "log_gnorm",  # w6: true = the 50-step log entry also has "gnorm" (pre-clip grad norm); absent = no field
    "cooldown_epochs",  # w6: int, linear LR ramp to 0 over the last N epochs before end_step; absent = cosine
    "fold_scheme",  # data.FOLD_SCHEMES; absent = "id64" (every run so far): TileSet folds, fold-head check
    "fold_heads",  # fold-head file tag prefix (ae.h0_file(prefix + k)); absent = the scheme's default set
    "cv_round",  # CV schemes (data.CV_FOLDS) only, required there: scored fold 0..n-1 or "final" (all data)
    "val_every",  # epochs between dev validations (roadseg/devval.py); absent = none, nothing else changes
    "stop_epoch",  # int 1..epochs: stop after this epoch, the LR schedule still spans epochs; absent = epochs
    "copies",  # {"n", "geometry", "colour"}: TileSet yields n items per tile per epoch (roadseg/enrich.py)
    # wave 5 empty tiles (each absent = the behaviour before, bit for bit)
    "neg_topk",  # {"lam", optional "frac"}: lam * losses.neg_topk_loss per weighted step, times w_i
    "interior_w",  # {"lam", "r"}: lam * losses.interior_hole_loss per weighted step AND on the L_prog step
    "tversky",  # {"w", "alpha", "beta"} (w9): w * losses.tversky_loss per weighted step AND on L_prog
    "stay_w",  # float: stay_w * losses.stay_put_loss(y_i, y0) per weighted step, times w_i
    "cldice_per_image",  # bool: soft_cldice per image, then the batch mean (every step_loss of the unroll)
    # wave 5b road blanking (each absent = the behaviour before, bit for bit; roadseg/blank.py)
    "empty_sampler",  # {"share"}: blank.EmptySampler draws GT-empty tiles at that share instead of shuffling
    "blank",  # {"mode", "p", "types", "cell"}: TileSet makes 2 x 2 mosaic items (blank.Mosaic; needs enrich)
    # wave 5 loss mix (each absent = the behaviour before, bit for bit)
    "lovasz_last",  # bool: Lovasz weight 0 on every weighted step of the unroll but the last one
    "label_smoothing",  # float eps in [0, 1): BCE targets eps/2 and 1 - eps/2 in every step_loss of training
    "logit_ceiling",  # {"lam", "c"}: lam * ceiling_loss(y_i, c) on every weighted step but the last
    # wave 5 SAM / self-distillation (each absent = the behaviour before, bit for bit)
    "sam",  # {"rho", optional "adaptive"}: sharpness-aware step in fit (sam_backward; ASAM when adaptive)
    "self_distill",  # {"lam", optional "steps", "tau"}: lam * distill_loss(y_i, y_last) for 1-based steps i
    # wave 5k loop shaping (absent = the behaviour before, bit for bit; progress "window" is a sub-key)
    "late_fixed_point",  # {"lam", "nmax"}: lam * settle_loss of one GT-fed step after n <= nmax detached ones
})
# Feature-cache variant -> signals.dihedral id (image transformed before encoding; labels the same way).
AUG_VARIANTS = {"aug_hflip": 1, "aug_vflip": 2, "aug_rot90": 3, "aug_rot180": 4, "aug_rot270": 5}
FLIP_VARIANTS = ("aug_hflip", "aug_vflip")  # flip_cache chooses among these (sorted order = the v1 draw)
ROT_VARIANTS = ("aug_rot180", "aug_rot270", "aug_rot90")  # rot_cache chooses among these (sorted)
GRID_GROUPS = {"flip": signals.FLIPS, "d4": signals.DIHEDRAL}
SIG_SEED_OFFSET = 1_000_003


def _kwargs_of(fn):
    return frozenset(n for n, q in inspect.signature(fn).parameters.items() if q.default is not q.empty)


# Allowed sub-keys of each dict-valued signal key (the signal functions' keyword arguments).
SIGNAL_SUBKEYS = {
    "y0_noise": _kwargs_of(signals.corrupt_y0), "answer_subset": _kwargs_of(signals.answer_subset) - {"gt"},
    "feat_mask": _kwargs_of(signals.mask_tokens), "random_k": frozenset({"kmax"}),
    "progress": frozenset({"m", "alpha", "force", "window"}), "grid_flip": frozenset({"p", "group"}),
    "aux": frozenset({"orient_w", "conn_w", "dir_w"}), "state_noise": frozenset({"p", "sigma"}),
    "resid_focus": frozenset({"lam"}), "flip_cache": frozenset({"p"}), "rot_cache": frozenset({"p"}),
    "enrich": frozenset(enrich.KEYS) | {"d4"}, "copies": frozenset({"n", "geometry", "colour"}),
    "neg_topk": frozenset({"lam", "frac"}), "interior_w": frozenset({"lam", "r"}),
    "tversky": frozenset({"w", "alpha", "beta"}),
    "logit_ceiling": frozenset({"lam", "c"}),
    "empty_sampler": frozenset({"share"}),
    "blank": frozenset({"mode", "p", "types", "cell"}),
    "sam": frozenset({"rho", "adaptive"}), "self_distill": frozenset({"lam", "steps", "tau"}),
    "late_fixed_point": frozenset({"lam", "nmax"}),
}
REQUIRED_SUBKEYS = {"random_k": {"kmax"}, "aux": {"orient_w", "conn_w"}, "flip_cache": {"p"},
                    "rot_cache": {"p"}, "state_noise": {"p", "sigma"}, "resid_focus": {"lam"},
                    "enrich": set(enrich.KEYS), "copies": {"n", "geometry", "colour"}, "neg_topk": {"lam"},
                    "interior_w": {"lam", "r"}, "tversky": {"w", "alpha", "beta"},
                    "logit_ceiling": {"lam", "c"}, "empty_sampler": {"share"},
                    "blank": {"mode", "p", "types", "cell"}, "sam": {"rho"}, "self_distill": {"lam"},
                    "late_fixed_point": {"lam", "nmax"}}
# Augmentations that cannot be combined with enrich. flip_cache/rot_cache read cached features, enrich encodes
# on the fly: always refused. grid_flip is refused unless enrich d4 is False or "mirrors" (enrich then applies
# no d4 rotation, and grid_flip acts on the encoded features inside forward_backward).
ENRICH_EXCLUSIVE = ("grid_flip", "flip_cache", "rot_cache")


def check_signals(config):
    """ValueError on a dict-valued signal key that is not a dict, has an unknown sub-key or lacks a
    required one (a typo must not silently fall back to a default), or on a stop_epoch outside 1..epochs."""
    stop = config.get("stop_epoch")
    if stop is not None and (isinstance(stop, bool) or not isinstance(stop, int)
                             or not 1 <= stop <= config["epochs"]):
        raise ValueError(f"config stop_epoch must be an int with 1 <= stop_epoch <= epochs "
                         f"({config['epochs']}): training stops after that epoch on the LR schedule of all "
                         f"epochs; got {stop!r}")
    for key, allowed in SIGNAL_SUBKEYS.items():
        v = config.get(key)
        if v is None:
            continue
        if not isinstance(v, dict):
            raise ValueError(f"config {key} must be a dict, got {v!r}")
        if set(v) - allowed:
            raise ValueError(f"config {key}: unknown sub-keys {sorted(set(v) - allowed)}; "
                             f"allowed {sorted(allowed)}")
        if REQUIRED_SUBKEYS.get(key, set()) - set(v):
            raise ValueError(f"config {key}: missing {sorted(REQUIRED_SUBKEYS[key] - set(v))}")
    mode = (config.get("answer_subset") or {}).get("mode", "block")
    if mode not in signals.ANSWER_MODES:
        raise ValueError(f"config answer_subset mode must be one of {signals.ANSWER_MODES}, got {mode!r}")
    sn = config.get("state_noise")
    if sn is not None and not (0 <= sn["p"] <= 1 and sn["sigma"] >= 0):
        raise ValueError(f"config state_noise needs 0 <= p <= 1 and sigma >= 0, got {sn!r}")
    rf = config.get("resid_focus")
    if rf is not None and not rf["lam"] >= 0:
        raise ValueError(f"config resid_focus lam must be >= 0, got {rf['lam']!r}")
    nt = config.get("neg_topk")
    if nt is not None and not (nt["lam"] >= 0 and 0 < nt.get("frac", 0.001) <= 1):
        raise ValueError(f"config neg_topk needs lam >= 0 and 0 < frac <= 1, got {nt!r}")
    iw = config.get("interior_w")
    if iw is not None and not (iw["lam"] >= 0 and isinstance(iw["r"], int) and iw["r"] >= 1):
        raise ValueError(f"config interior_w needs lam >= 0 and an integer r >= 1, got {iw!r}")
    tv = config.get("tversky")
    if tv is not None and not (all(isinstance(tv[k], (int, float)) and not isinstance(tv[k], bool)
                                   for k in ("w", "alpha", "beta"))
                               and tv["w"] > 0 and tv["alpha"] >= 0 and tv["beta"] >= 0
                               and tv["alpha"] + tv["beta"] > 0):
        raise ValueError(f"config tversky needs numeric w > 0, alpha >= 0, beta >= 0, alpha + beta > 0, "
                         f"got {tv!r}")
    lc = config.get("logit_ceiling")
    if lc is not None and not (lc["lam"] >= 0 and lc["c"] > 0):
        raise ValueError(f"config logit_ceiling needs lam >= 0 and c > 0, got {lc!r}")
    ls = config.get("label_smoothing", 0.0)
    if isinstance(ls, bool) or not isinstance(ls, (int, float)) or not 0 <= ls < 1:
        raise ValueError(f"config label_smoothing must be a number in [0, 1), got {ls!r}")
    if not isinstance(config.get("lovasz_last", False), bool):
        raise ValueError(f"config lovasz_last must be a bool, got {config['lovasz_last']!r}")
    sam = config.get("sam")
    if sam is not None and (isinstance(sam["rho"], bool) or not isinstance(sam["rho"], (int, float))
                            or not sam["rho"] >= 0 or not isinstance(sam.get("adaptive", False), bool)):
        raise ValueError(f"config sam needs a number rho >= 0 (ascent radius) and a bool adaptive (ASAM), "
                         f"got {sam!r}")
    sd = config.get("self_distill")
    if sd is not None:
        steps = sd.get("steps", [1, 2])
        if (not sd["lam"] >= 0 or not sd.get("tau", 1.0) > 0 or not isinstance(steps, list) or not steps
                or any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in steps)):
            raise ValueError(f"config self_distill needs lam >= 0, tau > 0 and steps a non-empty list of "
                             f"1-based step numbers (ints >= 1), got {sd!r}")
    win = (config.get("progress") or {}).get("window")
    if win is not None and (isinstance(win, bool) or not isinstance(win, int) or win < 1):
        raise ValueError(f"config progress window (most steps with gradient per progress draw) must be an "
                         f"int >= 1 or absent, got {win!r}")
    lfp = config.get("late_fixed_point")
    if lfp is not None:
        if isinstance(lfp["lam"], bool) or not isinstance(lfp["lam"], (int, float)) or not lfp["lam"] >= 0:
            raise ValueError(f"config late_fixed_point lam (weight of the settle loss) must be a number "
                             f">= 0, got {lfp['lam']!r}")
        if isinstance(lfp["nmax"], bool) or not isinstance(lfp["nmax"], int) or lfp["nmax"] < 0:
            raise ValueError(f"config late_fixed_point nmax (most detached steps before the GT-fed step) "
                             f"must be an int >= 0, got {lfp['nmax']!r}")
    if not config.get("stay_w", 0) >= 0:
        raise ValueError(f"config stay_w (stay-put anchor weight) must be >= 0, got {config['stay_w']!r}")
    if not isinstance(config.get("cldice_per_image", False), bool):
        raise ValueError(f"config cldice_per_image must be a bool, got {config['cldice_per_image']!r}")
    pwr = (config.get("y0_noise") or {}).get("p_wipe_road")
    if pwr is not None and not 0 <= pwr <= 1:
        raise ValueError(f"config y0_noise p_wipe_road (wipe probability of a tile with GT road) must be in "
                         f"[0, 1] or absent, got {pwr!r}")
    if (config.get("aux") or {}).get("dir_w", 0) < 0:
        raise ValueError(f"config aux dir_w must be >= 0, got {config['aux']['dir_w']!r}")
    cfs = config.get("cldice_from_step", 0)
    if isinstance(cfs, bool) or not isinstance(cfs, int) or cfs < 0:
        raise ValueError(f"config cldice_from_step must be a non-negative int, got {cfs!r}")
    group = (config.get("grid_flip") or {}).get("group", "flip")
    if group not in GRID_GROUPS:
        raise ValueError(f"config grid_flip group must be one of {sorted(GRID_GROUPS)}, got {group!r}")
    if config.get("flip_cache") is not None and config.get("rot_cache") is not None:
        raise ValueError("config flip_cache and rot_cache are mutually exclusive: TileSet draws one cached "
                         "variant per sample from a single probability")
    v2o = config.get("v2") or {}
    structured = [k for k in ("rgb_readout", "step_count") if v2o.get(k)]
    if v2o.get("damp", 1.0) != 1.0:  # damp 1.0 is off; any other value makes z a LoopState (roadseg/v2.py)
        structured.append("damp")
    if structured and config.get("state_noise") is not None:
        raise ValueError(f"config v2 {structured} cannot be combined with state_noise: it noises z as a "
                         "token tensor, these options make z a LoopState")
    cp = config.get("copies")
    if cp is not None:
        if (config.get("enrich") or {}).get("d4", True) is not False:
            raise ValueError("config copies needs config enrich with d4 False: copies c >= 1 are made on the "
                             "RGB tile before encoding and draw their own geometry; copy 0 must be the plain "
                             "tile")
        both = [k for k in ENRICH_EXCLUSIVE if config.get(k) is not None]
        if both:
            raise ValueError(f"config copies cannot be combined with {both}: grid_flip moves the whole "
                             "batch (copy 0 would not stay the plain tile); flip_cache/rot_cache read cached "
                             "features")
        if isinstance(cp["n"], bool) or not isinstance(cp["n"], int) or cp["n"] < 2:
            raise ValueError(f"config copies n must be an int >= 2 (items per tile per epoch), "
                             f"got {cp['n']!r}")
        for name, ok in (("geometry", lambda v: isinstance(v, str) and v in enrich.COPY_GEOMETRY),
                         ("colour", lambda v: isinstance(v, bool))):
            v = cp[name]
            if isinstance(v, list) and len(v) != cp["n"] - 1:
                raise ValueError(f"config copies {name} as a list needs n - 1 = {cp['n'] - 1} entries (entry "
                                 f"c - 1 is copy c's, copy 0 is the plain tile), got {len(v)}")
            for e in (v if isinstance(v, list) else [v]):
                if not ok(e):
                    what = (f"one of {sorted(enrich.COPY_GEOMETRY)}" if name == "geometry"
                            else "a bool (photometric chain on that copy)")
                    raise ValueError(f"config copies {name} must be {what}, or a list of them, got {e!r}")
    if config.get("enrich") is not None:
        colour_only = config["enrich"].get("d4", True) is False or config["enrich"].get("d4") == "mirrors"
        both = [k for k in ENRICH_EXCLUSIVE
                if config.get(k) is not None and not (colour_only and k == "grid_flip")]
        if both:
            raise ValueError(f"config enrich cannot be combined with {both}: flip_cache/rot_cache read "
                             "cached features and enrich encodes on the fly; grid_flip needs enrich d4 False "
                             "or 'mirrors' (with d4 True or absent enrich already applies a random d4 "
                             "element before encoding)")
        enrich.check(config["enrich"])
    blank.check(config)


def needs_rgb(config):
    """True if the model reads the RGB tile as well as the features (config v2 rgb_readout)."""
    return bool((config.get("v2") or {}).get("rgb_readout", False))


class TileSet(torch.utils.data.Dataset):
    """Items (features, labels, fold); with `aux` True, (features, labels, fold, aux targets), the targets
    (roadseg.aux.targets_from_labels) computed from the returned labels. fit sets `aux` when config["aux"]
    is set.

    With `enrich` set (fit copies config["enrich"]), the first item is the RGB tile instead of its features:
    float32 [3, H, W] in [0, 1] (data.load_tile; the stress PNG when the stress draw picks it) after the
    roadseg.enrich chain, labels moved by the same d4 element. No feature cache is read; fit encodes.

    With `rgb` True (fit sets it when config v2 rgb_readout is on) and no enrich, the item gets one more, last
    element: the RGB tile the features were encoded from (data.load_tile, float32 [3, H, W]; the stress PNG
    when the stress draw picks it), moved by the same d4 element as the labels. With enrich, fit keeps the RGB
    batch.

    With `copies` set as well (fit copies config["copies"]), there are n items per tile: item i is copy
    c = i // N of tile i % N (N tiles), parameters from roadseg.enrich.draw_copy. Copy 0 is the plain tile
    and draws stress exactly as item i % N of a TileSet without copies; copy c >= 1 draws stress from its own
    string. A copy with geometry "grid_mirror": the RGB is not moved, the labels are; when any copy is
    grid_mirror every item gets one more, last element, the signals.DIHEDRAL id t (0 for copy 0 and for
    copies of another kind); fit moves that sample's encoded features by it
    (dihedral_each).

    With `blank` set (fit sets a roadseg.blank.Mosaic from config["blank"]; needs enrich, not copies), item i
    is with the mosaic's probability a composite of same-fold windows (Mosaic.compose, the stress PNGs of the
    donors when the item's stress draw picks stress) instead of tile i, before the enrich chain; every item
    gets one more, last element, its kind code (index in blank.KINDS, 0 = the plain tile)."""

    def __init__(self, tiles, key, feature_root, stress_root=None, stress_fraction=0.0, seed=0, aux=False,
                 fold_scheme="id64"):
        self.tiles, self.key, self.root, self.fold_scheme = tiles, key, Path(feature_root), fold_scheme
        self.stress_root, self.stress_fraction, self.seed = stress_root, stress_fraction, seed
        self.epoch, self.aux, self.aux_dir = 0, aux, False  # fit sets aux_dir from config["aux"]["dir_w"]
        self.flip_p = None  # fit sets it from config["flip_cache"]["p"]; None = v1 (no extra draw)
        self.rot_p = None  # fit sets it from config["rot_cache"]["p"]; check_signals forbids both
        self.enrich = None  # fit sets it from config["enrich"]; None = cached features
        self.copies = None  # fit sets it from config["copies"]; None = one item per tile
        self.rgb = False  # fit sets it from config v2 rgb_readout
        self.blank = None  # fit sets a blank.Mosaic from config["blank"]; None = no mosaic items

    def __len__(self):
        return len(self.tiles) * (1 if self.copies is None else self.copies["n"])

    def __getitem__(self, i):
        c = 0
        if self.copies is not None:
            if not 0 <= i < len(self):
                raise IndexError(f"TileSet item {i} out of range: {len(self)} items")
            c, i = divmod(i, len(self.tiles))
        t = self.tiles[i]
        rng = random.Random(f"{self.seed}:{self.epoch}:{i}" + (f":copy{c}" if c else ""))
        stress = self.stress_root is not None and rng.random() < self.stress_fraction
        def source(u):  # the stress PNG of tile u when this item's stress draw picked stress
            return (replace(u, image=Path(self.stress_root) / "images" / f"{data.tile_id(u)}.png") if stress
                    else u)
        src, rgb, kind = source(t), None, 0
        if self.enrich is not None:
            t = src
            if self.blank is not None:
                brng = random.Random(f"{self.seed}:{self.epoch}:{i}:blank")
                kind = self.blank.kind(brng)
            if kind:  # the composite replaces the tile's pixels and labels; its fold stays tile i's
                rgb, labels = self.blank.compose(kind, brng, data.fold_of(t, self.fold_scheme),
                                                 lambda j: data.load_tile(source(self.tiles[j])))
            else:
                rgb, labels = data.load_tile(t)
            flip_t = 0  # the d4 element is applied to the labels by enrich.apply
            if self.copies is None:
                p = enrich.draw(random.Random(f"{self.seed}:{self.epoch}:{i}:enrich"), self.enrich)
            else:
                p = enrich.draw_copy(c, f"{self.seed}:{self.epoch}:{i}:copies", self.enrich, self.copies)
                if c and enrich.copy_value(self.copies["geometry"], c) == "grid_mirror":  # labels only, below
                    flip_t, p = p["t"], {**p, "t": 0}
            f, labels = enrich.apply(torch.from_numpy(rgb), torch.from_numpy(labels), p)
            rgb = None  # the augmented tile is f; fit keeps it before encoding
        elif stress:
            f = cache.read(cache.path_for(self.root, self.key, t, "stress1001"), self.key,
                           data.sha256(src.image))
            flip_t = 0  # no flipped stress caches
        else:
            flip_t, variant = 0, "clean"
            if self.flip_p is not None and rng.random() < self.flip_p:  # per-sample rng, not the loader gens
                variant = rng.choice(sorted(FLIP_VARIANTS))
                flip_t = AUG_VARIANTS[variant]
            elif self.rot_p is not None and self.flip_p is None and rng.random() < self.rot_p:
                variant = rng.choice(sorted(ROT_VARIANTS))
                flip_t = AUG_VARIANTS[variant]
            f = cache.read(cache.path_for(self.root, self.key, t, variant), self.key, t.image_sha256)
        if self.enrich is None and self.rgb:  # one decode of the image the features came from, and its mask
            rgb, labels = (torch.from_numpy(a) for a in data.load_tile(src))
            rgb = signals.dihedral(rgb, flip_t)
        elif self.enrich is None:
            with Image.open(t.mask) as im:  # mask only: load_tile would also decode the unused RGB image
                labels = torch.from_numpy(np.asarray(im).astype(np.uint8))
        labels = signals.dihedral(labels, flip_t)  # same transform the cached image went through
        extra = () if rgb is None else (rgb,)
        if self.copies is not None and enrich.has_grid_mirror(self.copies):  # every item, any copy kind
            extra = (*extra, flip_t)
        if self.blank is not None:
            extra = (*extra, kind)
        fold = data.fold_of(t, self.fold_scheme)
        if self.aux:  # from the final labels (any label transform must come before this line)
            return (f, labels, fold, targets_from_labels(labels.numpy(), direction=self.aux_dir), *extra)
        return (f, labels, fold, *extra)


def dihedral_each(x, ts):
    """x [B, ...] with sample b moved by signals.DIHEDRAL element ts[b] (TileSet copies "grid_mirror")."""
    return torch.stack([signals.dihedral(x[b], int(t)) for b, t in enumerate(ts)])


def loader_workers(env=None):
    """DataLoader workers = granted SGE slots - 1 (the main process uses one), at most 4.

    Training reads cached features, so it uses about 1.25 cores on average (qacct, 221 jobs, Oct 2026);
    the qsub scripts request 3 slots (D023 amendment 2). Outside SGE (no NSLOTS) it falls back to 2.
    """
    env = os.environ if env is None else env
    return max(0, min(4, int(env.get("NSLOTS", "3")) - 1))


def require_aug_caches(config, train_set):
    """FileNotFoundError naming the missing directory when flip_cache / rot_cache is configured but a variant
    cache dir it draws from is absent (they were deleted on 2026-10-31, D023)."""
    if config.get("flip_cache") is not None:
        variants = FLIP_VARIANTS
    elif config.get("rot_cache") is not None:
        variants = ROT_VARIANTS
    else:
        return
    if not getattr(train_set, "tiles", None):
        return
    for v in variants:
        d = cache.path_for(train_set.root, train_set.key, train_set.tiles[0], v).parents[1]
        if not d.is_dir():
            raise FileNotFoundError(
                f"aug cache {d} deleted on 2026-10-31 (disk cleanup, D023); re-encode with "
                f"`qsub -v VARIANT={v} scripts/qsub/build_cache.qsub` to use flip_cache/rot_cache")


def pick_weights(gen, config, sig_gen=None):
    """v1: K=6 weights with prob p_k6, else the K=4 weights. With config["random_k"] = {"kmax": n}:
    K ~ U{1..n}, weights 1/K each, drawn from sig_gen; the main generator still makes its one draw, so
    the data order is unchanged. random_k without sig_gen raises (never falls back to gen)."""
    u = float(torch.rand(1, generator=gen))
    rk = config.get("random_k")
    if rk is not None:
        if sig_gen is None:
            raise ValueError("random_k draws from sig_gen; pick_weights got sig_gen=None")
        k = int(torch.randint(1, int(rk["kmax"]) + 1, (1,), generator=sig_gen))
        return [1.0 / k] * k
    if u < config["p_k6"]:
        return list(config["step_weights_k6"])
    return list(config["step_weights"])


@torch.no_grad()
def oof_y0(fold_heads, f, fold, out_hw):
    """Out-of-fold first guess: each tile's y0 from the head mapped to its fold.

    `fold_heads` is {fold: head that never saw that fold} (CV schemes, scripts/train_refiner.py
    load_fold_heads) or the two-fold list [head trained on fold 0, head trained on fold 1], read as
    {0: heads[1], 1: heads[0]} with every nonzero fold counted as 1 (the pick before CV: fold == 0 or not).
    Each head runs on the whole batch and the rows are picked by fold, as that pick did (bit-identical to it).
    ValueError if a tile's fold has no head."""
    if not isinstance(fold_heads, dict):
        if len(fold_heads) != 2:
            raise ValueError(f"oof_y0 got a list of {len(fold_heads)} heads; a list means the two-fold set "
                             "[fold-0 head, fold-1 head]; pass {fold: head} for more folds")
        fold_heads, fold = {0: fold_heads[1], 1: fold_heads[0]}, (fold != 0).long()
    present = sorted(set(fold.tolist()))
    missing = [k for k in present if k not in fold_heads]
    if missing:
        raise ValueError(f"oof_y0: tiles of fold(s) {missing} have no out-of-fold head (heads for folds "
                         f"{sorted(fold_heads)}); a tile of the scored fold must not be trained on")
    fold = fold.view(-1, 1, 1, 1).to(f.device)
    y = None
    for k in present:
        y_k = h0_logits(fold_heads[k], f, out_hw)
        y = y_k if y is None else torch.where(fold == k, y_k, y)
    return y


FEEDBACK = ("previous", "initial")


def unroll_loss(model, f, y0, gt, valid, weights, iters, loss_w, feedback="previous", config=None,
                sig_gen=None, parts=None, aux=None):
    """feedback="previous": step t is fed step t-1's output (the contract). "initial": every step is
    fed y0, state still carried (control 2c; the path of staff --ablation no-mask-feedback).

    `config` (optional) switches on the training signals; with None or v1 keys only, this is the v1 loss:
    detach_y (feed y.detach()), answer_subset (feed y with random blocks reset to y0), edge_w and
    skel_recall_w (per weighted step, times that step's weight), fixed_point_w (GT fed as the answer must
    stay GT) and progress (Bansal 2022 Alg. 1). `parts`, if a dict, receives each term's detached share of
    the returned total.

    config["state_noise"] = {"p", "sigma"}: after initialize, per sample with prob p the state gets
    sigma * std(state) * N(0, 1) added (signals.noise_state, drawn from sig_gen). config["resid_focus"] =
    {"lam"}: each weighted step i >= 1 adds lam * BCE(y_i) weighted per pixel by |sigmoid(y_{i-1}) - gt|
    (detached, step i-1's output; part "resid_focus"), times w_i like the edge term.

    config["aux"] = {"orient_w", "conn_w", optional "dir_w"} needs `aux` = (AuxHeads, targets from
    roadseg.aux.batch_targets): at every weighted step t the heads read the grid tokens of the step-t
    state and w_t * aux_loss is added (part "aux"), like the edge term (so it is scaled by 1 - alpha
    under progress; not in L_prog or the fixed-point step).

    config["cldice_from_step"] = n (int, default 0): step i's clDice weight (loss_w[2]) is zeroed for i < n,
    so early steps are scored on BCE + Lovasz only and clDice rewards connectivity only from step n on
    (targets the P3 decay: today clDice penalises a later step's imperfect topology the same as a first
    guess's, which never rewards a step specifically for improving connectivity over the step before it).

    Empty-tile terms (wave 5), each at every weighted step i times w_i, like the edge term (so scaled by
    1 - alpha under progress; not in L_prog or the fixed-point step): config["neg_topk"] = {"lam", optional
    "frac" (default 0.001)} adds lam * losses.neg_topk_loss(y_i) (part "neg_topk"); config["stay_w"] adds
    stay_w * losses.stay_put_loss(y_i, y0) (part "stay"), y0 being the first guess this unroll was given.
    config["interior_w"] = {"lam", "r"} (wave 6) adds lam * interior_hole_loss(y_i, r) at every weighted
    step (part "interior"), and the same term on the supervised step of L_prog (part "interior_prog", see
    progress_loss): L_prog is the only supervision of the steps beyond the unroll.
    config["cldice_per_image"] = True computes clDice per image in every step_loss here, in L_prog and in the
    fixed-point step.

    Loss mix (wave 5): config["label_smoothing"] = eps smooths the BCE targets in every step_loss here, in
    L_prog and in the fixed-point step (not in the resid_focus / aux BCE). config["lovasz_last"] = True sets
    the Lovasz weight to 0 on every weighted step but the last one (the last index with a nonzero weight: K-1
    of a K-step weights list, also under random_k and the K=6 draw); L_prog and the fixed-point step are one
    last step each and keep the full loss. `cldice_from_step` and `lovasz_last` compose: the former zeroes
    loss_w[2] for i < n, the latter then additionally zeroes loss_w[1] for every step but the last.
    config["logit_ceiling"] = {"lam", "c"} adds lam * losses.ceiling_loss(y_i, c) at every weighted step but
    the last, times w_i like the edge term (part "ceiling"; scaled by 1 - alpha under progress; not in
    L_prog or the fixed-point step).

    Self-distillation (wave 5): config["self_distill"] = {"lam", optional "steps" (1-based, default [1, 2]),
    "tau" (default 1)} adds lam * losses.distill_loss(y_i, y_last, tau) for each listed step i before the last
    (`last` as for lovasz_last: the last index with a nonzero weight; listed steps at or after it, or beyond
    the drawn K, add nothing). The teacher y_last is that step's logits of this same unroll, detached. Not
    times w_i (part "self_distill"); scaled by 1 - alpha under progress; not in L_prog or the fixed-point
    step.

    Late fixed point (wave 5k): config["late_fixed_point"] = {"lam", "nmax"} draws n ~ U{0..nmax} from sig_gen
    (after the unroll's draws), runs n steps from initialize(f, y0) without gradient (fed as the unroll is,
    by `feedback`; no state_noise), then one step with gradient from that state fed the ground truth
    g = 4 * (2 * gt - 1) as the answer, and adds lam * losses.settle_loss(y_out, g, valid) (part
    "late_fixed_point"): zero when the step leaves the correct answer unchanged. Not times any w_i; scaled
    by 1 - alpha under progress, like fixed_point_w (which is the same probe at n = 0 with step_loss to GT).

    With progress on, total = (1 - alpha) * L_unroll + alpha * L_prog, where L_unroll includes the edge,
    skel-recall and fixed-point terms (so they are scaled by 1 - alpha) and L_prog is step_loss only
    (no edge / skel-recall term; controller ruling, Task 3 fix round 1). fit does not use this combined
    form: forward_backward backpropagates the two parts separately (same gradient, lower peak memory)."""
    if feedback not in FEEDBACK:
        raise ValueError(f"feedback must be one of {FEEDBACK}, got {feedback!r}")
    cfg = config or {}
    detach_y, subset = bool(cfg.get("detach_y", False)), cfg.get("answer_subset")
    prog = cfg.get("progress")
    noise, resid = cfg.get("state_noise"), cfg.get("resid_focus")
    late = cfg.get("late_fixed_point")
    if (subset is not None or prog is not None or noise is not None or late is not None) and sig_gen is None:
        raise ValueError("answer_subset / progress / state_noise / late_fixed_point draw from sig_gen; "
                         "unroll_loss got sig_gen=None")
    if prog is not None:  # unroll terms go to a local dict, scaled by (1 - alpha) at the end
        outer, parts = parts, ({} if parts is not None else None)
    edge_w, skel_w = float(cfg.get("edge_w", 0)), float(cfg.get("skel_recall_w", 0))
    cldice_from = int(cfg.get("cldice_from_step", 0))
    aux_cfg, hw = cfg.get("aux"), f.shape[-2:]
    neg, stay_w, interior = cfg.get("neg_topk"), float(cfg.get("stay_w", 0)), cfg.get("interior_w")
    tversky = cfg.get("tversky")
    cl_kw = {"cldice_per_image": True} if cfg.get("cldice_per_image", False) else {}
    ls = float(cfg.get("label_smoothing", 0.0))
    if ls:
        cl_kw["label_smoothing"] = ls
    lovasz_last, ceil = bool(cfg.get("lovasz_last", False)), cfg.get("logit_ceiling")
    last = max((i for i, w in enumerate(weights) if w), default=-1)
    sd = cfg.get("self_distill")
    students = {s - 1 for s in sd.get("steps", [1, 2]) if s - 1 < last} if sd is not None else set()
    outs = {}
    if aux_cfg is not None and aux is None:
        raise ValueError("config aux is set; unroll_loss got aux=None (needs (heads, targets))")
    state, y, total = model.initialize(f, y0), y0, 0.0
    if noise is not None:
        state = signals.noise_state(state, sig_gen, **noise)
    for i, w in enumerate(weights):
        y_in = y0 if feedback == "initial" else y
        if detach_y:
            y_in = y_in.detach()
        if subset is not None and i > 0:
            y_in = signals.answer_subset(y_in, y0, sig_gen, gt=gt, **subset)
        y_prev, (state, y) = y, model.step(f, state, y_in)
        if i in students:
            outs[i] = y
        if students and i == last:
            y_last = y
        if w:
            lw = loss_w if i >= cldice_from else (loss_w[0], loss_w[1], 0.0)
            if lovasz_last and i != last:
                lw = (lw[0], 0.0, lw[2])
            term = step_loss(y, gt, valid, iters, lw, **cl_kw)
            _add(parts, "step", w * term)
            if edge_w:
                e = edge_w * signals.edge_loss(y, gt, valid)
                _add(parts, "edge", w * e)
                term = term + e
            if skel_w:
                sk = skel_w * signals.skel_recall_loss(y, gt, valid, iters)
                _add(parts, "skel_recall", w * sk)
                term = term + sk
            if resid is not None and i > 0:
                err = (torch.sigmoid(y_prev.detach().float()) - gt).abs()
                rl = float(resid["lam"]) * masked_bce(y, gt, valid, weight=err)
                _add(parts, "resid_focus", w * rl)
                term = term + rl
            if aux_cfg is not None:
                a = aux_loss(aux[0], tokens_of(state)[:, :hw[0] * hw[1]], hw, aux[1], aux_cfg["orient_w"],
                             aux_cfg["conn_w"], aux_cfg.get("dir_w", 0))
                _add(parts, "aux", w * a)
                term = term + a
            if neg is not None:
                nl = float(neg["lam"]) * neg_topk_loss(y, gt, valid, float(neg.get("frac", 0.001)))
                _add(parts, "neg_topk", w * nl)
                term = term + nl
            if interior is not None:
                il = float(interior["lam"]) * interior_hole_loss(y, gt, valid, int(interior["r"]))
                _add(parts, "interior", w * il)
                term = term + il
            if tversky is not None:
                tl = float(tversky["w"]) * tversky_loss(y, gt, valid, float(tversky["alpha"]),
                                                        float(tversky["beta"]))
                _add(parts, "tversky", w * tl)
                term = term + tl
            if ceil is not None and i != last:
                cl = float(ceil["lam"]) * ceiling_loss(y, valid, float(ceil["c"]))
                _add(parts, "ceiling", w * cl)
                term = term + cl
            if stay_w:
                st = stay_w * stay_put_loss(y, y0, gt, valid)
                _add(parts, "stay", w * st)
                term = term + st
            total = total + w * term
    for i in sorted(students):
        dl = float(sd["lam"]) * distill_loss(outs[i], y_last, valid, float(sd.get("tau", 1.0)))
        _add(parts, "self_distill", dl)
        total = total + dl
    fp_w = float(cfg.get("fixed_point_w", 0))
    if fp_w:
        _, y_fp = model.step(f, model.initialize(f, y0), 4 * (2 * gt - 1))
        fp = fp_w * step_loss(y_fp, gt, valid, iters, loss_w, **cl_kw)
        _add(parts, "fixed_point", fp)
        total = total + fp
    if late is not None:
        n = int(torch.randint(0, int(late["nmax"]) + 1, (1,), generator=sig_gen))
        with torch.set_grad_enabled(torch.is_grad_enabled() and n == 0):  # n = 0: initialize keeps its graph
            state_n, y_n = model.initialize(f, y0), y0
            for _ in range(n):
                state_n, y_n = model.step(f, state_n, y0 if feedback == "initial" else y_n)
        g = 4 * (2 * gt - 1)
        _, y_late = model.step(f, state_n, g)
        lf = float(late["lam"]) * settle_loss(y_late, g, valid)
        _add(parts, "late_fixed_point", lf)
        total = total + lf
    if prog is not None:
        alpha = float(prog.get("alpha", 0.5))
        pp = {} if outer is not None else None
        lp = progress_loss(model, f, y0, gt, valid, iters, loss_w, int(prog.get("m", 6)), sig_gen, feedback,
                           prog.get("force"), noise, window=prog.get("window"), interior=interior, parts=pp,
                           tversky=tversky, **cl_kw)
        _merge(outer, parts, 1 - alpha)
        _merge(outer, pp, alpha)
        total = (1 - alpha) * total + alpha * lp
    return total


def _merge(parts, local, scale):
    if parts is not None:
        for name, v in local.items():
            parts[name] = parts.get(name, 0.0) + scale * v


def _add(parts, name, value):
    if parts is not None:
        parts[name] = parts.get(name, 0.0) + float(value.detach())


def progress_loss(model, f, y0, gt, valid, iters, loss_w, m, gen, feedback="previous", force=None,
                  state_noise=None, cldice_per_image=False, label_smoothing=0.0, window=None,
                  interior=None, parts=None, tversky=None):
    """Incremental-progress loss (Bansal et al. 2022, Alg. 1): n ~ U{0..m-1} steps without gradient
    from initialize, then k ~ U{1..min(m - n, window)} steps with gradient; step_loss on the last step only.
    window None (config progress without "window") = no cap, the draw before the window option; a window >= m
    makes the same draws. With a window, m can be large (long progress, wave 5k: m 16, window 4) while the
    graph holds at most `window` steps: truncated backprop through the last steps of a depth up to m.
    force = [n, k] skips the draw (smoke runs force the largest graph, [0, min(m, window)]). state_noise =
    {"p", "sigma"} noises the initial state from `gen` (after the n, k draws). cldice_per_image,
    label_smoothing: step_loss's options. interior = config["interior_w"] ({"lam", "r"}) adds
    lam * interior_hole_loss on that same last step (the returned loss includes it). `parts` (optional dict)
    gets the unscaled "progress" (step_loss alone) and, with interior, "interior_prog". tversky =
    config["tversky"] ({"w", "alpha", "beta"}) adds w * tversky_loss on that last step ("tversky_prog")."""
    cap = m if window is None else min(m, int(window))
    if force is not None:
        if (not isinstance(force, (list, tuple)) or len(force) != 2
                or not (0 <= int(force[0]) < m and 1 <= int(force[1]) <= min(m - int(force[0]), cap))):
            raise ValueError(f"progress force must be [n, k] with 0 <= n < m={m}, 1 <= k <= m - n and "
                             f"k <= window={window}; got {force!r}")
        n, k = int(force[0]), int(force[1])
    else:
        n = int(torch.randint(0, m, (1,), generator=gen))
        k = int(torch.randint(1, min(m - n, cap) + 1, (1,), generator=gen))
    with torch.set_grad_enabled(torch.is_grad_enabled() and n == 0):
        state, y = model.initialize(f, y0), y0
        if state_noise is not None:
            state = signals.noise_state(state, gen, **state_noise)
        for _ in range(n):
            state, y = model.step(f, state, y0 if feedback == "initial" else y)
    for _ in range(k):
        state, y = model.step(f, state, y0 if feedback == "initial" else y)
    kw = {"cldice_per_image": True} if cldice_per_image else {}
    if label_smoothing:
        kw["label_smoothing"] = label_smoothing
    loss = step_loss(y, gt, valid, iters, loss_w, **kw)
    _add(parts, "progress", loss)
    if interior is not None:
        il = float(interior["lam"]) * interior_hole_loss(y, gt, valid, int(interior["r"]))
        _add(parts, "interior_prog", il)
        loss = loss + il
    if tversky is not None:
        tl = float(tversky["w"]) * tversky_loss(y, gt, valid, float(tversky["alpha"]), float(tversky["beta"]))
        _add(parts, "tversky_prog", tl)
        loss = loss + tl
    return loss


def forward_backward(model, f, lab, fold, fold_heads, config, gen, sig_gen, feedback="previous", parts=None,
                     aux=None, rgb=None, y0_stats=None):
    """One loader batch: input signals, y0, loss and backward (in grad_accum micro-batches).
    Returns (detached loss, K). Order: grid_flip -> feat_mask -> oof_y0 -> y0_noise -> pick_weights.
    `aux` = (AuxHeads, targets) when config["aux"] is set; a grid_flip recomputes the targets (CPU) from the
    flipped labels.

    With progress or grad_accum > 1, each micro-batch backpropagates (1 - alpha) * L_unroll / ga before the
    progress graph is built, then alpha * L_prog / ga: the gradient of the combined loss by linearity, with
    only one graph alive at a time. Under grad_accum the batch-level normalisation of BCE / clDice makes the
    loss value differ from the full-batch loss (not the same gradient as ga = 1).

    `rgb` [B, 3, H, W] (config v2 rgb_readout; required then, refused otherwise) gets the grid_flip element of
    f and lab; after y0 (H0 reads the encoder features only) the model input becomes with_rgb(f, rgb).

    `y0_stats` (optional dict) gets device-tensor counts added after y0_noise: "tiles", "y0_empty" (no y0
    logit > 0 anywhere on the tile, i.e. an empty first-guess mask at threshold 0.5) and "y0_empty_road" (of
    those, tiles with a GT road pixel). No draw, no effect on the loss."""
    check_signals(config)
    if (rgb is not None) != needs_rgb(config):
        raise ValueError(f"forward_backward got rgb={'a tensor' if rgb is not None else None} but config v2 "
                         f"rgb_readout is {needs_rgb(config)}: the model input must match the option")
    gf = config.get("grid_flip")
    if gf is not None and float(torch.rand(1, generator=sig_gen)) < float(gf.get("p", 0.5)):
        ids = GRID_GROUPS[gf.get("group", "flip")]
        t = int(torch.randint(1, len(ids), (1,), generator=sig_gen))  # ids[1:], identity excluded
        f, lab = signals.dihedral(f, t), signals.dihedral(lab, t)
        if rgb is not None:
            rgb = signals.dihedral(rgb, t)
        if aux is not None:
            aux = (aux[0], {k: v.to(lab.device) for k, v in
                            batch_targets(lab, direction=bool(config["aux"].get("dir_w", 0))).items()})
    if config.get("feat_mask") is not None:
        f = signals.mask_tokens(f, sig_gen, **config["feat_mask"])
    y0 = oof_y0(fold_heads, f, fold, lab.shape[-2:])
    if rgb is not None:
        f = with_rgb(f, rgb)
    gt, valid = targets(lab)
    if config.get("y0_noise") is not None:
        y0 = signals.corrupt_y0(y0, gt, sig_gen, **config["y0_noise"])
    if y0_stats is not None:
        empty = ~(y0 > 0).flatten(1).any(1)
        for name, n in (("tiles", empty.numel()), ("y0_empty", empty.sum()),
                        ("y0_empty_road", (empty & (gt > 0.5).flatten(1).any(1)).sum())):
            y0_stats[name] = y0_stats.get(name, 0) + n
    weights = pick_weights(gen, config, sig_gen)
    if config.get("placebo_draw", False):
        torch.rand(1, generator=gen)  # placebo: shifts the main stream (K draws, next epoch's order)
    ga = int(config.get("grad_accum", 1))
    prog = config.get("progress")
    if ga == 1 and prog is None:  # the v1 path, unchanged
        loss = unroll_loss(model, f, y0, gt, valid, weights, config["cldice_iters"], config["loss_weights"],
                           feedback, config, sig_gen, parts, aux)
        loss.backward()
        return loss.detach(), len(weights)
    if ga < 1 or f.shape[0] % ga:
        raise ValueError(f"grad_accum={ga} must be >= 1 and divide the batch size {f.shape[0]}")
    alpha = float(prog.get("alpha", 0.5)) if prog is not None else 0.0
    cfg_unroll = {k: v for k, v in config.items() if k != "progress"}
    iters, loss_w, total = config["cldice_iters"], config["loss_weights"], 0.0
    for c in range(ga):
        sl = slice(c * f.shape[0] // ga, (c + 1) * f.shape[0] // ga)
        local = {} if parts is not None else None
        pp = {} if parts is not None else None
        aux_mb = None if aux is None else (aux[0], {k: v[sl] for k, v in aux[1].items()})
        lu = unroll_loss(model, f[sl], y0[sl], gt[sl], valid[sl], weights, iters, loss_w, feedback,
                         cfg_unroll, sig_gen, local, aux_mb) * ((1 - alpha) / ga)
        lu.backward()  # frees the unroll graph before the progress graph exists
        _merge(parts, local or {}, (1 - alpha) / ga)
        total = total + lu.detach()
        if prog is not None:
            lp = progress_loss(model, f[sl], y0[sl], gt[sl], valid[sl], iters, loss_w, int(prog.get("m", 6)),
                               sig_gen, feedback, prog.get("force"), config.get("state_noise"),
                               bool(config.get("cldice_per_image", False)),
                               float(config.get("label_smoothing", 0.0)), prog.get("window"),
                               config.get("interior_w"), pp, config.get("tversky")) * (alpha / ga)
            lp.backward()
            _merge(parts, pp or {}, alpha / ga)
            total = total + lp.detach()
    return total, len(weights)


def sam_backward(params, rho, adaptive, first, second, gens):
    """Sharpness-aware gradient (SAM, Foret et al. 2021; ASAM, Kwon et al. 2021 when `adaptive`).

    first(): the batch's forward/backward at the weights w (forward_backward, every grad_accum micro-batch, so
    p.grad is the step's accumulated gradient g); its return value is returned (the loss at w, what fit logs).
    Then each of `params` with a grad moves to w + e, e = rho * g / ||g|| (adaptive: e = rho * w^2 * g /
    || |w| * g ||, norms over all those params together), its grad is cleared, every generator in `gens` is
    set back to its state before first() and second() runs the same forward/backward at w + e: the same
    batch and the same draws (y0 noise, K, progress n/k, grid flip ...). RuntimeError if second() leaves a
    generator in another state than first() did (it drew differently). The params are then copied back from
    a saved copy (exactly w) and keep the gradient at w + e for the optimizer step (clip it first, as usual).
    A non-finite ||g|| skips the ascent and second(): the step then uses g, as without SAM."""
    before = [g.get_state() for g in gens]
    out = first()
    params = [p for p in params if p.grad is not None]
    with torch.no_grad():
        scaled = [p.grad * p.abs() if adaptive else p.grad for p in params]
        norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x) for x in scaled]))
        if not torch.isfinite(norm):
            return out
        saved = [p.detach().clone() for p in params]
        for p, x in zip(params, scaled, strict=True):
            p.add_(x * p.abs() if adaptive else x, alpha=rho / (float(norm) + 1e-12))
    after = [g.get_state() for g in gens]
    for p in params:
        p.grad = None
    for g, st in zip(gens, before, strict=True):
        g.set_state(st)
    second()
    if any(not torch.equal(g.get_state(), st) for g, st in zip(gens, after, strict=True)):
        raise RuntimeError("SAM second pass left a generator in another state than the first pass: the two "
                           "passes did not make the same draws")
    with torch.no_grad():
        for p, w in zip(params, saved, strict=True):
            p.copy_(w)
    return out


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self):
        return self.shadow


def _atomic(path, write):
    tmp = Path(str(path) + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _save_weights(path, sd, metadata=None):
    _atomic(path, lambda t: save_file({k: v.contiguous().cpu() for k, v in sd.items()}, str(t),
                                      metadata=metadata))


EPOCH_LOG, BEST_FILE = "epoch_log.json", "refiner_ema_best.safetensors"


def decay_split(named_params):
    """(decay, no_decay) parameter lists: no decay for ndim < 2 (biases, LayerNorm) and for token / embedding
    tables (a leaf name with `global_tokens`, `embed` or `pos`); frozen parameters are dropped."""
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        special = "global_tokens" in leaf or "embed" in leaf or "pos" in leaf
        (no_decay if p.ndim < 2 or special else decay).append(p)
    return decay, no_decay


def lr_factor(s, warmup_steps, total_steps, end_step, cooldown_steps=0):
    """LR multiplier at step s: warmup x cosine over total_steps; with cooldown_steps > 0 a linear ramp from
    the cosine value at end_step - cooldown_steps down to 0 at end_step."""
    def base(t):
        return min(1.0, (t + 1) / warmup_steps) * 0.5 * (1 + math.cos(math.pi * min(1.0, t / total_steps)))
    if cooldown_steps > 0 and s >= end_step - cooldown_steps:
        start = end_step - cooldown_steps
        return base(start) * max(0.0, (end_step - s) / cooldown_steps)
    return base(s)


def best_entry(epoch_log):
    """The epoch_log entry with the highest dev A_K4 (the earliest on a tie), None for an empty log."""
    return max(epoch_log, key=lambda e: e["a_k4"], default=None)


def _checkpoint(run_dir, model, ema, opt, sched, gen, log, step, epoch, sig_gen, aux_heads=None,
                epoch_log=None):
    for name, sd in (("refiner_ema", ema.state_dict()), ("last", model.state_dict())):
        _save_weights(run_dir / f"{name}.safetensors", sd)
    _atomic(run_dir / "loss_log.json", lambda t: t.write_text(json.dumps(log) + "\n"))
    if epoch_log is not None:
        _atomic(run_dir / EPOCH_LOG, lambda t: t.write_text(json.dumps(epoch_log, indent=1) + "\n"))
    state = {"step": step, "epoch": epoch, "model": model.state_dict(), "ema": ema.state_dict(),
             "opt": opt.state_dict(), "sched": sched.state_dict(), "gen": gen.get_state(),
             "sig_gen": sig_gen.get_state(), "torch_rng": torch.get_rng_state(), "log": log}
    if aux_heads is not None:  # training-only heads: resume.pt only, never a model checkpoint
        state["aux_heads"] = aux_heads.state_dict()
    if epoch_log is not None:
        state["epoch_log"] = epoch_log
    _atomic(run_dir / "resume.pt", lambda t: torch.save(state, t))


def frozen_encode(device):
    """Callable rgb [B, 3, H, W] on `device` -> features: the active frozen encoder (eval mode, no grad
    params) with the cache's normalisation (active_encoder.encode). Reads roadseg.encoder_select, not
    roadseg.active_encoder directly, so a side-track job's ROADSEG_ENCODER_MODULE redirect (T8) is
    honoured here too -- this is the only enrichment-relevant encode path, and enrich re-encodes raw
    pixels on the fly, so it must use whichever encoder the rest of the job is using."""
    from roadseg.encoder_select import active_encoder as ae  # reads $TEAM/weights; only enrich runs need it
    enc = ae.load_encoder(device)
    return lambda rgb: ae.encode(enc, rgb)


def fit(config, train_set, fold_heads, device, run_dir, build, max_steps=None, resume=False, encode=None,
        val=None):
    """config["enrich"] set: the loader yields augmented RGB tiles (TileSet.enrich) and each batch is encoded
    on `device` under no_grad by `encode` (default frozen_encode(device)) before forward_backward.

    config["val_every"] = n (needs `val`, a callable EMA state dict -> {"val_loss", "a_k4", ...}, see
    roadseg.devval.DevValidator): after every n-th epoch and after the last, append {epoch, step, train_loss
    (mean over that epoch's steps), val_loss, a_k4, any other a_k4_* the validator returns (per domain),
    val_sec (validation wall time)} to epoch_log.json (also kept in resume.pt, so a resume
    continues it) and overwrite refiner_ema_best.safetensors (metadata "epoch") when a_k4 beats every earlier
    entry. The cosine schedule is one curve over all epochs: an early best epoch is not a shorter run.

    config["stop_epoch"] = s: the schedule still spans config["epochs"] (or max_steps), training ends after
    s epochs (s * steps per epoch, capped by max_steps); refiner_ema.safetensors is then the epoch-s EMA, and
    epoch s is validated when val_every is set. A resume continues to the same stop.
    That checkpoint is selected on dev, so its dev score is optimistic; it is for choosing the epoch count.

    config["empty_sampler"] / config["blank"] (roadseg/blank.py; need a dataset with `tiles`, TileSet): the
    per-tile road counts are read once from the masks (blank.road_blocks); empty_sampler then orders the
    loader (blank.EmptySampler), blank sets TileSet.blank (donors: the dataset's own tiles, same fold). Every
    epoch prints EMPTY_SHARE: items trained on, those without a GT road pixel and their share, and with blank
    the item count per mosaic kind (blank.KINDS).

    config["sam"] = {"rho", optional "adaptive"} (default off): each optimizer step is sam_backward over the
    optimised params (refiner + aux heads; the frozen encoder and H0 heads are not among them). One ascent per
    optimizer step from the gradient accumulated over all grad_accum micro-batches; the second pass makes the
    first pass's draws; the gradient at w + e is then clipped, stepped and the EMA updated once, as without
    SAM. The logged loss, step-0 shares and Y0_EMPTY counts are the first pass's (at w). fit has no AMP."""
    run_dir = Path(run_dir)
    feedback = config.get("feedback", "previous")
    if feedback not in FEEDBACK:
        raise ValueError(f"config feedback must be one of {FEEDBACK}, got {feedback!r}")
    check_signals(config)
    torch.manual_seed(config["seed"])
    gen = torch.Generator().manual_seed(config["seed"])
    sig_gen = torch.Generator().manual_seed(config["seed"] + SIG_SEED_OFFSET)  # training signals only
    model = build().to(device).train()
    ema = EMA(model, config["ema_decay"])
    wd_ex = bool(config.get("wd_exclude", False))
    if wd_ex:  # w6: biases, LayerNorm and global tokens are not decayed
        dec, nodec = decay_split(model.named_parameters())
        opt = torch.optim.AdamW([{"params": dec}, {"params": nodec, "weight_decay": 0.0}], lr=config["lr"],
                                weight_decay=config["weight_decay"])
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    heads, clip_params = None, model.parameters
    if config.get("aux") is not None:  # second param group of the same AdamW (same lr, schedule, decay)
        heads = AuxHeads(model.d, conn=float(config["aux"]["conn_w"]) > 0,
                         direction=float(config["aux"].get("dir_w", 0)) > 0).to(device).train()
        if wd_ex:
            hdec, hnodec = decay_split(heads.named_parameters())
            opt.add_param_group({"params": hdec})
            opt.add_param_group({"params": hnodec, "weight_decay": 0.0})
        else:
            opt.add_param_group({"params": list(heads.parameters())})
        clip_params = lambda: [*model.parameters(), *heads.parameters()]  # noqa: E731
        if hasattr(train_set, "aux"):
            train_set.aux = True
            train_set.aux_dir = float(config["aux"].get("dir_w", 0)) > 0
    require_aug_caches(config, train_set)
    if config.get("flip_cache") is not None and hasattr(train_set, "flip_p"):
        train_set.flip_p = float(config["flip_cache"]["p"])
    if config.get("rot_cache") is not None and hasattr(train_set, "rot_p"):
        train_set.rot_p = float(config["rot_cache"]["p"])
    if config.get("enrich") is not None:
        if not hasattr(train_set, "enrich"):
            raise ValueError("config enrich needs a dataset with an `enrich` attribute (TileSet) that yields "
                             "augmented RGB tiles")
        train_set.enrich = dict(config["enrich"])
        if config.get("copies") is not None:  # set before the loader exists: it changes len(train_set)
            train_set.copies = dict(config["copies"])
        encode = encode or frozen_encode(device)
    elif encode is not None:
        raise ValueError("fit got an encoder but config enrich is unset: the dataset yields cached features")
    grid_copies = config.get("copies") is not None and enrich.has_grid_mirror(config["copies"])
    if needs_rgb(config) and config.get("enrich") is None:
        if not hasattr(train_set, "rgb"):
            raise ValueError("config v2 rgb_readout needs a dataset with an `rgb` attribute (TileSet) that "
                             "yields the RGB tile")
        train_set.rgb = True
    sampler = None
    if config.get("empty_sampler") is not None or config.get("blank") is not None:
        if not getattr(train_set, "tiles", None):
            raise ValueError("config empty_sampler / blank need a dataset with `tiles` (TileSet): the "
                             "per-tile road counts are read from their masks")
        blocks = blank.road_blocks(train_set.tiles)
        if config.get("blank") is not None:
            train_set.blank = blank.Mosaic(config["blank"], blocks,
                                           [data.fold_of(t, train_set.fold_scheme) for t in train_set.tiles])
        if config.get("empty_sampler") is not None:
            sampler = blank.EmptySampler(train_set, blank.gt_empty(blocks), config["empty_sampler"]["share"],
                                         config["seed"], gen)
    loader = torch.utils.data.DataLoader(train_set, batch_size=config["batch_size"], shuffle=sampler is None,
                                         sampler=sampler, num_workers=loader_workers(), drop_last=True,
                                         generator=gen)
    if len(loader) == 0:
        raise ValueError(f"No full batch: {len(train_set)} tiles < batch_size={config['batch_size']} "
                         "with drop_last=True")
    total_steps = max_steps or config["epochs"] * len(loader)  # the LR schedule's length
    end_step = total_steps if config.get("stop_epoch") is None else min(total_steps,
                                                                        config["stop_epoch"] * len(loader))
    cool = config.get("cooldown_epochs")
    if cool is not None and (not isinstance(cool, int) or isinstance(cool, bool) or cool < 1):
        raise ValueError(f"config cooldown_epochs must be a positive integer, got {cool!r}")
    cool_steps = (cool or 0) * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_factor(s, config["warmup_steps"], total_steps, end_step, cool_steps))
    every = config.get("val_every")
    if every is not None and (not isinstance(every, int) or isinstance(every, bool) or every < 1):
        raise ValueError(f"config val_every must be a positive integer number of epochs, got {every!r}")
    if (every is not None) != (val is not None):
        raise ValueError(f"config val_every is {every!r} but val is {'set' if val else 'None'}: "
                         "validation needs both the option and a validator")
    log, step, epoch_log = [], 0, []
    if resume and (run_dir / "resume.pt").exists():
        st = torch.load(run_dir / "resume.pt", map_location="cpu", weights_only=False)
        if (heads is not None) != ("aux_heads" in st):
            raise ValueError(f"cannot resume {run_dir}: config aux is {'set' if heads else 'unset'} but "
                             f"resume.pt {'has' if 'aux_heads' in st else 'lacks'} aux heads")
        model.load_state_dict(st["model"])
        ema.shadow = {k: v.to(device) for k, v in st["ema"].items()}
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        gen.set_state(st["gen"])
        if "sig_gen" in st:  # resume.pt written before the v2 screen has none (no signal drew from it)
            sig_gen.set_state(st["sig_gen"])
        torch.set_rng_state(st["torch_rng"])
        if heads is not None:
            heads.load_state_dict(st["aux_heads"])
        log, step, train_set.epoch = st["log"], st["step"], st["epoch"]
        epoch_log = st.get("epoch_log", [])
    t0 = time.time()
    while step < end_step:
        loss, ep_loss, ep_steps, y0_stats = None, 0.0, 0, {}
        n_items, n_empty_gt, kinds = 0, 0, torch.zeros(len(blank.KINDS), dtype=torch.long)
        for f, lab, fold, *rest in loader:
            f, lab = f.to(device).float(), lab.to(device)
            n_items += lab.shape[0]
            n_empty_gt = n_empty_gt + (~(lab == blank.ROAD).flatten(1).any(1)).sum()  # device sum, no sync
            if config.get("blank") is not None:  # TileSet's last element with blank: the item kind code
                kinds += torch.bincount(torch.as_tensor(rest.pop()), minlength=len(blank.KINDS))
            rgb = rest.pop().to(device).float() if needs_rgb(config) and encode is None else None
            if encode is not None:  # enrich: f is the augmented RGB batch
                rgb = f if needs_rgb(config) else None
                with torch.no_grad():
                    f = encode(f).float()
                if grid_copies:  # TileSet's last element: each sample's t (labels already moved)
                    ts = rest.pop()
                    f = dihedral_each(f, ts)
                    rgb = None if rgb is None else dihedral_each(rgb, ts)
            aux = None
            if heads is not None:
                if not rest:
                    raise ValueError("config aux is set but the dataset returns no aux targets "
                                     "(TileSet(aux=True) returns them)")
                aux = (heads, {k: v.to(device) for k, v in rest[0].items()})
            opt.zero_grad()
            parts = {} if step == 0 else None
            sam = config.get("sam")
            if sam is None:
                loss, k = forward_backward(model, f, lab, fold, fold_heads, config, gen, sig_gen, feedback,
                                           parts, aux, rgb, y0_stats=y0_stats)
            else:  # the second pass (at w + e) logs nothing: parts and y0_stats come from the first
                fb = partial(forward_backward, model, f, lab, fold, fold_heads, config, gen, sig_gen,
                             feedback)
                loss, k = sam_backward(clip_params(), float(sam["rho"]), bool(sam.get("adaptive", False)),
                                       partial(fb, parts, aux, rgb, y0_stats=y0_stats),
                                       partial(fb, None, aux, rgb), (gen, sig_gen))
            gnorm = torch.nn.utils.clip_grad_norm_(clip_params(), config["grad_clip"])  # pre-clip norm
            opt.step()
            sched.step()
            ema.update(model)
            if step % 50 == 0:
                entry = {"step": step, "k": k, "loss": loss.item()}
                if config.get("log_gnorm"):  # tests/test_train.py pins the log without this field
                    entry["gnorm"] = float(gnorm)
                if parts and set(parts) - {"step"}:  # share of each added term at step 0 (amendment D7)
                    entry["shares"] = {n: v / max(abs(loss.item()), 1e-12) for n, v in parts.items()}
                log.append(entry)
            step += 1
            if every is not None:  # a device tensor sum: no host sync per step
                ep_loss, ep_steps = ep_loss + loss, ep_steps + 1
            if step >= end_step:
                break
        train_set.epoch += 1
        if y0_stats:  # once per epoch, one host sync: the training share P(GT road | empty first guess)
            n_empty, n_road = int(y0_stats["y0_empty"]), int(y0_stats["y0_empty_road"])
            print(f"Y0_EMPTY epoch={train_set.epoch} tiles={int(y0_stats['tiles'])} y0_empty={n_empty} "
                  f"y0_empty_gt_road={n_road} p_road_given_empty="
                  f"{n_road / n_empty if n_empty else float('nan'):.4f}", flush=True)
        if n_items:  # the realised share of items without GT road (empty_sampler / blank move it)
            by_kind = (" " + " ".join(f"{k}={int(n)}" for k, n in zip(blank.KINDS, kinds, strict=True))
                       if config.get("blank") is not None else "")
            print(f"EMPTY_SHARE epoch={train_set.epoch} items={n_items} gt_empty={int(n_empty_gt)} "
                  f"share={int(n_empty_gt) / n_items:.4f}{by_kind}", flush=True)
        if every is not None and (train_set.epoch % every == 0 or step >= end_step):
            t_val = time.time()
            res = val(ema.state_dict())
            prev = best_entry(epoch_log)
            epoch_log.append({"epoch": train_set.epoch, "step": step, "train_loss": float(ep_loss) / ep_steps,
                              "val_loss": float(res["val_loss"]), "a_k4": float(res["a_k4"]),
                              **{k: v for k, v in res.items() if k.startswith("a_k4_")},
                              "val_sec": time.time() - t_val})
            if prev is None or epoch_log[-1]["a_k4"] > prev["a_k4"]:
                _save_weights(run_dir / BEST_FILE, ema.state_dict(), {"epoch": str(train_set.epoch)})
            print(f"VAL epoch={train_set.epoch} val_loss={res['val_loss']:.4f} a_k4={res['a_k4']:.4f} "
                  f"best_epoch={best_entry(epoch_log)['epoch']} val_sec={epoch_log[-1]['val_sec']:.0f}",
                  flush=True)
        _checkpoint(run_dir, model, ema, opt, sched, gen, log, step, train_set.epoch, sig_gen, heads,
                    epoch_log if every is not None else None)
        print(f"TRAIN_PROGRESS epoch={train_set.epoch} step={step}/{end_step} "
              f"loss={loss.item() if loss is not None else float('nan'):.4f} sec={time.time() - t0:.0f}",
              flush=True)
    if epoch_log:
        with safe_open(str(run_dir / BEST_FILE), "pt") as fh:
            have = int(fh.metadata()["epoch"])
        if have != best_entry(epoch_log)["epoch"]:
            raise RuntimeError(f"{BEST_FILE} holds epoch {have} but {EPOCH_LOG} says the best epoch is "
                               f"{best_entry(epoch_log)['epoch']} (a crash between the two writes?)")
    return ema
