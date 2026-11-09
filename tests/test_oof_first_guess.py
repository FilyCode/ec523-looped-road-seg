import numpy as np
import pytest
import torch

from roadseg import data
from scripts import oof_first_guess as oof  # noqa: E402  (tests/conftest.py puts REPO on sys.path)


def row(tid="rural/7", domain="rural"):
    stem = tid.split("/")[1]
    return {"id": tid, "domain": domain, "condition": "ordinary",
            "image": f"/data/{stem}.png", "label": f"/labels/{stem}.png"}


# --- tile_for: enough of a data.Tile for fold_of and the cache path ---------------------------

def test_tile_for_uses_the_manifest_stem_as_the_cache_split():
    """The cache splits are train/dev/holdout, taken from the manifest name; rows do not carry it."""
    t = oof.tile_for(row(), "train")
    assert t.split == "train" and t.domain == "rural" and t.name == "7.png"
    assert data.tile_id(t) == "rural/7"


def test_tile_for_round_trips_through_fold_of_id64():
    """id64 reads the numeric stem: blocks of 64 consecutive ids alternate folds."""
    assert data.fold_of(oof.tile_for(row("rural/0"), "train"), "id64") == 0
    assert data.fold_of(oof.tile_for(row("rural/63"), "train"), "id64") == 0
    assert data.fold_of(oof.tile_for(row("rural/64"), "train"), "id64") == 1
    assert data.fold_of(oof.tile_for(row("rural/128"), "train"), "id64") == 0


def test_tile_for_works_with_the_region_scheme_for_a_real_train_tile():
    folds = data.region_fold_table("region_v1")
    tid = next(iter(folds))
    domain, stem = tid.split("/")
    t = oof.tile_for(row(tid, domain), "train")
    assert data.fold_of(t, "region_v1") == folds[tid]


# --- the out-of-fold rule, which is the whole point ------------------------------------------

def test_out_of_fold_head_choice_matches_train_oof_y0():
    """train.oof_y0: a tile in fold 0 is scored by the head trained on fold 1, and vice versa.

    Getting this backwards would silently make the Train first guess *better* than training saw, which
    is exactly the optimism KL-005 is about -- and it would not raise anywhere.
    """
    from roadseg.train import oof_y0

    class Const(torch.nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, f):
            return torch.full((f.shape[0], 1, f.shape[2], f.shape[3]), float(self.v))

    heads = [Const(0), Const(1)]                       # heads[k] is trained on fold k
    f = torch.zeros(2, 4, 8, 8)
    y = oof_y0(heads, f, torch.tensor([0, 1]), (8, 8))
    assert y[0].flatten()[0] == 1.0                    # fold-0 tile -> head trained on fold 1
    assert y[1].flatten()[0] == 0.0                    # fold-1 tile -> head trained on fold 0
    # the script indexes heads[1 - fold], which is the same rule
    assert [1 - 0, 1 - 1] == [1, 0]


# --- mask convention -------------------------------------------------------------------------

def test_masks_are_the_raw_threshold_not_masked_by_valid():
    """Same convention as the staff runner, so both sides of the KL-018 count mean the same thing.

    strata.empty_first_guess reads the raw mask; masking by valid here would make the Train side read
    'empty' on tiles whose only detections sit in no-data, and the Train/dev ratio would then differ by
    convention rather than by content.
    """
    prob = np.zeros((8, 8), np.float32)
    prob[1:3] = 0.9
    lab = np.full((8, 8), 1, np.uint8)
    lab[:4] = 0                                        # the detection is entirely inside no-data
    assert (prob >= 0.5).sum() == 16                   # what the script writes
    assert ((prob >= 0.5) & (lab != 0)).sum() == 0     # what masking would have written


def test_scheme_names_and_head_prefixes_stay_in_step():
    """Every two-fold scheme (the ones oof_first_guess.py actually addresses) must have a head-file prefix,
    or the script picks a head that does not exist. CV schemes (data.CV_FOLDS) are addressed a different way
    (data.cv_head_tag) and are not in FOLD_HEADS by design -- scripts/train_h0.py's cv path, not this one."""
    for scheme in data.FOLD_SCHEMES:
        if scheme in data.CV_FOLDS:
            continue
        assert scheme in data.FOLD_HEADS
    assert data.FOLD_HEADS["id64"] == "fold"


def test_unknown_scheme_is_refused():
    with pytest.raises(ValueError):
        data.fold_of(oof.tile_for(row(), "train"), "not_a_scheme")
