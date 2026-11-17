import os

import pytest

from scripts import w3_arms


def _arm(name, weights_dir):
    """w3_arms.ARMS[name] for a DINOv3 arm, or a skip when its source.json is not readable: the weights
    live in rrquiroz's personal folder, which other accounts cannot read (the shipped encoder is DINOv2,
    roadseg/active_encoder.py; DINOv3 is Rocio's side track, KL-125). os.access, not Path.exists:
    exists() raises PermissionError on a folder the account cannot enter."""
    p = weights_dir / "source.json"
    if not os.access(p, os.R_OK):
        pytest.skip(f"DINOv3 arm {name!r} not readable from this account: {p}")
    return w3_arms.ARMS[name]


def test_arms_cover_ctl_ml_v3_v3l():
    assert set(w3_arms.ARMS) == {"ctl", "ml", "v3", "v3l"}


def test_ctl_reuses_the_active_encoder_not_a_literal():
    from roadseg import active_encoder as ae
    ctl = w3_arms.ARMS["ctl"]
    assert ctl.vit_name == ae.VIT_NAME and ctl.img_size == ae.IMG_SIZE and ctl.weights == ae.ENCODER_FILE
    assert ctl.mode == "last"


def test_ml_shares_ctl_weights_but_is_multilayer():
    ctl, ml = w3_arms.ARMS["ctl"], w3_arms.ARMS["ml"]
    assert ml.weights == ctl.weights and ml.vit_name == ctl.vit_name
    assert ml.mode == "multilayer" and ml.n_layers == 4


def test_v3_geometry_matches_the_fetched_source_json():
    v3 = _arm("v3", w3_arms.DINOV3_B16_DIR)
    assert v3.img_size == 1024 and v3.mode == "last"
    assert "dinov3" in v3.vit_name
    assert v3.weights.is_file()


def test_v3l_geometry_matches_the_fetched_source_json():
    v3l = _arm("v3l", w3_arms.DINOV3_L16_DIR)
    assert v3l.img_size == 1024 and v3l.mode == "last"
    assert "dinov3" in v3l.vit_name and "large" in v3l.vit_name
    assert v3l.weights.is_file()


def test_v3l_uses_web_weights_not_satellite():
    v3l_name = _arm("v3l", w3_arms.DINOV3_L16_DIR).vit_name
    assert "lvd1689m" in v3l_name and "sat493m" not in v3l_name
