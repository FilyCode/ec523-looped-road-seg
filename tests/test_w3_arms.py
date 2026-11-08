from scripts import w3_arms


def test_arms_cover_ctl_ml_v3():
    assert set(w3_arms.ARMS) == {"ctl", "ml", "v3"}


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
    v3 = w3_arms.ARMS["v3"]
    assert v3.img_size == 1024 and v3.mode == "last"
    assert "dinov3" in v3.vit_name
    assert v3.weights.is_file()
