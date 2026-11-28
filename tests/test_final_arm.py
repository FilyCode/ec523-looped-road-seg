from scripts import screen

CV_ARM, FINAL_ARM = "w9_cv_prog16_lr5e4_hole2_tversky", "w10_final_tversky_e60s33"


def test_final_arm_is_the_cv_recipe_stopped_at_33_without_validation():
    cv, final = screen.make_config(CV_ARM), screen.make_config(FINAL_ARM)
    assert final["stop_epoch"] == 33 and final["epochs"] == 60 and cv["val_every"] == 1
    assert "val_every" not in final or not final["val_every"]
    drop = {"name", "val_every", "stop_epoch"}
    assert {k: v for k, v in cv.items() if k not in drop} == {k: v for k, v in final.items() if k not in drop}


def test_final_round_config_trains_on_every_fold():
    cfg = screen.make_cv_config(FINAL_ARM, "final")
    assert cfg["cv_round"] == "final" and cfg["fold_scheme"] == screen.CV_SCHEME
    assert cfg["tversky"] == screen.W9_TVERSKY and cfg["lr"] == 5e-4
