from roadseg import train
from scripts import screen

BASE, NOFB = "w9_tversky_lr5e4_hole2", "w11_nofb_tversky_lr5e4_hole2"


def test_nofb_control_is_the_frozen_dev_recipe_with_initial_feedback_only():
    base, nofb = screen.make_config(BASE), screen.make_config(NOFB)
    assert nofb["feedback"] == "initial" and base.get("feedback", "previous") == "previous"
    assert "initial" in train.FEEDBACK
    drop = {"name", "feedback"}
    same = {k: v for k, v in base.items() if k not in drop}
    assert same == {k: v for k, v in nofb.items() if k not in drop}


def test_nofb_control_is_not_in_any_screen_wave():
    for w in (screen.WAVE2, screen.WAVE3, screen.WAVE4, screen.WAVE5):
        assert NOFB not in w
    assert NOFB not in screen._wave_arms(5)
