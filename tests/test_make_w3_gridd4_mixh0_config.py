from roadseg import train
from scripts import make_w3_gridd4_mixh0_config as cfgmod
from scripts.screen import make_config


def test_build_only_changes_fold_heads_and_name():
    base = make_config(cfgmod.ARM)
    cfg = cfgmod.build()
    assert cfg["fold_heads"] == "mix_fold"
    assert cfg["name"] == "v2s_w3_gridd4_mixh0"
    diff_keys = {k for k in cfg if cfg.get(k) != base.get(k)}
    assert diff_keys == {"fold_heads", "name"}


def test_build_passes_check_signals():
    train.check_signals(cfgmod.build())  # raises on an unrecognized/bad signal combination


def test_build_still_has_the_gridd4_grid_flip():
    cfg = cfgmod.build()
    assert cfg["grid_flip"] == {"p": 0.5, "group": "d4"}
