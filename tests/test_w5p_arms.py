"""Wave-5 prep arms (owner 2026-11-11, scripts/screen.py build_wave4): each equals the current recipe
w4_rgb_enrich_color plus exactly the intended keys."""
import pytest

from scripts import screen

BASE = "w4_rgb_enrich_color"
ARMS = {
    "w4_rgb_enrich_color_window4": ("addition", {"name", "model"}, {"model": {"window": 4}}),
    "w4_rgb_enrich_color_e30s15": ("diagnostic", {"name", "stop_epoch", "val_every"},
                                   {"stop_epoch": 15, "val_every": 1}),
    "w4_rgb_enrich_color_e30s22": ("diagnostic", {"name", "stop_epoch", "val_every"},
                                   {"stop_epoch": 22, "val_every": 1}),
}


def _differing(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


@pytest.mark.parametrize("arm", ARMS)
def test_arm_differs_from_the_recipe_only_in_the_intended_keys(arm):
    kind, differing, intended = ARMS[arm]
    cfg, base = screen.make_config(arm), screen.make_config(BASE)
    assert _differing(cfg, base) == differing, f"{arm} differs from {BASE} in other keys than {differing}"
    for key, want in intended.items():
        got = cfg[key] if key != "model" else {k: cfg[key][k] for k in want}
        assert got == want, f"{arm}: {key} is {got!r}, expected {want!r}"
    assert cfg["epochs"] == base["epochs"] == 30, f"{arm}: epochs changed from the 30-epoch recipe"
    assert screen.ALL_KINDS[arm] == kind, f"{arm} has kind {screen.ALL_KINDS[arm]!r}, expected {kind!r}"


def test_window4_changes_only_the_window_inside_model():
    cfg, base = screen.make_config("w4_rgb_enrich_color_window4"), screen.make_config(BASE)
    assert {k for k in cfg["model"] if cfg["model"][k] != base["model"][k]} == {"window"}, (
        "window4 arm changed other model keys than window")
    assert (base["model"]["window"], cfg["model"]["window"]) == (8, 4)

