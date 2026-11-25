"""W3 encoder A/B arm registry (spec `specs/2026-10-31-data-h0-encoder-design.md` W3): the four candidate
first-guess encoders, as data -- no model name or channel count appears as a literal
(`tests/test_active_encoder.py` hardcode scan); E-ctl reads today's active encoder from
`roadseg.active_encoder` instead of repeating its name.

This registry does NOT touch `roadseg/active_encoder.py`'s module-level constants: KL-011/KL-037 and the task
brief are explicit that the encoder switch is not global during W3 (other jobs' caches key off the current
active encoder). Each arm here is an independent (vit_name, img_size, weights, mode) tuple consumed by
`scripts/train_h0_shard.py`, which builds its own encoder per job.

E-v3L (DINOv3-L/16, web weights) was added after E-ctl/E-ml/E-v3 were already decided (D035): fetched via
`scripts/fetch_encoder.py` with the large ViT name at img-size 1024, named dir `dinov3_l16_1024`, web
weights (`.lvd1689m`), not the satellite checkpoint (`.sat493m`) the spec's literature review says not to
start from. Same 64x64 grid; wider channel count than the other arms -- each arm trains its own H0 head
from scratch, so the channel count does not need to match across arms.
"""
import json
from pathlib import Path

from roadseg import active_encoder as ae
from roadseg import paths

# Team-readable (24 Nov: these used to point at a personal directory, so any other account hit
# PermissionError on plain import-triggered access -- same fix as roadseg/encoders/side_v3l.py's
# WEIGHTS_DIR, same day).
DINOV3_B16_DIR = paths.TEAM / "weights" / "dinov3_b16_1024"
DINOV3_L16_DIR = paths.TEAM / "weights" / "dinov3_l16_1024"


class Arm:
    def __init__(self, name, vit_name, img_size, weights, mode, n_layers=1, note=""):
        self.name, self.vit_name, self.img_size = name, vit_name, img_size
        self.weights, self.mode, self.n_layers, self.note = Path(weights), mode, n_layers, note


def _from_source_json(name, weights_dir, note):
    src = json.loads((weights_dir / "source.json").read_text())
    return Arm(name, src["vit_name"], src["img_size"], weights_dir / "encoder.safetensors", "last", note=note)


def _dinov3_b16():
    return _from_source_json("v3", DINOV3_B16_DIR,
                             note="DINOv3-B/16, web weights (Meta 'other' licence -- disclose in the "
                                  "report); licence/Q3 not yet cleared for shipping, measurement only")


def _dinov3_l16():
    return _from_source_json("v3l", DINOV3_L16_DIR,
                             note="DINOv3-L/16, web weights (.lvd1689m, not .sat493m -- the spec's "
                                  "literature review prefers web over satellite for this task); Meta "
                                  "'other' licence; licence/Q3 not yet cleared for shipping")


class _LazyArms(dict):
    """A dict whose v3/v3l values are zero-arg builders until first accessed (then cached in place).
    Importing this module must never touch rrquiroz's personal weights dir (job 8543481: another
    account's PermissionError on import stopped the whole suite, not just the arms that need it)."""

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if callable(value):
            value = value()
            dict.__setitem__(self, key, value)
        return value


ARMS = _LazyArms({
    "ctl": Arm("ctl", ae.VIT_NAME, ae.IMG_SIZE, ae.ENCODER_FILE, "last",
              note="today's features, the control"),
    "ml": Arm("ml", ae.VIT_NAME, ae.IMG_SIZE, ae.ENCODER_FILE, "multilayer", n_layers=4,
             note="same weights as ctl, last 4 layers concatenated (not projected -- see "
                  "roadseg.encoders.common.encode_multilayer)"),
    "v3": _dinov3_b16,
    "v3l": _dinov3_l16,
})
