import re
from pathlib import Path

from roadseg import active_encoder as ae
from roadseg.encoders import dinov2

REPO = Path(__file__).resolve().parents[1]
HARDCODED = re.compile(r"\b768\b|dinov2_b14|encoder_dinov2|baseline_dinov2|vit_base_patch14")


def test_constants_match_the_model():
    vit = dinov2.build_vit(ae.VIT_NAME, ae.IMG_SIZE)          # random init, CPU, ~2 s
    assert vit.embed_dim == ae.CHANNELS
    assert ae.IMG_SIZE // 14 == ae.GRID == 1024 // 16
    for f in (ae.ENCODER_FILE, ae.BASELINE_FILE, ae.h0_file("fold0")):
        assert f.parent == ae.WEIGHTS_DIR and ae.NAME in f.parts


def offenders(paths):
    return [str(p) for p in paths if HARDCODED.search(p.read_text())]


def test_scripts_do_not_hardcode_the_encoder(tmp_path):
    bad = tmp_path / "bad.py"
    bad.write_text("feats = torch.empty(n, 768, 64, 64)\n")
    assert offenders([bad]) == [str(bad)]                     # the check can fail
    files = sorted((REPO / "scripts").glob("*.py")) + sorted((REPO / "roadseg").glob("train*.py"))
    assert offenders(files) == []
