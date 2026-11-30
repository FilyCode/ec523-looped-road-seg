import json

from PIL import Image

from scripts import method_diagram  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

CONFIG = method_diagram.REPO / "configs" / "refiner_v1.json"


def test_labels_contain_config_values():
    cfg = json.loads(CONFIG.read_text())
    text = "\n".join(method_diagram.labels(cfg).values())
    m = cfg["model"]
    for token in (f"d={m['d']}", f"{m['depth']} blocks", f"{m['heads']} heads", f"window {m['window']}",
                  f"{m['n_global']} global tokens", f"p(K=6)={cfg['p_k6']}"):
        assert token in text, token
    for w in cfg["step_weights"]:
        assert str(w) in text


def test_labels_follow_the_config_not_constants():
    cfg = json.loads(CONFIG.read_text())
    cfg["model"] = {**cfg["model"], "d": 96, "depth": 2, "heads": 3, "window": 4, "n_global": 2}
    cfg["step_weights"] = [0.25, 0.75]
    cfg["p_k6"] = 0.3
    text = "\n".join(method_diagram.labels(cfg).values())
    for token in ("d=96", "2 blocks", "3 heads", "window 4", "2 global tokens", "0.75", "p(K=6)=0.3"):
        assert token in text, token
    assert "d=192" not in text


def test_labels_read_code_constants():
    text = "\n".join(method_diagram.labels(json.loads(CONFIG.read_text())).values())
    assert "PixelUnshuffle(16)" in text and "Linear(256" in text and "PixelShuffle(16)" in text
    assert "tanh(y/4)" in text and "4 tanh(" in text


def test_main_writes_png_and_pdf(tmp_path):
    written = method_diagram.main(["--out-dir", str(tmp_path)])
    assert {p.name for p in written} == {"method_diagram.png", "method_diagram.pdf"}
    assert all(p.stat().st_size > 1000 for p in written)
    with Image.open(tmp_path / "method_diagram.png") as im:
        assert im.size[0] > im.size[1] > 400
    assert (tmp_path / "method_diagram.pdf").read_bytes().startswith(b"%PDF")


# --- final model (--model final) ---
import hashlib  # noqa: E402

import pytest  # noqa: E402

FINAL_RUN = method_diagram.FINAL_RUN
# sha256 of json.dumps(labels(refiner_v1.json, submission=...), sort_keys=True) from the script before --model
# final existed (the label dicts of the v1 and midway-submission figures must not change)
LEGACY_LABEL_SHA = {False: "d61f809025628fb47772455902d3cd980d21436b94d8fb51becd02804a377837",
                    True: "55281d11644e0a90a362da20d6f135826f434b101bcb82aa40f19a1200510b3b"}


def _final_cfg():
    return json.loads(FINAL_RUN.read_text())["config"]


@pytest.mark.parametrize("submission", [False, True])
def test_v1_and_submission_labels_are_unchanged(submission):
    lab = method_diagram.labels(json.loads(CONFIG.read_text()), submission=submission)
    digest = hashlib.sha256(json.dumps(lab, sort_keys=True).encode()).hexdigest()
    assert digest == LEGACY_LABEL_SHA[submission]


def test_final_labels_contain_config_and_code_values():
    cfg = _final_cfg()
    lab = method_diagram.final_labels(cfg)
    text = "\n".join(lab.values())
    for token in ("DINOv3-L/16", "1024 px, 64x64 grid", "timm/vit_large_patch16_dinov3.lvd1689m",
                  "revision 30c11095", "baseline_h0_cv5_v1_all", "3 blocks", "6 heads", "window 8",
                  "4 global tokens", "depthwise 7x7", "MixFFN", "d to 768", "4 tanh(delta/4)", "tanh(y/4)",
                  "Tversky(alpha 0.3, beta 0.7)", "2 interior-hole (r=2)", "weight 0.5", "prog16",
                  "up to 4 with gradient", "p(K=6)=0.1", "1.50 M parameters", "1024 channels"):
        assert token in text, token
    # docs/REPORT_FACTS.md 0.4: core parameters at 1024 feature channels
    assert lab["core_params"] == "1,503,186"


def test_final_labels_follow_the_config(tmp_path):
    cfg = _final_cfg()
    cfg["model"] = {**cfg["model"], "heads": 3, "depth": 2}
    cfg["tversky"] = {**cfg["tversky"], "alpha": 0.2, "beta": 0.8}
    cfg["progress"] = {**cfg["progress"], "m": 8}
    cfg["v2"] = {**cfg["v2"], "cap": 2.0}
    text = "\n".join(method_diagram.final_labels(cfg).values())
    for token in ("3 heads", "2 blocks", "Tversky(alpha 0.2, beta 0.8)", "prog8", "2 tanh(delta/2)"):
        assert token in text, token
    assert "6 heads" not in text and "3 blocks" not in text and "prog16" not in text


def test_final_labels_refuse_a_config_that_is_not_the_final_architecture():
    cfg = _final_cfg()
    cfg["v2"] = {**cfg["v2"], "rgb_readout": False}
    with pytest.raises(RuntimeError, match="lacks one"):
        method_diagram.final_labels(cfg)
    cfg = {**_final_cfg(), "variant": "looped"}
    with pytest.raises(RuntimeError, match="draws variant v2"):
        method_diagram.final_labels(cfg)


def test_main_final_writes_png_and_pdf(tmp_path):
    written = method_diagram.main(["--model", "final", "--out-dir", str(tmp_path)])
    assert {p.name for p in written} == {"method_diagram_final.png", "method_diagram_final.pdf"}
    assert all(p.stat().st_size > 1000 for p in written)
