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
