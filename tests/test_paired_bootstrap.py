import json

import numpy as np
from PIL import Image

from scripts import paired_bootstrap  # noqa: E402  (tests/conftest.py puts REPO on sys.path)

N_TILES = 6


def perfect(lab):
    return (lab == 3).astype(np.float32)


def empty(lab):
    return np.zeros(lab.shape, np.float32)


def same(lab):
    return (lab == 3).astype(np.float32) * 0.9


def noisy(lab):
    return ((lab == 3) & (np.arange(lab.size).reshape(lab.shape) % 3 > 0)).astype(np.float32)


def make_eval_dir(tmp_path, probs_by_k):
    """Synthetic manifest + pred_k{K}/probabilities/<id>.npy; probs_by_k[k](labels) -> float32 map."""
    (tmp_path / "labels").mkdir()
    rows, labels_by_id = [], {}
    for i in range(N_TILES):
        mask = np.zeros((64, 64), dtype=bool)
        mask[20:30, 4:60] = True
        mask[4:60, 10 + 6 * i:20 + 6 * i] = True
        lab = np.where(mask, 3, 1).astype(np.uint8)
        Image.fromarray(lab).save(tmp_path / "labels" / f"t{i}.png")
        rows.append({"id": f"urban/t{i}", "image": str(tmp_path / f"t{i}.png"),
                     "label": str(tmp_path / "labels" / f"t{i}.png"), "domain": "urban",
                     "condition": "ordinary"})
        labels_by_id[f"urban/t{i}"] = lab
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows))
    ev = tmp_path / "eval"
    for k, fn in probs_by_k.items():
        for image_id, lab in labels_by_id.items():
            f = ev / f"pred_k{k}" / "probabilities" / f"{image_id}.npy"
            f.parent.mkdir(parents=True, exist_ok=True)
            np.save(f, fn(lab).astype(np.float32))
    return ev, manifest


def test_perfect_vs_empty_ci_above_zero(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: empty, 1: empty, 4: perfect})
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=200)
    for key in ("A4_minus_A0", "A4_minus_A1"):
        assert out[key]["ci95"][0] > 0, key
        assert out[key]["mean"] > 0
    assert "spatial correlation not modelled" in out["limitation"]


def test_identical_sets_exactly_zero(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: same, 1: same, 4: same})
    out = paired_bootstrap.bootstrap(ev, manifest, n_boot=200)
    for key in ("A4_minus_A0", "A4_minus_A1"):
        assert out[key]["ci95"] == [0.0, 0.0] and out[key]["mean"] == 0.0


def test_main_writes_json_and_is_seeded(tmp_path):
    ev, manifest = make_eval_dir(tmp_path, {0: noisy, 1: noisy, 4: perfect})
    paired_bootstrap.main(["--eval-dir", str(ev), "--manifest", str(manifest), "--n-boot", "100"])
    a = json.loads((ev / "bootstrap.json").read_text())
    b = paired_bootstrap.bootstrap(ev, manifest, n_boot=100)
    assert a["A4_minus_A0"] == b["A4_minus_A0"] and a["seed"] == 7 and a["n_tiles"] == N_TILES
