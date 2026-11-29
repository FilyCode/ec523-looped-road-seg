"""scripts/build_final_package.py and the package it builds (handin/final/), on a toy run: a tiny timm ViT
(test_vit, 64 px, 4x4 grid) stands in for the encoder, a small randomised refiner of the RGB recipe for the
checkpoint. The package's infer.py runs in a separate `python -I` process from a folder outside the repo."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import timm
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from submission.model import build_refiner

from roadseg.encoders import dinov2
from scripts import build_final_package as bfp

TOY_DOWNLOAD = {"test_vit": {"repo": "toy/test_vit", "file": "model.safetensors", "revision": "rev123",
                             "url": "https://example.invalid/toy/test_vit"}}
RECIPE = {"model": {"d": 32, "depth": 2, "heads": 2, "n_global": 1, "window": 2},
          "v2": {"ffn": "mixffn", "local": "dw7", "smooth": True, "rgb_readout": True}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def toy_run(root):
    """(run dir, encoder candidates) of a toy training run with an evaluated report.json."""
    torch.manual_seed(0)
    vit = timm.create_model("test_vit", pretrained=False, img_size=64)
    head = dinov2.H0Head(vit.embed_dim)
    base = root / "baseline.safetensors"
    tensors = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in head.state_dict().items()})
    save_file(tensors, str(base), metadata={"vit_name": "test_vit", "img_size": "64", "preprocess": "toy"})
    module = SimpleNamespace(__name__="toy_encoder", NAME="toy_vit64", VIT_NAME="test_vit", IMG_SIZE=64,
                             GRID=4, CHANNELS=vit.embed_dim, PREPROCESS="toy",
                             BASELINE_FILE=root / "absent.safetensors")
    refiner = build_refiner(vit.embed_dim, RECIPE)
    with torch.no_grad():
        for p in refiner.parameters():  # zero-init readouts would make every step a no-op
            p.normal_(0.0, 0.3)
    run = root / "run"
    (run / "eval_dev").mkdir(parents=True)
    state = {k: v.contiguous() for k, v in refiner.state_dict().items()}
    save_file(state, str(run / "refiner_ema.safetensors"))
    cfg = {**RECIPE, "variant": "v2", "encoder": "toy_vit64", "baseline_sha256": sha(base), "seed": 1}
    (run / "run.json").write_text(json.dumps({"config": cfg, "segments": [{"git_head": "abc"}]}))
    report = {"checkpoint_sha256": sha(run / "refiner_ema.safetensors"), "baseline_sha256": sha(base),
              "baseline": str(base)}
    (run / "eval_dev" / "report.json").write_text(json.dumps(report))
    return run, [(module, "common")]


def set_config(run, **changes):
    data = json.loads((run / "run.json").read_text())
    data["config"].update(changes)
    (run / "run.json").write_text(json.dumps(data))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("final_pkg")
    run, encoders = toy_run(root)
    snap = root / "hf" / "hub" / "models--timm--test_vit" / "snapshots" / "rev0"
    snap.mkdir(parents=True)
    (snap / "LICENSE").write_text("toy licence text\n")
    old = os.environ.get("HF_HOME")
    os.environ["HF_HOME"] = str(root / "hf")
    try:
        bfp.build(run, root / "pkg", encoders=encoders, with_encoder=True, downloads=TOY_DOWNLOAD)
        bfp.build(run, root / "slim", encoders=encoders, downloads=TOY_DOWNLOAD)
    finally:
        if old is None:
            del os.environ["HF_HOME"]
        else:
            os.environ["HF_HOME"] = old
    images = root / "images"
    rng = np.random.default_rng(0)
    for name, hw in (("a", (64, 64)), ("sub/b", (64, 64)), ("c", (70, 90))):
        (images / name).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rng.integers(0, 256, (*hw, 3), dtype=np.uint8)).save(images / f"{name}.png")
    return SimpleNamespace(root=root, run=run, encoders=encoders, pkg=root / "pkg", images=images,
                           slim=root / "slim", enc_file=root / "pkg" / "weights" / "encoder.safetensors")


def infer(pkg, *args, cwd):
    """The package's infer.py in a fresh isolated interpreter (no repo on sys.path, no PYTHON* variables)."""
    return subprocess.run([sys.executable, "-I", str(pkg / "infer.py"), "--device", "cpu", *map(str, args)],
                          cwd=cwd, capture_output=True, text=True, timeout=300)


# --- builder refusals ------------------------------------------------------------------------------------


@pytest.mark.parametrize("change", [{"v2": {**RECIPE["v2"], "state": "none"}},
                                    {"v2": {**RECIPE["v2"], "cap": 2.0}},
                                    {"model": {**RECIPE["model"], "stride": 8}},
                                    {"variant": "looped"}])
def test_recipe_refuses_options_build_refiner_cannot_express(change):
    cfg = {**RECIPE, "variant": "v2", **change}
    with pytest.raises(SystemExit, match="recipe check"):
        bfp.package_recipe(cfg)


def test_recipe_check_refuses_a_recipe_whose_logits_differ_from_the_training_model(tmp_path):
    """The second gate on its own: build_refiner(RECIPE) without cap vs the training model with cap 2.0 (same
    state dict, other arithmetic); with cap 4.0, the default, the two agree bit for bit."""
    run, _ = toy_run(tmp_path)
    state = load_file(str(run / "refiner_ema.safetensors"))
    channels = state["fproj.0.weight"].shape[1]  # the encoder channels the refiner reads
    bfp.check_equivalent(RECIPE, {**RECIPE, "v2": {**RECIPE["v2"], "cap": 4.0}}, channels, state)
    with pytest.raises(SystemExit, match="recipe check: build_refiner logits differ"):
        bfp.check_equivalent(RECIPE, {**RECIPE, "v2": {**RECIPE["v2"], "cap": 2.0}}, channels, state)


def test_builder_refuses_an_unrepresentable_run_and_writes_nothing(tmp_path):
    run, encoders = toy_run(tmp_path)
    set_config(run, v2={**RECIPE["v2"], "state": "none"})
    with pytest.raises(SystemExit, match="recipe check"):
        bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, with_encoder=True)
    assert not (tmp_path / "pkg").exists()


def test_builder_accepts_a_training_option_at_its_default(tmp_path):
    """cap 4.0 is the V2Options default (the refusal above uses 2.0): dropped from the recipe, not refused."""
    run, encoders = toy_run(tmp_path)
    set_config(run, v2={**RECIPE["v2"], "cap": 4.0})
    bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, with_encoder=True)
    assert json.loads((tmp_path / "pkg" / "weights" / "package.json").read_text())["recipe"] == RECIPE


def test_builder_refuses_a_checkpoint_whose_sha_differs_from_the_evaluated_one(tmp_path):
    run, encoders = toy_run(tmp_path)
    report = json.loads((run / "eval_dev" / "report.json").read_text())
    report["checkpoint_sha256"] = "0" * 64
    (run / "eval_dev" / "report.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="checkpoint check"):
        bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, with_encoder=True)
    assert not (tmp_path / "pkg").exists()
    # --checkpoint-sha256 (the true sha) disagreeing with the report: refused too
    with pytest.raises(SystemExit, match="checkpoint check"):
        bfp.build(run, tmp_path / "pkg", checkpoint_sha=sha(run / "refiner_ema.safetensors"),
                  encoders=encoders, make_zip=False, with_encoder=True)


def test_builder_refuses_an_encoder_the_run_was_not_trained_with(tmp_path):
    run, encoders = toy_run(tmp_path)
    set_config(run, encoder="other_encoder")
    with pytest.raises(SystemExit, match="encoder check"):
        bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, with_encoder=True)


def test_builder_warns_when_no_licence_file_is_cached(tmp_path, monkeypatch, capsys):
    run, encoders = toy_run(tmp_path)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf"))
    bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, with_encoder=True)
    assert "WARNING: no licence file for encoder test_vit" in capsys.readouterr().out
    assert not (tmp_path / "pkg" / "LICENSE_encoder.txt").exists()


def as_dinov3(run, encoders):
    """The toy encoder renamed to a DINOv3 one (the builder keys on "dinov3" in NAME / VIT_NAME)."""
    encoders[0][0].NAME = "toy_dinov3_vit64"
    set_config(run, encoder="toy_dinov3_vit64")


def test_builder_refuses_a_dinov3_encoder_without_a_licence_file(tmp_path, monkeypatch):
    """KL-125/144: DINOv3 + no --encoder-licence is a failure, not a warning, even with a licence in the HF
    cache; nothing is written."""
    run, encoders = toy_run(tmp_path)
    as_dinov3(run, encoders)
    snap = tmp_path / "hf" / "hub" / "models--timm--test_vit" / "snapshots" / "rev0"
    snap.mkdir(parents=True)
    (snap / "LICENSE").write_text("cached\n")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    with pytest.raises(SystemExit, match="licence check.*DINOv3"):
        bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, with_encoder=True)
    assert not (tmp_path / "pkg").exists()


def test_builder_refuses_an_empty_or_missing_licence_path(tmp_path):
    run, encoders = toy_run(tmp_path)
    (tmp_path / "empty.txt").write_text("")
    for bad in (tmp_path / "empty.txt", tmp_path / "absent.txt"):
        with pytest.raises(SystemExit, match="licence check: --encoder-licence"):
            bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, encoder_licence=bad,
                      with_encoder=True)
    assert not (tmp_path / "pkg").exists()


def test_dinov3_package_ships_the_supplied_licence_and_the_built_with_line(tmp_path, monkeypatch):
    run, encoders = toy_run(tmp_path)
    as_dinov3(run, encoders)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty_hf"))
    licence = tmp_path / "meta_licence.txt"
    licence.write_text("DINOv3 licence text\n")
    bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, encoder_licence=licence,
              with_encoder=True)
    pkg = tmp_path / "pkg"
    assert (pkg / "LICENSE_encoder.txt").read_text() == "DINOv3 licence text\n"
    readme = (pkg / "README.md").read_text()
    assert bfp.BUILT_WITH_DINOV3 in readme and "Built with DINOv3" in readme
    assert readme.splitlines()[0].startswith("# ") and readme.count("Built with DINOv3") == 1
    sums = (pkg / "SHA256SUMS").read_text()
    assert f"{sha(pkg / 'README.md')}  README.md" in sums and "LICENSE_encoder.txt" in sums


def test_dinov2_style_package_is_unchanged_and_has_no_dinov3_line(built):
    """The default toy encoder (not DINOv3): README is the template byte for byte, licence from the cache."""
    assert (built.pkg / "README.md").read_bytes() == (bfp.SRC / "README.md").read_bytes()
    assert "Built with DINOv3" not in (built.pkg / "README.md").read_text()
    assert (built.pkg / "LICENSE_encoder.txt").read_text() == "toy licence text\n"


# --- the built package -----------------------------------------------------------------------------------


def test_package_contents_and_sha256sums_cover_every_file(built):
    pkg = built.pkg
    sums = dict(reversed(line.split("  ", 1)) for line in (pkg / "SHA256SUMS").read_text().splitlines())
    files = {p.relative_to(pkg).as_posix() for p in pkg.rglob("*") if p.is_file()} - {"SHA256SUMS"}
    assert set(sums) == files
    assert all(sha(pkg / name) == digest for name, digest in sums.items())
    assert {"infer.py", "encoder.py", "dinov2_core.py", "encoders_common.py", "submission/v2.py",
            "weights/encoder.safetensors", "weights/package.json", "LICENSE_encoder.txt"} <= files
    assert not any("__pycache__" in f for f in files)
    assert (pkg.parent / "pkg.zip").is_file()
    spec = json.loads((pkg / "weights" / "package.json").read_text())
    assert spec["recipe"] == RECIPE
    assert (spec["encoder"]["patch"], spec["encoder"]["encode"]) == (16, "common")
    base = load_file(str(built.root / "baseline.safetensors"))
    enc = load_file(str(pkg / "weights" / "encoder.safetensors"))
    assert set(enc) == {k[4:] for k in base if k.startswith("vit.")}
    assert all(torch.equal(enc[k[4:]], v) for k, v in base.items() if k.startswith("vit."))


def changed_copy(src, dst):
    """src's tensors with one value of the first tensor shifted by 1e-3, saved to dst."""
    sd = load_file(str(src))
    name = sorted(sd)[0]
    sd[name] = sd[name].clone()
    sd[name].view(-1)[0] += 1e-3
    save_file(sd, str(dst))


def slim_spec(built):
    return json.loads((built.slim / "weights" / "package.json").read_text())["encoder"]


def test_default_package_has_no_encoder_file_but_a_download_entry(built):
    files = {p.relative_to(built.slim).as_posix() for p in built.slim.rglob("*") if p.is_file()}
    assert "weights/encoder.safetensors" not in files and "weights/h0.safetensors" in files
    assert {"weights/refiner.safetensors", "LICENSE_encoder.txt"} <= files
    assert "weights/encoder.safetensors" not in (built.slim / "SHA256SUMS").read_text()
    spec = slim_spec(built)
    assert spec["download"] == TOY_DOWNLOAD["test_vit"]
    bundled = json.loads((built.pkg / "weights" / "package.json").read_text())["encoder"]
    assert bundled["download"] == spec["download"]  # --with-encoder keeps the entry as well
    # the hash is that of the baseline's vit tensors in both packages: the slim one does not lose it
    assert spec["tensors_sha256"] == bundled["tensors_sha256"] and len(spec["tensors_sha256"]) == 64
    slim_mb = sum(p.stat().st_size for p in built.slim.rglob("*") if p.is_file()) / 2**20
    bundled_mb = sum(p.stat().st_size for p in built.pkg.rglob("*") if p.is_file()) / 2**20
    print(f"RESULT: toy package MiB bundled {bundled_mb:.3f} default {slim_mb:.3f}")
    assert slim_mb < bundled_mb


def test_with_encoder_package_has_the_encoder_file(built):
    assert (built.pkg / "weights" / "encoder.safetensors").stat().st_size > 0


def test_builder_refuses_an_encoder_without_download_entry_unless_with_encoder(tmp_path):
    """Fail proof: the same run builds with with_encoder=True (every test above) and is refused without it
    when downloads has no entry for the encoder's VIT_NAME; nothing is written."""
    run, encoders = toy_run(tmp_path)
    with pytest.raises(SystemExit, match="download check: no public download is recorded"):
        bfp.build(run, tmp_path / "pkg", encoders=encoders, make_zip=False, downloads={})
    assert not (tmp_path / "pkg").exists()


def test_the_real_dinov3_download_entry_is_pinned_to_the_checked_revision():
    d = bfp.ENCODER_DOWNLOADS["vit_large_patch16_dinov3.lvd1689m"]
    assert d["repo"] == "timm/vit_large_patch16_dinov3.lvd1689m" and d["file"] == "model.safetensors"
    assert d["revision"] == "30c1109559f65dea34316b0d4842d35c5771fe11"
    assert d["url"] == "https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m"


def test_encoder_weights_path_loads_and_a_changed_tensor_is_refused(built, tmp_path):
    """Explicit file source; the same file with one value changed is refused by the hash check."""
    mod = bfp.load_package_encoder(built.slim)
    spec = slim_spec(built)
    empty = tmp_path / "weights"
    empty.mkdir()
    assert mod.load_encoder(empty, spec, "cpu", built.enc_file).embed_dim == spec["channels"]
    changed_copy(built.enc_file, tmp_path / "changed.safetensors")
    with pytest.raises(SystemExit, match="encoder weights check: tensor hash.*--encoder-weights"):
        mod.load_encoder(empty, spec, "cpu", tmp_path / "changed.safetensors")
    with pytest.raises(SystemExit, match="--encoder-weights .* is not a file"):
        mod.load_encoder(empty, spec, "cpu", tmp_path / "absent.safetensors")


def test_bundled_file_is_still_used_and_hash_checked(built, tmp_path):
    """Old packages: weights_dir/encoder.safetensors, no download attempted (hf_hub_download would raise)."""
    mod = bfp.load_package_encoder(built.slim)
    spec = slim_spec(built)
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "encoder.safetensors").write_bytes(built.enc_file.read_bytes())

    def no_download(*a, **k):
        raise AssertionError("download attempted")
    mod.hf_hub_download = no_download
    assert mod.load_encoder(weights, spec, "cpu").embed_dim == spec["channels"]
    changed_copy(built.enc_file, weights / "encoder.safetensors")
    with pytest.raises(SystemExit, match="encoder weights check: tensor hash.*bundled"):
        mod.load_encoder(weights, spec, "cpu")


def test_download_path_uses_the_pinned_entry_and_checks_the_hash(built, tmp_path, capsys):
    mod = bfp.load_package_encoder(built.slim)
    spec = slim_spec(built)
    empty = tmp_path / "weights"
    empty.mkdir()
    seen = []
    served = {"file": built.enc_file}

    def fake_download(repo, filename, revision=None, **kw):
        seen.append((repo, filename, revision))
        return str(served["file"])
    mod.hf_hub_download = fake_download
    assert mod.load_encoder(empty, spec, "cpu").embed_dim == spec["channels"]
    assert seen == [("toy/test_vit", "model.safetensors", "rev123")]
    assert "encoder weights: download toy/test_vit@rev123" in capsys.readouterr().out
    changed_copy(built.enc_file, tmp_path / "changed.safetensors")
    served["file"] = tmp_path / "changed.safetensors"  # a download with other weights: refused
    with pytest.raises(SystemExit, match="encoder weights check: tensor hash.*download toy/test_vit@rev123"):
        mod.load_encoder(empty, spec, "cpu")


def test_failed_download_names_the_url_and_the_flag(built, tmp_path):
    mod = bfp.load_package_encoder(built.slim)
    empty = tmp_path / "weights"
    empty.mkdir()

    def offline(*a, **k):
        raise ConnectionError("no network")
    mod.hf_hub_download = offline
    with pytest.raises(SystemExit, match=r"could not download.*https://example.invalid/toy/test_vit.*"
                                         r"--encoder-weights"):
        mod.load_encoder(empty, slim_spec(built), "cpu")
    spec = {k: v for k, v in slim_spec(built).items() if k != "download"}  # no entry at all
    with pytest.raises(SystemExit, match="no encoder download entry"):
        mod.load_encoder(empty, spec, "cpu")


def test_infer_offline_without_encoder_weights_exits_with_the_url_and_writes_no_masks(built, tmp_path):
    """Real subprocess: default package, empty HF_HOME, HF_HUB_OFFLINE=1, no --encoder-weights."""
    env = {**os.environ, "HF_HOME": str(tmp_path / "hf_empty"), "HF_HUB_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-I", str(built.slim / "infer.py"), "--device", "cpu", "--input",
                        str(built.images), "--output", str(tmp_path / "out")], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode != 0
    assert "https://example.invalid/toy/test_vit" in r.stderr and "--encoder-weights" in r.stderr
    assert not list((tmp_path / "out").rglob("*.png"))


def test_infer_with_encoder_weights_equals_the_bundled_package(built, tmp_path):
    """The default package given the file gives the same masks as the bundled package, offline."""
    env = {"HF_HOME": str(tmp_path / "hf_empty"), "HF_HUB_OFFLINE": "1"}
    outs, printed = {}, {}
    for name, pkg, extra in (("slim", built.slim, ["--encoder-weights", built.enc_file]),
                             ("bundled", built.pkg, [])):
        outs[name] = tmp_path / name
        r = subprocess.run([sys.executable, "-I", str(pkg / "infer.py"), "--device", "cpu", "--input",
                            str(built.images), "--output", str(outs[name]), "--save-probs",
                            *map(str, extra)], cwd=tmp_path, env=env, capture_output=True, text=True,
                           timeout=300)
        assert r.returncode == 0, r.stderr
        printed[name] = r.stdout
    assert f"encoder weights: --encoder-weights {built.enc_file}" in printed["slim"]
    assert "encoder weights: bundled" in printed["bundled"]
    for i in ("a", "sub/b", "c"):
        a, b = (np.load(outs[n] / "probabilities_K4" / f"{i}.npy") for n in ("slim", "bundled"))
        assert np.array_equal(a, b) and a.std() > 0, i


def test_infer_refuses_a_changed_encoder_file_and_writes_no_masks(built, tmp_path):
    changed_copy(built.enc_file, tmp_path / "changed.safetensors")
    r = infer(built.slim, "--input", built.images, "--output", tmp_path / "out", "--encoder-weights",
              tmp_path / "changed.safetensors", cwd=tmp_path)
    assert r.returncode != 0 and "encoder weights check: tensor hash" in r.stderr
    assert not list((tmp_path / "out").rglob("*.png"))


def test_infer_k2_equals_the_first_rounds_of_k4(built, tmp_path):
    """Prefix consistency through the package: a K=2 run gives the same probabilities and masks (bit for bit)
    as rounds 0..2 of a K=4 run; rounds 3 and 4 change the probabilities, so the comparison is not vacuous."""
    out = {}
    for k in (2, 4):
        out[k] = tmp_path / f"k{k}"
        r = infer(built.pkg, "--input", built.images, "--output", out[k], "--steps", k, "--all-rounds",
                  "--save-probs", cwd=tmp_path)
        assert r.returncode == 0, r.stderr
    ids = ["a", "sub/b", "c"]
    for k in (0, 1, 2):
        for i in ids:
            p2, p4 = (np.load(out[s] / f"probabilities_K{k}" / f"{i}.npy") for s in (2, 4))
            assert np.array_equal(p2, p4), (k, i)
            m2, m4 = (np.asarray(Image.open(out[s] / f"masks_K{k}" / f"{i}.png")) for s in (2, 4))
            assert np.array_equal(m2, m4), (k, i)
    for i in ids:
        probs = [np.load(out[4] / f"probabilities_K{k}" / f"{i}.npy") for k in range(5)]
        moved = [not np.array_equal(a, b) for a, b in zip(probs[:-1], probs[1:], strict=True)]
        assert all(moved), (i, moved)  # every round changes the probabilities
        mask = np.asarray(Image.open(out[4] / "masks_K4" / f"{i}.png"))
        assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 1}
        assert np.array_equal(mask, (probs[4] >= 0.5).astype(np.uint8))
    assert np.asarray(Image.open(out[4] / "masks_K4" / "c.png")).shape == (70, 90)
    run = json.loads((out[4] / "run.json").read_text())
    assert run["rgb_features"] is True and run["final_masks"] == "masks_K4"
