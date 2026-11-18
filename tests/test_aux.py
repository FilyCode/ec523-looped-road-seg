"""Task 4: auxiliary orientation / connectivity heads (roadseg/aux.py) and their wiring into train.fit."""
import numpy as np
import pytest
import torch
from PIL import Image
from submission.model import K_FINAL, build_refiner

from roadseg import aux, cache, data, signals, train
from roadseg.encoders.dinov2 import H0Head
from roadseg.losses import targets

E, SE, S, SW, W, NW, N, NE = range(8)


def _line(size, kind, half=4):
    """Road mask [size, size]: horizontal band, or a diagonal band running up-right / down-right."""
    m = np.zeros((size, size), bool)
    if kind == "h":
        m[size // 2 - half:size // 2 + half, :] = True
    for i in range(size):
        if kind == "up":
            m[size - 1 - i, max(0, i - half):i + half] = True
        if kind == "down":
            m[i, max(0, i - half):i + half] = True
    return m


def _dominant(o):
    vals, counts = np.unique(o[o >= 0], return_counts=True)
    return int(vals[np.argmax(counts)]), counts.max() / counts.sum()


@pytest.mark.parametrize("kind,bin_", [("h", 0), ("up", 4), ("down", 13)])
def test_orientation_dominant_bin(kind, bin_):
    """Horizontal -> 0 deg (bin 0); up-right diagonal -> 45 deg (bin 4); down-right -> 135 deg (bin 13)."""
    o = aux.orientation_target(_line(128, kind))
    assert o.shape == (32, 32) and o.dtype == np.int16
    b, frac = _dominant(o)
    assert b == bin_ and frac > 0.9


def test_orientation_ignores_off_dilated_skeleton():
    from scipy import ndimage
    from skimage.morphology import skeletonize
    m = _line(128, "h")
    o = aux.orientation_target(m)
    skel = skeletonize(m.reshape(32, 4, 32, 4).any((1, 3)))
    near = ndimage.binary_dilation(skel, np.ones((3, 3), bool))
    assert (o[~near] == -1).all() and (o[skel] >= 0).all()
    assert (aux.orientation_target(np.zeros((64, 64), bool)) == -1).all()


def test_connectivity_of_horizontal_line_is_east_west_only():
    m = np.zeros((64, 64), bool)
    m[30, :] = True  # 1 px at full resolution -> row 7 at 1/4
    c = aux.connectivity_target(m)
    assert c.shape == (8, 16, 16) and c.dtype == np.uint8
    assert c[[SE, S, SW, NW, N, NE]].sum() == 0
    assert c[E, 7, :15].all() and c[E, 7, 15] == 0 and c[E].sum() == 15  # last pixel has no E neighbour
    assert c[W, 7, 1:].all() and c[W, 7, 0] == 0 and c[W].sum() == 15


def test_targets_from_labels_masks_ignore_pairs():
    lab = np.ones((64, 64), np.uint8)
    lab[30, :] = 3
    lab[:, :8] = 0  # ignore: the first two 1/4 columns
    t = aux.targets_from_labels(lab)
    assert set(t) == {"orient", "conn", "conn_valid"}
    assert not t["conn_valid"][:, :, :2].any() and not t["conn_valid"][W, :, 2].any()
    assert t["conn_valid"][E, :, 2:15].all() and not t["conn_valid"][E, :, 15].any()  # off-tile neighbour


def test_aux_heads_shapes_and_parameter_count():
    h = aux.AuxHeads(192)
    o, c = h(torch.zeros(2, 12, 192), (3, 4))
    assert o.shape == (2, 18, 12, 16) and c.shape == (2, 8, 12, 16)
    assert sum(p.numel() for p in h.parameters()) == 192 * 18 * 16 + 18 * 16 + 192 * 8 * 16 + 8 * 16 == 80288
    o, c = aux.AuxHeads(192, conn=False)(torch.zeros(1, 12, 192), (3, 4))
    assert c is None and o.shape == (1, 18, 12, 16)


def test_aux_heads_token_layout_matches_pixel_layout():
    """Token (i, j) of the row-major grid decodes to the 4x4 block (4i.., 4j..)."""
    h = aux.AuxHeads(4, bins=2, conn=False)
    with torch.no_grad():
        h.orient.weight.zero_()
        h.orient.bias.zero_()
        h.orient.weight[:, 0] = 1.0
    z = torch.zeros(1, 6, 4)
    z[0, 1 * 3 + 2, 0] = 1.0  # token row 1, col 2 of a 2x3 grid
    o = h.orient_logits(z, (2, 3))[0]
    assert o.shape == (2, 8, 12) and (o[:, 4:8, 8:12] == 1).all() and o.sum() == 2 * 16


def test_aux_loss_finite_and_zero_safe_on_empty_tile():
    torch.manual_seed(0)
    h = aux.AuxHeads(16)
    z = torch.randn(2, 16, 16, requires_grad=True)
    t = aux.batch_targets(torch.ones(2, 64, 64, dtype=torch.uint8))  # no road anywhere
    assert (t["orient"] == -1).all() and t["conn"].sum() == 0
    loss = aux.aux_loss(h, z, (4, 4), t, 0.5, 0.5)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(z.grad).all()
    orient_only = aux.aux_loss(h, z, (4, 4), t, 0.5, 0)
    assert orient_only.item() == 0.0  # no orientation label: exactly 0, not nan
    zero = aux.batch_targets(torch.zeros(2, 64, 64, dtype=torch.uint8))  # all ignore
    assert aux.aux_loss(h, z, (4, 4), zero, 0.5, 0.5).item() == 0.0


def test_aux_loss_terms_and_weights():
    torch.manual_seed(0)
    h = aux.AuxHeads(16)
    z = torch.randn(1, 16, 16)
    lab = torch.ones(1, 64, 64, dtype=torch.uint8)
    lab[0, 16:32, :] = 3
    t = aux.batch_targets(lab)
    o, c = h(z, (4, 4))
    lo = aux.aux_loss(h, z, (4, 4), t, 1.0, 0)
    lc = aux.aux_loss(h, z, (4, 4), t, 0, 1.0)
    keep = t["orient"].long() >= 0
    want_o = torch.nn.functional.cross_entropy(o.permute(0, 2, 3, 1)[keep], t["orient"].long()[keep])
    assert torch.allclose(lo, want_o) and lo > 0 and lc > 0
    assert torch.allclose(aux.aux_loss(h, z, (4, 4), t, 0.5, 2.0), 0.5 * lo + 2.0 * lc)


# ---- wiring into train ---------------------------------------------------------------------------------

V1 = {"seed": 11, "step_weights": [0.2, 0.2, 0.1, 0.5], "step_weights_k6": [0.2, 0.2, 0.1, 0.4, 0.05, 0.05],
      "p_k6": 0.1, "loss_weights": [1.0, 1.0, 0.5], "cldice_iters": 16, "batch_size": 2, "lr": 3e-4,
      "weight_decay": 0.05, "epochs": 1, "warmup_steps": 2, "ema_decay": 0.999, "stress_fraction": 0.25,
      "grad_clip": 1.0}
AUX = {"orient_w": 0.5, "conn_w": 0.5}


def _labels(n):
    """Asymmetric under both flips: a horizontal and a vertical road and an ignore corner."""
    lab = torch.ones(n, 64, 64, dtype=torch.uint8)
    lab[:, 8:20, :] = 3
    lab[:, :, 40:52] = 3
    lab[:, 56:, :8] = 0
    return lab


class _AuxToy(torch.utils.data.Dataset):
    """4 tiles; returns aux targets only when `aux` is set (as TileSet)."""
    epoch = 0

    def __init__(self):
        g = torch.Generator().manual_seed(5)
        self.f, self.lab, self.aux = torch.rand(4, 8, 4, 4, generator=g).half(), _labels(4), False

    def __len__(self):
        return 4

    def __getitem__(self, i):
        item = (self.f[i], self.lab[i], i % 2)
        return (*item, aux.targets_from_labels(self.lab[i].numpy())) if self.aux else item


def _heads():
    return [H0Head(8).eval().requires_grad_(False) for _ in range(2)]


def test_unroll_loss_adds_weighted_aux_on_step_states():
    """aux part = sum_t w_t * aux_loss(heads, grid tokens of the step-t state)."""
    torch.manual_seed(0)
    model = build_refiner(8, K_FINAL).eval()  # z is a tensor here (K_FINAL; RECIPE carries a LoopState)
    model.readout.weight.data.normal_(0, 0.05)
    f, lab = torch.rand(2, 8, 4, 4), _labels(2)
    gt, valid = targets(lab)
    y0 = torch.zeros(2, 1, 64, 64)
    heads, tg = aux.AuxHeads(model.d), aux.batch_targets(lab)
    w = [0.3, 0.0, 0.7]
    with torch.no_grad():
        z, y, want = model.initialize(f, y0), y0, 0.0
        for wi in w:
            z, y = model.step(f, z, y)
            want = want + wi * aux.aux_loss(heads, z[:, :16], (4, 4), tg, 0.5, 0.25)
        base = train.unroll_loss(model, f, y0, gt, valid, w, 3, (1.0, 1.0, 0.5))
        parts = {}
        got = train.unroll_loss(model, f, y0, gt, valid, w, 3, (1.0, 1.0, 0.5),
                                config={"aux": {"orient_w": 0.5, "conn_w": 0.25}}, parts=parts,
                                aux=(heads, tg))
    assert want > 0 and torch.allclose(got, base + want)
    assert abs(parts["aux"] - want.item()) < 1e-5 and set(parts) == {"step", "aux"}
    with pytest.raises(ValueError, match="aux"):
        train.unroll_loss(model, f, y0, gt, valid, w, 3, (1.0, 1.0, 0.5), config={"aux": AUX})


def test_aux_scaled_by_one_minus_alpha_under_progress():
    torch.manual_seed(0)
    model = build_refiner(8).eval()
    f, lab = torch.rand(2, 8, 4, 4), _labels(2)
    gt, valid = targets(lab)
    heads, tg, y0 = aux.AuxHeads(model.d), aux.batch_targets(lab), torch.zeros(2, 1, 64, 64)
    prog = {"m": 3, "alpha": 0.25, "force": [0, 2]}
    with torch.no_grad():
        p_aux, p_none = {}, {}
        a = train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, (1.0, 1.0, 0.5),
                              config={"aux": AUX, "progress": prog}, sig_gen=torch.Generator(), parts=p_aux,
                              aux=(heads, tg))
        b = train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, (1.0, 1.0, 0.5),
                              config={"progress": prog}, sig_gen=torch.Generator(), parts=p_none)
        plain = {}
        train.unroll_loss(model, f, y0, gt, valid, [0.5, 0.5], 3, (1.0, 1.0, 0.5), config={"aux": AUX},
                          parts=plain, aux=(heads, tg))
    assert abs(p_aux["aux"] - 0.75 * plain["aux"]) < 1e-6 and p_aux["progress"] == p_none["progress"]
    assert abs((a - b).item() - p_aux["aux"]) < 1e-5


def _fit(tmp_path, cfg, steps=2, resume=False, ds=None):
    torch.manual_seed(0)
    tmp_path.mkdir(parents=True, exist_ok=True)
    ds = ds or _AuxToy()
    train.fit(cfg, ds, _heads(), "cpu", tmp_path, lambda: build_refiner(8), max_steps=steps, resume=resume)
    return torch.load(tmp_path / "resume.pt", weights_only=False), ds


def test_fit_with_aux_trains_heads_and_keeps_model_checkpoint(tmp_path):
    from safetensors.torch import load_file
    st, ds = _fit(tmp_path / "aux", {**V1, "aux": AUX})
    st0, _ = _fit(tmp_path / "plain", V1)
    assert ds.aux is True  # fit switched the dataset's targets on
    assert set(st["model"]) == set(st0["model"]) and "aux_heads" not in st0
    for name in ("refiner_ema", "last"):
        assert set(load_file(str(tmp_path / "aux" / f"{name}.safetensors"))) == set(st0["model"])
    assert not list(tmp_path.rglob("aux*.safetensors"))
    # head weights moved: compare with the heads fit initialised (same seed, built right after the model)
    torch.manual_seed(V1["seed"])
    m = build_refiner(8)
    init = aux.AuxHeads(m.d)
    assert set(st["aux_heads"]) == set(init.state_dict())
    for k, v in init.state_dict().items():
        assert not torch.equal(v, st["aux_heads"][k]), k
    groups = st["opt"]["param_groups"]
    assert len(groups) == 2 and len(groups[1]["params"]) == 4 and groups[1]["lr"] == groups[0]["lr"]
    assert groups[1]["weight_decay"] == V1["weight_decay"]
    log = st["log"][0]
    assert set(log["shares"]) == {"step", "aux"} and abs(sum(log["shares"].values()) - 1) < 1e-5


def test_fit_orient_only_has_no_conn_head(tmp_path):
    st, _ = _fit(tmp_path, {**V1, "aux": {"orient_w": 0.5, "conn_w": 0}})
    assert set(st["aux_heads"]) == {"orient.weight", "orient.bias"}


def test_resume_restores_aux_heads(tmp_path, monkeypatch):
    cfg = {**V1, "aux": AUX}
    saved, _ = _fit(tmp_path, cfg)
    seen, orig = [], aux.aux_loss

    def spy(heads, *a, **kw):
        seen.append({k: v.detach().clone() for k, v in heads.state_dict().items()})
        return orig(heads, *a, **kw)

    monkeypatch.setattr(train, "aux_loss", spy)
    _fit(tmp_path, cfg, steps=4, resume=True)
    assert seen and all(torch.equal(seen[0][k], v) for k, v in saved["aux_heads"].items())
    with pytest.raises(ValueError, match="aux"):  # resume.pt has heads, config has no aux
        _fit(tmp_path, V1, steps=6, resume=True)


def test_resume_without_saved_heads_refuses(tmp_path):
    _fit(tmp_path, V1)
    with pytest.raises(ValueError, match="aux"):
        _fit(tmp_path, {**V1, "aux": AUX}, steps=4, resume=True)


def test_clip_covers_aux_heads(tmp_path, monkeypatch):
    seen, orig = [], torch.nn.utils.clip_grad_norm_

    def spy(params, *a, **kw):
        params = list(params)
        seen.append(len(params))
        return orig(params, *a, **kw)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    _fit(tmp_path / "a", {**V1, "aux": AUX}, steps=1)
    _fit(tmp_path / "b", V1, steps=1)
    assert seen[0] == seen[1] + 4


def test_fit_aux_refuses_dataset_without_targets(tmp_path):
    class NoAux(torch.utils.data.Dataset):
        epoch = 0

        def __len__(self):
            return 4

        def __getitem__(self, i):
            return torch.zeros(8, 4, 4).half(), _labels(1)[0], 0

    with pytest.raises(ValueError, match="aux targets"):
        _fit(tmp_path, {**V1, "aux": AUX}, ds=NoAux())


def test_grid_flip_recomputes_targets_from_flipped_labels(monkeypatch):
    seen, orig = [], aux.aux_loss

    def spy(heads, z, hw, tg, *a):
        seen.append({k: v.clone() for k, v in tg.items()})
        return orig(heads, z, hw, tg, *a)

    monkeypatch.setattr(train, "aux_loss", spy)
    torch.manual_seed(0)
    model, lab = build_refiner(8).train(), _labels(2)
    heads, f = aux.AuxHeads(model.d), torch.rand(2, 8, 4, 4)
    cfg = {**V1, "aux": AUX, "grid_flip": {"p": 1.0}, "p_k6": 0.0}
    sig = torch.Generator().manual_seed(1)
    probe = torch.Generator().manual_seed(1)  # forward_backward's grid_flip draws: rand (p), then t
    torch.rand(1, generator=probe)
    t = int(torch.randint(1, len(signals.FLIPS), (1,), generator=probe))
    train.forward_backward(model, f, lab, torch.tensor([0, 1]), _heads(), cfg, torch.Generator(), sig,
                           aux=(heads, aux.batch_targets(lab)))
    want = aux.batch_targets(signals.flip(lab, t))
    assert len(seen) == 4 and not torch.equal(want["conn"], aux.batch_targets(lab)["conn"])
    for k in want:
        assert torch.equal(seen[0][k], want[k]), k


def test_grad_accum_slices_aux_targets(monkeypatch):
    sizes, orig = [], aux.aux_loss

    def spy(heads, z, hw, tg, *a):
        sizes.append((z.shape[0], tg["orient"].shape[0], tg["conn"].shape[0]))
        return orig(heads, z, hw, tg, *a)

    monkeypatch.setattr(train, "aux_loss", spy)
    model, lab = build_refiner(8).train(), _labels(2)
    cfg = {**V1, "aux": AUX, "grad_accum": 2, "p_k6": 0.0}
    heads = aux.AuxHeads(model.d)
    train.forward_backward(model, torch.rand(2, 8, 4, 4), lab, torch.tensor([0, 1]), _heads(), cfg,
                           torch.Generator(), torch.Generator(), aux=(heads, aux.batch_targets(lab)))
    assert sizes == [(1, 1, 1)] * 8


def _tileset(tmp_path, aux_on):
    key = cache.CacheKey("toy", "0" * 64, "none")
    tiles = []
    for i in range(2):
        name = f"{i:03d}.png"
        mask = tmp_path / "masks" / name
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_labels(1)[0].numpy()).save(mask)
        t = data.Tile("train", "urban", name, mask, mask, "img-sha", "mask-sha")
        cache.write(cache.path_for(tmp_path / "feat", key, t), torch.zeros(2, 2, 2).half(), key, "img-sha")
        tiles.append(t)
    return train.TileSet(tiles, key, tmp_path / "feat", aux=aux_on)


def test_tileset_aux_targets_from_its_labels(tmp_path):
    plain, with_aux = _tileset(tmp_path, False)[0], _tileset(tmp_path, True)[0]
    assert len(plain) == 3 and len(with_aux) == 4  # default return value unchanged
    for a, b in zip(plain, with_aux[:3], strict=True):
        assert torch.equal(torch.as_tensor(a), torch.as_tensor(b))
    want = aux.targets_from_labels(with_aux[1].numpy())
    assert all(torch.equal(want[k], with_aux[3][k]) for k in want)
