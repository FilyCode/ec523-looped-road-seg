"""Wave 3 family A: D4 transforms (signals.dihedral), grid_flip group="d4", rot_cache, rotation caches."""
import numpy as np
import pytest
import torch
from PIL import Image
from submission.model import build_refiner

from roadseg import aux, cache, data, signals, train
from roadseg.encoders.dinov2 import H0Head

V1 = {"seed": 11, "step_weights": [0.2, 0.2, 0.1, 0.5], "step_weights_k6": [0.2, 0.2, 0.1, 0.4, 0.05, 0.05],
      "p_k6": 0.0, "loss_weights": [1.0, 1.0, 0.5], "cldice_iters": 4, "batch_size": 2, "lr": 3e-4,
      "weight_decay": 0.05, "epochs": 1, "warmup_steps": 2, "ema_decay": 0.999, "stress_fraction": 0.25,
      "grad_clip": 1.0}


# signals.dihedral ---------------------------------------------------------------------------------------

def test_inverse_composes_to_identity_and_rot90_has_order_four():
    x = torch.randn(2, 3, 5, 5)
    for t in signals.DIHEDRAL:
        u = signals.dihedral_inverse(t)
        assert torch.equal(signals.dihedral(signals.dihedral(x, t), u), x), t
        assert torch.equal(signals.dihedral(signals.dihedral(x, u), t), x), t
    y = x
    for _ in range(4):
        y = signals.dihedral(y, 3)
    assert torch.equal(y, x) and not torch.equal(signals.dihedral(x, 3), x)
    assert torch.equal(signals.dihedral(signals.dihedral(x, 3), 3), signals.dihedral(x, 4))


def test_eight_elements_are_distinct_and_group_is_closed():
    x = torch.arange(25.0).reshape(1, 5, 5)  # no symmetry under any non-identity element
    outs = [signals.dihedral(x, t) for t in signals.DIHEDRAL]
    assert len(signals.DIHEDRAL) == 8
    keys = {tuple(o.flatten().tolist()) for o in outs}
    assert len(keys) == 8
    for t in signals.DIHEDRAL:  # composing any two elements lands on one of the eight images
        for u in signals.DIHEDRAL:
            assert tuple(signals.dihedral(outs[t], u).flatten().tolist()) in keys


def test_old_ids_and_rotation_direction():
    x = torch.randn(2, 3, 6, 6)
    for t in signals.FLIPS:
        assert torch.equal(signals.dihedral(x, t), signals.flip(x, t))
    assert torch.equal(signals.flip(x, 1), x.flip(-1)) and torch.equal(signals.flip(x, 2), x.flip(-2))
    m = torch.zeros(1, 4, 4)
    m[0, 0, 3] = 1  # top-right pixel
    assert signals.dihedral(m, 3)[0, 0, 0] == 1  # 90 deg counter-clockwise: top-right -> top-left
    assert signals.dihedral(m, 5)[0, 3, 3] == 1  # 270 ccw = 90 cw: top-right -> bottom-right
    assert signals.dihedral(m, 6)[0, 3, 0] == 1  # transpose: (0, 3) -> (3, 0)
    assert signals.dihedral(m, 7)[0, 0, 3] == 1 and signals.dihedral(m, 7).sum() == 1  # on the anti-diagonal
    with pytest.raises(ValueError, match="dihedral"):
        signals.dihedral(x, 8)
    with pytest.raises(ValueError, match="dihedral"):
        signals.dihedral_inverse(-1)


# grid_flip ----------------------------------------------------------------------------------------------

def _labels(n):
    lab = torch.ones(n, 64, 64, dtype=torch.uint8)
    lab[:, 8:20, :] = 3
    lab[:, :, 40:52] = 3
    lab[:, 56:, :8] = 0
    return lab


_DIHEDRAL = signals.dihedral  # the unpatched function (monkeypatch is applied once per _run call)


def _run(cfg, spy_calls, monkeypatch, sig, f=None, lab=None, with_aux=False):
    def spy(x, t):
        spy_calls.append(t)
        return _DIHEDRAL(x, t)

    monkeypatch.setattr(signals, "dihedral", spy)
    torch.manual_seed(0)
    model, lab = build_refiner(8).train(), _labels(2) if lab is None else lab
    f = torch.rand(2, 8, 4, 4) if f is None else f
    heads = [H0Head(8).eval().requires_grad_(False) for _ in range(2)]
    a = (aux.AuxHeads(model.d), aux.batch_targets(lab)) if with_aux else None
    train.forward_backward(model, f, lab, torch.tensor([0, 1]), heads, {**V1, **cfg}, torch.Generator(), sig,
                           aux=a)


PINNED_V1_IDS = [2, 2, 1, 1, 1, 2, 1, 2, 2, 2]  # one id per applied batch, from the old code


@pytest.mark.parametrize("gf", [{"p": 0.5}, {"p": 0.5, "group": "flip"}])
def test_grid_flip_without_d4_keeps_the_v1_draws(monkeypatch, gf):
    """Pinned from the pre-wave-3 code: 24 batches with sig_gen seed 1 + SIG_SEED_OFFSET, each draw `rand`
    (applied if < 0.5) then `randint(1, 2)` only when applied."""
    sig, calls = torch.Generator().manual_seed(1 + train.SIG_SEED_OFFSET), []
    for _ in range(24):
        _run({"grid_flip": gf}, calls, monkeypatch, sig)
    assert calls[0::2] == PINNED_V1_IDS and calls[1::2] == PINNED_V1_IDS  # features and labels, same id


def test_d4_grid_flip_transforms_features_and_labels_with_one_id(monkeypatch):
    calls = []
    for s in range(40):
        _run({"grid_flip": {"p": 1.0, "group": "d4"}}, calls, monkeypatch, torch.Generator().manual_seed(s))
    assert len(calls) == 80 and calls[0::2] == calls[1::2]  # features and labels: same element
    assert set(calls) == set(range(1, 8))  # every non-identity element is drawn, identity never
    train.check_signals({"grid_flip": {"p": 0.5, "group": "d4"}})
    with pytest.raises(ValueError, match="group"):
        train.check_signals({"grid_flip": {"group": "d8"}})


def test_d4_grid_flip_recomputes_aux_targets_from_the_transformed_labels(monkeypatch):
    seen, orig = [], aux.aux_loss

    def spy(heads, z, hw, tg, *a):
        seen.append({k: v.clone() for k, v in tg.items()})
        return orig(heads, z, hw, tg, *a)

    monkeypatch.setattr(train, "aux_loss", spy)
    lab = _labels(2)
    sig, probe = torch.Generator().manual_seed(2), torch.Generator().manual_seed(2)
    torch.rand(1, generator=probe)
    t = int(torch.randint(1, 8, (1,), generator=probe))  # forward_backward's draw: rand (p), then t in 1..7
    assert t in (3, 4, 5, 6, 7)  # a rotation or transpose, so the orientation target must change
    _run({"aux": {"orient_w": 0.5, "conn_w": 0.5}, "grid_flip": {"p": 1.0, "group": "d4"}}, [], monkeypatch,
         sig, lab=lab, with_aux=True)
    want, raw = aux.batch_targets(signals.dihedral(lab, t)), aux.batch_targets(lab)
    assert not torch.equal(want["orient"], raw["orient"])
    for k in want:
        assert torch.equal(seen[0][k], want[k]), k


def test_orientation_targets_of_a_rotated_mask_are_those_of_that_mask():
    """A horizontal road rotated by 90 deg is vertical: the dominant orientation bin moves from 0 to 9."""
    m = np.zeros((64, 64), np.uint8) + 1
    m[28:36, :] = 3
    rot = signals.dihedral(torch.from_numpy(m), 3).numpy()
    assert (rot[:, 28:36] == 3).all() and (rot[:, :28] != 3).all()
    o0, o1 = aux.targets_from_labels(m)["orient"], aux.targets_from_labels(rot)["orient"]
    top = lambda o: int(np.bincount(o[o >= 0].numpy().astype(int)).argmax())  # noqa: E731
    assert top(o0) == 0 and top(o1) == 9


# caches -------------------------------------------------------------------------------------------------

ROTS = ("aug_rot90", "aug_rot180", "aug_rot270")


def rot_tileset(tmp_path, n=8):
    """Asymmetric 16x16 mask; cache `v` holds the constant AUG_VARIANTS[v] (0 for clean)."""
    key = cache.CacheKey("toy", "0" * 64, "none")
    m = np.zeros((16, 16), np.uint8)
    m[0:8, :12] = 3
    tiles = []
    for i in range(n):
        name = f"{i:03d}.png"
        mask = tmp_path / "masks" / name
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m).save(mask)
        t = data.Tile("train", "urban", name, mask, mask, "img-sha", "mask-sha")
        for v in ("clean", *train.AUG_VARIANTS):
            val = train.AUG_VARIANTS.get(v, 0)
            cache.write(cache.path_for(tmp_path / "feat", key, t, v), torch.full((2, 2, 2), val).half(), key,
                        "img-sha")
        tiles.append(t)
    return train.TileSet(tiles, key, tmp_path / "feat", seed=0), torch.from_numpy(m)


def test_rot_cache_picks_only_rotations_and_transforms_labels_like_the_image(tmp_path):
    ts, m = rot_tileset(tmp_path)
    ts.rot_p = 1.0
    seen = set()
    for ts.epoch in range(4):
        for i in range(len(ts)):
            f, lab, _ = ts[i]
            v = int(f.float().mean())
            seen.add(v)
            assert torch.equal(lab, signals.dihedral(m, v))
    assert seen == {3, 4, 5}


def test_flip_cache_still_picks_only_flips_and_rot_cache_p0_is_clean(tmp_path):
    ts, m = rot_tileset(tmp_path)
    ts.flip_p = 1.0
    assert {int(ts[i][0].float().mean()) for i in range(len(ts))} <= {1, 2}
    ts.flip_p, ts.rot_p = None, 0.0
    assert all(int(ts[i][0].float().mean()) == 0 and torch.equal(ts[i][1], m) for i in range(len(ts)))


def test_rot_cache_key_validated_and_exclusive_with_flip_cache():
    assert "rot_cache" in train.CONFIG_KEYS
    train.check_signals({"rot_cache": {"p": 0.5}})
    for bad in ({"rot_cache": {}}, {"rot_cache": {"q": 1}}, {"rot_cache": 0.5}):
        with pytest.raises(ValueError):
            train.check_signals(bad)
    with pytest.raises(ValueError, match="mutually exclusive"):
        train.check_signals({"rot_cache": {"p": 0.5}, "flip_cache": {"p": 0.5}})
