import torch

from roadseg import train_h0
from roadseg.encoders.dinov2 import H0Head, H0HeadBig


def _tiny_batch():
    labels = torch.ones(6, 32, 32, dtype=torch.uint8)
    labels[:, 16:32, :] = 3                    # exactly token row 1 of a 2x2 grid
    feats = torch.zeros(6, 16, 2, 2).half()
    feats[:, 0, 1, :] = 1.0                    # channel 0 marks the road row of tokens
    return feats, labels


def test_fit_learns_and_is_deterministic():
    torch.manual_seed(0)
    labels = torch.ones(6, 32, 32, dtype=torch.uint8)
    labels[:, 16:32, :] = 3                    # exactly token row 1 of a 2x2 grid
    feats = torch.zeros(6, 16, 2, 2).half()
    feats[:, 0, 1, :] = 1.0                    # channel 0 marks the road row of tokens
    h1 = train_h0.fit(feats, labels, seed=1, epochs=60, bs=2, device="cpu")
    h2 = train_h0.fit(feats, labels, seed=1, epochs=60, bs=2, device="cpu")
    for a, b in zip(h1.state_dict().values(), h2.state_dict().values(), strict=True):
        assert torch.equal(a, b)
    s = train_h0.score(h1, feats, labels, ["urban"] * 3 + ["rural"] * 3)
    assert s["overall"]["road_iou"] > 0.5
    hm = train_h0.fit(feats, labels, seed=1, epochs=60, bs=2, device="cpu", loss="mix", iters=3)
    assert train_h0.score(hm, feats, labels, ["urban"] * 6)["overall"]["road_iou"] > 0.5
    cal = train_h0.calibration(h1, feats, labels)
    assert 0 <= cal["ece"] <= 1 and cal["mean_abs_logit"] > 0


def test_fit_logs_progress(capsys):
    feats = torch.zeros(6, 16, 2, 2).half()
    labels = torch.ones(6, 32, 32, dtype=torch.uint8)
    train_h0.fit(feats, labels, seed=1, epochs=40, bs=2, device="cpu", tag="probe")
    out = capsys.readouterr().out
    assert "H0_PROGRESS tag=probe step=100/120 loss=" in out


# --- W2 knobs: head=, grid_flip=, weights= (scripts/train_h0_w2.py) -----------------------------

def test_default_call_is_unchanged_by_the_new_knobs():
    """head=None, grid_flip=None, weights=None (the implicit defaults scripts/train_h0.py always uses)
    must reproduce exactly what fit() did before these knobs existed."""
    feats, labels = _tiny_batch()
    h1 = train_h0.fit(feats, labels, seed=1, epochs=20, bs=2, device="cpu")
    h2 = train_h0.fit(feats, labels, seed=1, epochs=20, bs=2, device="cpu",
                      head=None, grid_flip=None, weights=None)
    for a, b in zip(h1.state_dict().values(), h2.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_head_override_trains_the_given_module():
    feats, labels = _tiny_batch()
    big = H0HeadBig(16)
    before = {k: v.clone() for k, v in big.state_dict().items()}
    out = train_h0.fit(feats, labels, seed=1, epochs=5, bs=2, device="cpu", head=big)
    assert isinstance(out, H0HeadBig)
    assert any(not torch.equal(before[k], v) for k, v in out.state_dict().items())


def test_head_default_is_still_h0head():
    feats, labels = _tiny_batch()
    out = train_h0.fit(feats, labels, seed=1, epochs=2, bs=2, device="cpu")
    assert isinstance(out, H0Head)


def test_grid_flip_changes_training_on_an_asymmetric_batch():
    """The fixture's road row (token row 1 of a 2x2 grid) is not flip-invariant, so forcing every batch
    through a d4 element must give a different trained head than no augmentation, same seed."""
    feats, labels = _tiny_batch()
    plain = train_h0.fit(feats, labels, seed=1, epochs=30, bs=2, device="cpu")
    flipped = train_h0.fit(feats, labels, seed=1, epochs=30, bs=2, device="cpu",
                           grid_flip={"p": 1.0, "group": "d4"})
    assert any(not torch.equal(a, b) for a, b in
              zip(plain.state_dict().values(), flipped.state_dict().values(), strict=True))


def test_grid_flip_is_still_deterministic():
    feats, labels = _tiny_batch()
    h1 = train_h0.fit(feats, labels, seed=1, epochs=10, bs=2, device="cpu",
                      grid_flip={"p": 0.5, "group": "d4"})
    h2 = train_h0.fit(feats, labels, seed=1, epochs=10, bs=2, device="cpu",
                      grid_flip={"p": 0.5, "group": "d4"})
    for a, b in zip(h1.state_dict().values(), h2.state_dict().values(), strict=True):
        assert torch.equal(a, b)


def test_weights_zero_excludes_a_tile_exactly():
    """weights=[1, 0, ...] must draw tile 0 every time -- the same result as a dataset that is n copies
    of tile 0, since multinomial assigns tile 1+ zero probability (not just low probability)."""
    feats, labels = _tiny_batch()
    n = feats.shape[0]
    weights = torch.zeros(n)
    weights[0] = 1.0
    only0 = train_h0.fit(feats, labels, seed=1, epochs=5, bs=2, device="cpu", weights=weights)

    feats_rep = feats[0:1].repeat(n, 1, 1, 1)
    labels_rep = labels[0:1].repeat(n, 1, 1)
    repeated = train_h0.fit(feats_rep, labels_rep, seed=1, epochs=5, bs=2, device="cpu")
    for a, b in zip(only0.state_dict().values(), repeated.state_dict().values(), strict=True):
        assert torch.equal(a, b)
