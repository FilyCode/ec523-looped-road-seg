import torch

from roadseg import train_h0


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
