import sys

import pytest
import torch

from roadseg import data
from roadseg.losses import step_loss, targets


@pytest.fixture
def dls(monkeypatch):
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    monkeypatch.delitem(sys.modules, "dev_loss_split", raising=False)
    import dev_loss_split
    return dev_loss_split


def _tile(seed=0, n=1, hw=32):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 4, (n, hw, hw), generator=g)            # 0 ignore, 3 road
    labels[:, :, :4] = 3                                              # guarantee road and valid pixels
    logits = torch.randn(n, 1, hw, hw, generator=g) * 3
    gt, valid = targets(labels)
    return logits, gt, valid


def test_terms_sum_to_step_loss_total(dls):
    logits, gt, valid = _tile()
    t = dls.loss_terms(logits, gt, valid, 4, (1.0, 1.0, 0.5))
    assert t["bce"] > 0 and t["lovasz"] > 0 and t["cldice"] > 0
    assert t["bce"] + t["lovasz"] + t["cldice"] == pytest.approx(t["total"], rel=1e-5)
    assert t["total"] == pytest.approx(float(step_loss(logits, gt, valid, 4, (1.0, 1.0, 0.5))), rel=1e-6)


def test_terms_follow_loss_weights(dls):
    logits, gt, valid = _tile(1)
    a = dls.loss_terms(logits, gt, valid, 4, (1.0, 1.0, 0.5))
    b = dls.loss_terms(logits, gt, valid, 4, (2.0, 0.0, 1.0))
    assert b["bce"] == pytest.approx(2 * a["bce"], rel=1e-5)
    assert b["lovasz"] == 0.0
    assert b["cldice"] == pytest.approx(2 * a["cldice"], rel=1e-5)


def test_buckets_known_pixels_and_ignore_mask(dls):
    logits = torch.tensor([[[[5.0, -2.0], [-3.0, 4.0]]]])       # pred road: (0,0), (1,1)
    gt = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])             # road: (0,0), (0,1)
    valid = torch.tensor([[[[True, True], [True, False]]]])     # (1,1) ignored
    b = dls.logit_buckets(logits, gt, valid)
    assert b["ok"] == [8.0, 2]       # (0,0) tp |5|, (1,0) tn |-3|
    assert b["fn"] == [2.0, 1]       # (0,1)
    assert b["fp"] == [0.0, 0]       # the only false positive (1,1) is ignored
    assert dls.mean_abs_logit(b["fp"]) is None and dls.mean_abs_logit(b["ok"]) == 4.0


def test_buckets_cover_all_valid_pixels(dls):
    logits, gt, valid = _tile(2)
    b = dls.logit_buckets(logits, gt, valid)
    assert sum(v[1] for v in b.values()) == int(valid.sum())
    assert b["fp"][1] > 0 and b["fn"][1] > 0                    # liveness: both error buckets are populated


def test_top_share_concentrated_vs_even(dls):
    even = dls.top_share([1.0] * 20)
    assert even["n_top"] == 2 and even["share"] == pytest.approx(0.1)
    conc = dls.top_share([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert conc["share"] == 1.0 and conc["n_top"] == 1
    assert dls.top_share([-1.0, 0.5])["share"] is None           # no net increase
    assert dls.top_share([5.0, -3.0, 0.0, 0.0, 0.0])["share"] == pytest.approx(2.5)  # falls count against it


def test_compare_splits_by_domain(dls):
    def tile(i, dom, a, b):
        z = {t: 0.0 for t in dls.TERMS}
        return {"id": f"{dom}/{i}", "domain": dom,
                "ck": {"a": {"terms": {**z, "total": a}}, "b": {"terms": {**z, "total": b}}}}
    tiles = [tile(i, "urban", 1.0, 1.0) for i in range(10)] + [tile(i, "rural", 1.0, 3.0 if i == 0 else 1.0)
                                                              for i in range(10)]
    c = dls.compare(tiles, "a", "b")["total"]
    assert c["rural"]["share"] == 1.0 and c["urban"]["share"] is None
    assert c["overall"]["n"] == 20 and c["overall"]["share"] == 1.0   # 2 tiles carry the single +2
