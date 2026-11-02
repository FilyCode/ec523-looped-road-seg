import sys

import pytest

from roadseg import data


@pytest.fixture
def n1(monkeypatch):
    monkeypatch.syspath_prepend(str(data.REPO / "scripts"))
    monkeypatch.delitem(sys.modules, "n1_leak", raising=False)
    import n1_leak
    return n1_leak


def test_groups_by_fold_of_abutting_train_tiles(n1):
    fold = {"a": 0, "b": 1, "c": 0, "d": 0, "e": 1}
    pairs = [("a", "b"), ("c", "d"), ("e", "dev/9")]   # e abuts only a non-Train tile
    assert n1.groups(fold, pairs) == {"a": "cross", "b": "cross", "c": "same_only", "d": "same_only",
                                      "e": "none"}


def test_cross_wins_over_a_same_fold_neighbour(n1):
    assert n1.groups({"a": 0, "b": 0, "c": 1}, [("a", "b"), ("a", "c")])["a"] == "cross"


def test_empty_group_has_no_score(n1):
    from metrics import Counts
    assert n1.summary(Counts(), 0) == {"n": 0}
