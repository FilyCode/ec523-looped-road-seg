import json
import subprocess
import sys
from collections import Counter

import pytest

from roadseg import abutment

REPO = abutment.__file__.rsplit("/roadseg/", 1)[0]


def _graph(sizes_by_domain):
    """Chains of tiles: one component per size, ids f"{domain}/{c}_{i}"; returns (domain_of, pairs)."""
    domain_of, pairs = {}, []
    for dom, sizes in sizes_by_domain.items():
        for c, n in enumerate(sizes):
            ids = [f"{dom}/{c}_{i}" for i in range(n)]
            domain_of.update(dict.fromkeys(ids, dom))
            pairs += list(zip(ids[:-1], ids[1:], strict=True))
    return domain_of, pairs


SIZES = {"rural": [9, 7, 6, 5, 4, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1],
         "urban": [6, 5, 4, 3, 3, 2, 2, 1, 1, 1, 1, 1]}  # rural 50 = 5 x 10, urban 30 = 5 x 6


def test_every_tile_one_fold_and_no_component_straddles():
    domain_of, pairs = _graph(SIZES)
    fold = abutment.cv_folds(domain_of, pairs, k=5, seed=3)
    assert set(fold) == set(domain_of)
    assert set(fold.values()) == set(range(5))
    assert abutment.straddling(fold, pairs) == []


def test_balanced_answer_is_found_within_one_tile_per_domain():
    domain_of, pairs = _graph(SIZES)
    for seed in range(5):
        fold = abutment.cv_folds(domain_of, pairs, k=5, seed=seed)
        n = Counter((fold[t], d) for t, d in domain_of.items())
        for dom, target in (("rural", 10), ("urban", 6)):
            got = [n[(k, dom)] for k in range(5)]
            assert max(abs(g - target) for g in got) <= 1, (seed, dom, got)


def test_same_seed_same_folds_different_seed_different_folds():
    domain_of, pairs = _graph({"rural": [3] * 10 + [1] * 20, "urban": [2] * 10})
    a = abutment.cv_folds(domain_of, pairs, k=5, seed=1)
    assert a == abutment.cv_folds(dict(reversed(list(domain_of.items()))), list(reversed(pairs)), k=5, seed=1)
    assert a != abutment.cv_folds(domain_of, pairs, k=5, seed=2)


def test_refuses_k_below_two_unknown_ids_and_too_few_components():
    domain_of, pairs = _graph({"rural": [2, 2, 2]})
    with pytest.raises(ValueError, match="k must be"):
        abutment.cv_folds(domain_of, pairs, k=1, seed=0)
    with pytest.raises(ValueError, match="not in domain_of"):
        abutment.cv_folds(domain_of, pairs + [("rural/0_0", "urban/x")], k=2, seed=0)
    with pytest.raises(ValueError, match="components"):
        abutment.cv_folds(domain_of, pairs, k=4, seed=0)


def test_script_writes_the_fold_file_on_the_real_split(tmp_path):
    """End to end on the real split and pairs (no images are read; about a second)."""
    out = tmp_path / "cv.json"
    r = subprocess.run([sys.executable, f"{REPO}/scripts/cv_folds.py", "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rec = json.loads(out.read_text())
    assert rec["k"] == 5 and rec["scheme"] == "cv5_v1"
    assert len(rec["folds"]) == sum(row["n"] for row in rec["balance"]) == rec["n_tiles"] > 0
    assert rec["straddling_pairs"] == 0
    assert "CV_FOLDS_DONE" in r.stdout
