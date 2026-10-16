import json

import torch

from scripts import memory_profile as mp


def test_crop_batch_takes_top_left_token_grid_and_matching_labels():
    f = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(2, 3, 8, 8)
    lab = torch.arange(2 * 128 * 128).reshape(2, 128, 128)
    fc, lc = mp.crop_batch(f, lab, 64)                      # 64 px -> 4 tokens of 16 px
    assert fc.shape == (2, 3, 4, 4) and lc.shape == (2, 64, 64)
    assert torch.equal(fc, f[:, :, :4, :4]) and torch.equal(lc, lab[:, :64, :64])
    fc, lc = mp.crop_batch(f, lab, 128)                     # full tile: untouched
    assert fc.shape == f.shape and lc.shape == lab.shape


def test_cpu_smoke_rows_for_both_sizes_peak_not_measured(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert mp.main(["--cpu-smoke", "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert res["mode"] == "cpu_smoke" and len(res["git_head"]) == 40
    rows = res["rows"]
    assert [(r["size"], r["steps"]) for r in rows] == [(32, 6), (32, 4), (64, 6), (64, 4)]
    for r in rows:
        assert r["batch"] == 8 and r["state"] == "no_cuda" and r["peak_gib"] is None   # not 0
        assert r["feature_grid"] == [r["size"] // 16] * 2 and r["label_hw"] == [r["size"]] * 2
    text = capsys.readouterr().out
    assert "MEMPROF size=32 steps=6 batch=8 peak_gib=not_measured" in text
    assert text.strip().endswith("MEMPROF_DONE")
