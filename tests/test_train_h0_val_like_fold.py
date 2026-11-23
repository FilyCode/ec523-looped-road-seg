import json
import sys

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from scripts import train_h0_val_like_fold as hvlf  # noqa: E402


def test_combined_tiles_is_train_plus_holdout_only_components(tmp_path, monkeypatch):
    csv_path = tmp_path / "roadseg_v1.csv"
    csv_path.write_text(
        "split,domain,name,image,mask,image_sha256,mask_sha256\n"
        "train,rural,1.png,img,msk,sha,sha\n"
        "dev,rural,2.png,img,msk,sha,sha\n"
        "holdout,rural,3.png,img,msk,sha,sha\n"
        "holdout,rural,4.png,img,msk,sha,sha\n"
    )
    abutment_path = tmp_path / "abutment.json"
    # rural/2 (dev) abuts rural/3 (holdout): that component is mixed, excluded. rural/4 is isolated holdout.
    pairs = [{"a": "rural/2", "b": "rural/3", "dir": "h", "mad": 1.0}]
    abutment_path.write_text(json.dumps({"pairs": pairs}))

    tiles = hvlf.combined_tiles(csv_path, abutment_path)
    ids = sorted(hvlf.data.tile_id(t) for t in tiles)
    assert ids == ["rural/1", "rural/4"]
    assert all(t.split in ("train", "holdout") for t in tiles)


def test_bundled_baseline_uses_the_active_encoders_own_preprocess(tmp_path, monkeypatch):
    """D050: the bundled baseline must not hardcode dinov2's PREPROCESS/patch -- it must read whichever
    encoder module ae resolves to (T8's ROADSEG_ENCODER_MODULE redirect), so a redirected job's baseline
    is loadable by that encoder's own load_baseline (e.g. roadseg.encoders.side_v3l), not dinov2's."""
    from roadseg.encoders.dinov2 import H0Head

    channels = 8
    full_head = H0Head(channels)
    full_head_path = tmp_path / "head_val_like.safetensors"
    save_file({f"head.{n}": v.contiguous() for n, v in full_head.state_dict().items()},
              str(full_head_path))

    encoder_file = tmp_path / "encoder.safetensors"
    encoder_file.write_bytes(b"stand-in-encoder-bytes")

    class _StandInVit(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(1, 1)

    monkeypatch.setattr(hvlf.ae, "load_encoder", lambda device: _StandInVit())
    monkeypatch.setattr(hvlf.ae, "CHANNELS", channels)
    monkeypatch.setattr(hvlf.ae, "VIT_NAME", "stand-in-vit")
    monkeypatch.setattr(hvlf.ae, "IMG_SIZE", 1024)
    monkeypatch.setattr(hvlf.ae, "PATCH", 16, raising=False)
    monkeypatch.setattr(hvlf.ae, "PREPROCESS", "stand-in-preprocess")
    monkeypatch.setattr(hvlf.ae, "ENCODER_FILE", encoder_file)
    monkeypatch.setattr(hvlf.ae, "cache_key", lambda: object())
    monkeypatch.setattr(hvlf, "combined_tiles", lambda csv, abut: [])
    monkeypatch.setattr(hvlf, "load", lambda tiles, key: (torch.empty(0), torch.empty(0), []))
    monkeypatch.setattr(hvlf.data, "fold_of", lambda t: 0)
    monkeypatch.setattr(hvlf.train_h0, "fit", lambda f, lab, seed, tag: full_head)
    monkeypatch.setattr(hvlf.train_h0, "score", lambda head, f, lab, doms: {"overall": {"quality": 0.5}})
    monkeypatch.setattr(hvlf, "save_head", lambda tag, h, metadata=None: None)

    out_baseline = tmp_path / "baseline_val_like.safetensors"
    monkeypatch.setattr(sys, "argv", ["train_h0_val_like_fold.py", "--full-head", str(full_head_path),
                                      "--out-baseline", str(out_baseline)])
    hvlf.main()

    with safe_open(str(out_baseline), "pt") as f:
        meta = f.metadata()
    assert meta["preprocess"] == "stand-in-preprocess"  # not dinov2's own PREPROCESS
    assert meta["patch"] == "16"  # not dinov2's hardcoded 14
    assert meta["vit_name"] == "stand-in-vit" and meta["img_size"] == "1024"
