"""DINOv3-L/16 counterpart of `roadseg.active_encoder` (T8 side-track, D035/KL-125: the 5-epoch H0
screen passed the switch bar; this module lets the full refiner + K-curve be re-run on it without
touching the shipped DINOv2 recipe). Mirrors `active_encoder`'s public interface so
`roadseg.encoder_select` can redirect every consumer to this module via ROADSEG_ENCODER_MODULE.

Does not reuse `dinov2.encode`/`dinov2.DinoAdapter`/`dinov2.save_baseline`/`dinov2.load_baseline_file`:
those hardcode patch=14 (`g = img_size // 14`) and the DINOv2 `PREPROCESS` string into the baseline's
metadata regardless of what's passed in -- both wrong for a patch-16 model at 1024px. Uses
`roadseg.encoders.common` (patch size read from the model/caller) instead, and its own PREPROCESS tag.
"""
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from roadseg import cache, data, paths
from roadseg.encoders import common, dinov2

NAME = "dinov3_l16_1024"
VIT_NAME = "vit_large_patch16_dinov3.lvd1689m"
IMG_SIZE = 1024
PATCH = 16
CHANNELS = 1024
GRID = 64
PREPROCESS = "resize1024_bilinear_aa_imagenet_bf16_fp16_patch16"

# Team-readable weights root (Philipp, 24 Nov: nobody else could read, train, evaluate or package a
# DINOv3-L model while this pointed at a personal directory). Same convention as active_encoder.py's
# own WEIGHTS_DIR. The DINOv3 licence permits this redistribution with the licence file alongside the
# weights (staff answer, DECISIONS.md, commit b926544).
WEIGHTS_DIR = paths.TEAM / "weights" / NAME
ENCODER_FILE = WEIGHTS_DIR / "encoder.safetensors"
BASELINE_FILE = WEIGHTS_DIR / "baseline_h0_v1.safetensors"


def h0_file(tag):
    """tag: 'fold0', 'fold1' (out-of-fold heads) or 'mix' (H0', refiner loss)."""
    return WEIGHTS_DIR / f"h0_{tag}.safetensors"


def cache_key():
    return cache.CacheKey(NAME, data.sha256(ENCODER_FILE), PREPROCESS)


def load_encoder(device):
    return common.build(VIT_NAME, IMG_SIZE, ENCODER_FILE, device)


def encode(enc, rgb):
    return common.encode_any(enc, rgb, IMG_SIZE, patch=PATCH)


class _Adapter(nn.Module):
    """Patch-16 counterpart of `dinov2.DinoAdapter`: same forward contract (rgb -> (f, logits)),
    grid check against PATCH instead of the hardcoded 14."""

    def __init__(self, vit, head, img_size):
        super().__init__()
        self.vit, self.head, self.img_size = vit, head, int(img_size)
        self.feature_channels = vit.embed_dim

    def forward(self, rgb):
        if rgb.shape[-1] != rgb.shape[-2] or rgb.shape[-1] % 16:
            raise ValueError("Adapter expects square inputs with side divisible by 16")
        if rgb.shape[-1] // 16 != self.img_size // PATCH:
            raise ValueError(
                f"Input side {rgb.shape[-1]} does not match encoder grid {self.img_size // PATCH}")
        f = common.encode_any(self.vit, rgb, self.img_size, patch=PATCH)
        return f, dinov2.h0_logits(self.head, f, rgb.shape[-2:])


def save_baseline(head):
    vit = load_encoder("cpu")
    tensors = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in head.cpu().state_dict().items()})
    meta = {"vit_name": VIT_NAME, "img_size": str(IMG_SIZE), "patch": str(PATCH),
            "encoder_sha256": data.sha256(ENCODER_FILE), "preprocess": PREPROCESS}
    save_file(tensors, str(BASELINE_FILE), metadata=meta)


def save_baseline_file(path, head, extra_meta, vit=None):
    """`save_baseline` to any `path`, with `extra_meta` added to its metadata (vit_name, img_size, patch,
    encoder_sha256, preprocess). scripts/screen.py writes the per-fold CV eval baselines with it, so
    `load_baseline` accepts them (dinov2.save_baseline would stamp DINOv2's preprocess and no patch).
    `vit` defaults to load_encoder("cpu"). ValueError if extra_meta would override one of those keys."""
    meta = {"vit_name": VIT_NAME, "img_size": str(IMG_SIZE), "patch": str(PATCH),
            "encoder_sha256": data.sha256(ENCODER_FILE), "preprocess": PREPROCESS}
    clash = sorted(set(meta) & set(extra_meta))
    if clash:
        raise ValueError(f"extra_meta may not override the encoder metadata keys {clash}")
    vit = load_encoder("cpu") if vit is None else vit
    tensors = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in head.cpu().state_dict().items()})
    save_file(tensors, str(path), metadata={**meta, **{k: str(v) for k, v in extra_meta.items()}})


def load_baseline(path, device):
    with safe_open(str(path), "pt") as f:
        meta = f.metadata()
    if meta.get("preprocess") != PREPROCESS:
        raise ValueError(f"Baseline preprocess {meta.get('preprocess')!r} != {PREPROCESS!r}")
    sd = load_file(str(path), device="cpu")
    vit = dinov2.build_vit(meta["vit_name"], int(meta["img_size"]))
    vit.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("vit.")}, strict=True)
    # head_class (D058): H0HeadStd's state_dict is byte-identical to H0Head's by design (dinov2.py), so
    # the tensors alone can't say which one trained this file -- metadata must (absent = H0Head, every
    # file saved before D058).
    head_cls = {"plain": dinov2.H0Head, "std": dinov2.H0HeadStd}[meta.get("head_class", "plain")]
    head = head_cls(vit.embed_dim)
    head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")}, strict=True)
    model = _Adapter(vit, head, int(meta["img_size"])).to(device).eval()
    model.requires_grad_(False)
    return model
