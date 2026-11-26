"""DINOv3-L/16 encoded at 2048 px and area-pooled back to the 64x64 grid (W10 full-loop test of the W9b
input-resolution pilot, scripts/res_pilot.py --encoder dinov3l, job 8944347). Mirrors `side_v3l`'s public
interface so `roadseg.encoder_select` redirects every consumer here via
ROADSEG_ENCODER_MODULE=roadseg.encoders.side_v3l_2048.

Same encoder weights file as `side_v3l` (ENCODER_FILE points at it, no copy): timm's DINOv3 has no absolute
pos_embed (RoPE, dynamic_img_size), so the 1024 px weights load strictly into a model built at 2048 px
(res_pilot.py build_encoder; tests/test_res_pilot.py). encode = common.encode_any at 2048 px (128x128 token
grid) then avg_pool2d(k=2) to 64x64, the pilot's pool_to_grid; the pooled map gets the same half().float()
round trip as every other encode path, so cached features equal predict-time features.

Distinct NAME, PREPROCESS and WEIGHTS_DIR: the cache dir (NAME-<weights sha12>), the cache key, the bundled
baseline and the H0 head files never collide with side_v3l's 1024 px ones, and load_baseline refuses a
baseline whose preprocess or img_size is not this module's (a 1024 px baseline is never silently loaded).
"""
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from roadseg import cache, data, paths
from roadseg.encoders import common, dinov2, side_v3l

NAME = "dinov3_l16_2048p"
VIT_NAME = side_v3l.VIT_NAME
IMG_SIZE = 2048
PATCH = side_v3l.PATCH
POOL = 2                                   # avg_pool2d kernel and stride: 128x128 tokens -> 64x64
CHANNELS = side_v3l.CHANNELS
GRID = IMG_SIZE // PATCH // POOL           # 64 = 1024 px tile // 16, the fixed feature-grid contract
PREPROCESS = "resize2048_bilinear_aa_imagenet_bf16_fp16_patch16_avgpool2_fp16"

WEIGHTS_DIR = paths.TEAM / "weights" / NAME                 # heads and bundled baselines of this module
ENCODER_FILE = side_v3l.ENCODER_FILE                         # shared with side_v3l, never copied
BASELINE_FILE = WEIGHTS_DIR / "baseline_h0_v1.safetensors"


def h0_file(tag):
    """tag: 'fold0', 'fold1' (out-of-fold heads) or 'mix' (H0', refiner loss)."""
    return WEIGHTS_DIR / f"h0_{tag}.safetensors"


def cache_key():
    return cache.CacheKey(NAME, data.sha256(ENCODER_FILE), PREPROCESS)


def load_encoder(device):
    return common.build(VIT_NAME, IMG_SIZE, ENCODER_FILE, device)


def out_grid(img_size):
    """Feature grid after pooling for an encoder built at img_size; ValueError unless it divides evenly."""
    if img_size % (PATCH * POOL):
        raise ValueError(f"img_size {img_size} is not a multiple of patch {PATCH} x pool {POOL}")
    return img_size // PATCH // POOL


def encode_at(vit, rgb, img_size):
    """common.encode_any at img_size (token grid img_size // PATCH), area-pooled by POOL, fp16 round trip."""
    out_grid(img_size)
    f = common.encode_any(vit, rgb, img_size, patch=PATCH)
    return F.avg_pool2d(f, kernel_size=POOL, stride=POOL).half().float()


def encode(enc, rgb):
    return encode_at(enc, rgb, IMG_SIZE)


class _Adapter(nn.Module):
    """Staff baseline-adapter contract (rgb -> (f, logits)), like side_v3l._Adapter, with the grid check
    against the pooled grid: a 1024 px tile gives 64x64 features although the ViT runs at 2048 px."""

    def __init__(self, vit, head, img_size):
        super().__init__()
        self.vit, self.head, self.img_size = vit, head, int(img_size)
        self.grid = out_grid(self.img_size)
        self.feature_channels = vit.embed_dim

    def forward(self, rgb):
        if rgb.shape[-1] != rgb.shape[-2] or rgb.shape[-1] % 16:
            raise ValueError("Adapter expects square inputs with side divisible by 16")
        if rgb.shape[-1] // 16 != self.grid:
            raise ValueError(f"Input side {rgb.shape[-1]} does not match pooled encoder grid {self.grid}")
        f = encode_at(self.vit, rgb, self.img_size)
        return f, dinov2.h0_logits(self.head, f, rgb.shape[-2:])


def save_baseline(head):
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    vit = load_encoder("cpu")
    tensors = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in head.cpu().state_dict().items()})
    meta = {"vit_name": VIT_NAME, "img_size": str(IMG_SIZE), "patch": str(PATCH), "pool": str(POOL),
            "encoder_sha256": data.sha256(ENCODER_FILE), "preprocess": PREPROCESS}
    save_file(tensors, str(BASELINE_FILE), metadata=meta)


def load_baseline(path, device):
    with safe_open(str(path), "pt") as f:
        meta = f.metadata() or {}
    if meta.get("preprocess") != PREPROCESS:
        raise ValueError(f"Baseline preprocess {meta.get('preprocess')!r} != {PREPROCESS!r}")
    if meta.get("img_size") != str(IMG_SIZE):
        raise ValueError(f"Baseline img_size {meta.get('img_size')!r} != {IMG_SIZE}")
    sd = load_file(str(path), device="cpu")
    vit = dinov2.build_vit(meta["vit_name"], IMG_SIZE)
    vit.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("vit.")}, strict=True)
    head = dinov2.H0Head(vit.embed_dim)
    head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")}, strict=True)
    model = _Adapter(vit, head, IMG_SIZE).to(device).eval()
    model.requires_grad_(False)
    return model
