"""Frozen DINOv2 encoder E + small head H0, behind the staff baseline-adapter contract.

forward(rgb [B,3,H,W] in [0,1]) -> (features [B,C,H/16,W/16], logits [B,1,H,W]).
encode() is the ONLY feature path: the cache builder and the adapter both call it, so
cached training features equal predict-time features.
"""
import timm
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

PREPROCESS = "resize896_bilinear_aa_imagenet_bf16_fp16"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_vit(name="vit_base_patch14_dinov2.lvd142m", img_size=896, pretrained=False):
    return timm.create_model(name, pretrained=pretrained, img_size=img_size)


def encode(vit, rgb, img_size):
    mean = rgb.new_tensor(MEAN).view(1, 3, 1, 1)
    std = rgb.new_tensor(STD).view(1, 3, 1, 1)
    x = F.interpolate(rgb, size=(img_size, img_size), mode="bilinear", align_corners=False, antialias=True)
    x = (x - mean) / std
    with torch.autocast(rgb.device.type, dtype=torch.bfloat16, enabled=rgb.device.type == "cuda"):
        t = vit.forward_features(x)
    t = t[:, vit.num_prefix_tokens:]
    g = img_size // 14
    f = t.transpose(1, 2).reshape(rgb.shape[0], -1, g, g)
    return f.half().float()


class H0Head(nn.Sequential):
    def __init__(self, c):
        super().__init__(nn.Conv2d(c, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
                         nn.Conv2d(128, 128, 3, padding=1), nn.GroupNorm(8, 128), nn.GELU(),
                         nn.Conv2d(128, 1, 1))


class H0HeadBig(nn.Sequential):
    """W2 "slightly bigger head" variant (spec's own suggested size): 3 convs at 256 channels instead of
    H0Head's 2 at 128. Experiment-only (scripts/train_h0_w2.py); H0Head itself stays the production head."""

    def __init__(self, c):
        super().__init__(nn.Conv2d(c, 256, 3, padding=1), nn.GroupNorm(8, 256), nn.GELU(),
                         nn.Conv2d(256, 256, 3, padding=1), nn.GroupNorm(8, 256), nn.GELU(),
                         nn.Conv2d(256, 256, 3, padding=1), nn.GroupNorm(8, 256), nn.GELU(),
                         nn.Conv2d(256, 1, 1))


class H0HeadStd(H0Head):
    """W2 "per-tile feature standardisation" variant (H4, docs/H0_ENCODER_TASKS.md): InstanceNorm
    (affine=False, no learnable parameters) over the token grid before H0Head's own conv stack,
    removing each tile's own per-channel mean/scale offset -- the IBN-Net-style fix for tile-level
    appearance shift. Applied functionally in `forward`, not as a registered submodule, specifically so
    this class's `state_dict()` stays byte-identical to `H0Head`'s own (same keys, same shapes) --
    every existing loader that hardcodes `H0Head(c)` then `load_state_dict(sd)` (train_refiner.py's
    `_frozen_head`, side_v3l.py's `load_baseline`, this module's own `load_baseline_file`) must be told
    which class a given file was trained with (metadata `head_class`, D058) rather than infer it from
    the tensors, since the tensors alone cannot distinguish the two architectures."""

    def forward(self, x):
        return super().forward(F.instance_norm(x))


def h0_logits(head, f, out_hw):
    return F.interpolate(head(f), size=tuple(out_hw), mode="bilinear", align_corners=False)


class DinoAdapter(nn.Module):
    def __init__(self, vit, head, img_size):
        super().__init__()
        self.vit, self.head, self.img_size = vit, head, int(img_size)
        self.feature_channels = vit.embed_dim

    def forward(self, rgb):
        if rgb.shape[-1] != rgb.shape[-2] or rgb.shape[-1] % 16:
            raise ValueError("Adapter expects square inputs with side divisible by 16")
        if rgb.shape[-1] // 16 != self.img_size // 14:
            raise ValueError(f"Input side {rgb.shape[-1]} does not match encoder grid {self.img_size // 14}")
        f = encode(self.vit, rgb, self.img_size)
        return f, h0_logits(self.head, f, rgb.shape[-2:])


def save_baseline(path, vit, head, meta):
    tensors = {f"vit.{k}": v.contiguous() for k, v in vit.state_dict().items()}
    tensors.update({f"head.{k}": v.contiguous() for k, v in head.state_dict().items()})
    save_file(tensors, str(path), metadata={**{k: str(v) for k, v in meta.items()}, "preprocess": PREPROCESS})


def load_baseline_file(path, device):
    from safetensors import safe_open
    with safe_open(str(path), "pt") as f:
        meta = f.metadata()
    if meta.get("preprocess") != PREPROCESS:
        raise ValueError(f"Baseline preprocess {meta.get('preprocess')!r} != {PREPROCESS!r}")
    sd = load_file(str(path), device="cpu")
    vit = build_vit(meta["vit_name"], int(meta["img_size"]))
    vit.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("vit.")}, strict=True)
    # head_class (D058): see side_v3l.load_baseline's identical fix -- H0HeadStd's state_dict is
    # byte-identical to H0Head's by design, so the metadata alone can tell them apart.
    head_cls = {"plain": H0Head, "std": H0HeadStd}[meta.get("head_class", "plain")]
    head = head_cls(vit.embed_dim)
    head.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("head.")}, strict=True)
    model = DinoAdapter(vit, head, int(meta["img_size"])).to(device).eval()
    model.requires_grad_(False)
    return model
