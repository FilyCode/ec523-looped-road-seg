"""One safetensors file per tile: tensor 'f' (fp16 [C,h,w]) + metadata that a reader checks."""
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from roadseg.data import tile_id


@dataclass(frozen=True)
class CacheKey:
    encoder: str
    weights_sha256: str
    preprocess: str


class CacheMismatch(ValueError):
    pass


def path_for(root, key, tile, variant="clean"):
    enc_dir = f"{key.encoder}-{key.weights_sha256[:12]}"
    return Path(root) / enc_dir / variant / tile.split / f"{tile_id(tile)}.safetensors"


def write(path, f, key, image_sha256):
    if f.dtype != torch.float16:
        raise ValueError(f"Cache stores fp16 only, got {f.dtype}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({"f": f.contiguous().cpu()}, str(tmp), metadata={**asdict(key), "image_sha256": image_sha256})
    tmp.replace(path)


def read(path, key, image_sha256):
    with safe_open(str(path), "pt") as fh:
        meta = fh.metadata()
        expected = {**asdict(key), "image_sha256": image_sha256}
        bad = {k: (meta.get(k), v) for k, v in expected.items() if meta.get(k) != v}
        if bad:
            raise CacheMismatch(f"{path}: {bad}")
        return fh.get_tensor("f")
