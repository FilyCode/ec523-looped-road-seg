# EC523 Project A — midway submission (looped road-segmentation refiner)

Inference only. One command turns an image or a folder of satellite tiles into road masks.

## Setup

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The frozen DINOv2 encoder (about 350 MB) is downloaded from the Hugging Face Hub by `timm` on the first run
and cached (`HF_HOME` sets the cache folder). If `weights/encoder.safetensors` is present, no download happens.
Either way `infer.py` checks every encoder tensor against `weights/encoder_tensors.sha256`, the hash of the
copy the model was trained with, and stops if they differ.

## Run

```sh
python infer.py --input path/to/images --output out          # folder, searched recursively; GPU if available
python infer.py --input path/to/tile.png --output out         # a single image
python infer.py --input path/to/images --output out --steps 2 --device cpu --save-probs
```

| Option | Meaning |
|---|---|
| `--input` | one image (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`) or a folder of them |
| `--output` | output folder; created, must be empty if it exists |
| `--steps K` | refinement steps, 0–8 (default 4). 0 returns the first guess y0 of our head H0 |
| `--device` | `cuda` (default when available) or `cpu` |
| `--all-rounds` | also write the masks after every earlier round (`masks_K0/` .. `masks_K<K-1>/`), from the same run |
| `--save-probs` | also write the float32 road probability per image (`probabilities_K<k>/<id>.npy`) |
| `--keep-features` | keep the temporary encoder features (`out/_features/`) |

## Output

- **`out/masks_K4/<id>.png`: the final masks** (after K = 4 refinement rounds; with `--steps K` the folder is
  `masks_K<K>/`). uint8, **1 = road, 0 = non-road**, same height and width as the input image.
  `<id>` is the image path relative to `--input` without its suffix (for a single image: its file name stem).
- `out/masks_K0/` .. `out/masks_K3/` (with `--all-rounds`): masks after 0 .. 3 rounds; `masks_K0` is the first
  guess y0 of H0. Round k equals a separate run with `--steps k` (the refiner never sees K).
- `out/probabilities_K<k>/<id>.npy` (with `--save-probs`): float32 road probability, same size.
- `out/run.json`: steps, which folder holds the final masks, device, weight hashes, parameter counts, timing, peak GPU memory.

## What runs

1. **Phase 1 (encoder):** each image is resized to 1024×1024 if needed, then the frozen pretrained DINOv2-B/14
   encoder (input 896 px) gives one 768-d feature vector per 16×16 pixel block (a 64×64 grid). Features go to
   `out/_features/`; then the encoder is deleted and the GPU cache emptied, as staff advised. Phase 2 asserts
   that every feature file is present (and has the 64×64 grid) before it refines anything.
2. **Phase 2 (refiner):** our head H0 gives the first guess y0 (road logits). The refiner builds its state
   z0 = initialize(f, y0), then runs exactly K updates (z, y) = step(f, z, y). Every update calls the same shared
   transformer core once (`submission/`); the refiner never receives K or a step index. The mask is
   sigmoid(y_K) ≥ 0.5, resized back to the input size if the input was not 1024×1024.

Hardware: one GPU with 48 GB is plenty. GPU memory use and time per image are recorded in `run.json`; the model was
trained on 1024×1024 tiles at about 0.3 m per pixel.

## Files

| File | Content |
|---|---|
| `infer.py` | the command above |
| `submission/` | the refiner (model.py: `build_refiner`; refiner.py, v2.py: layers) |
| `dinov2_encoder.py`, `dinov2_core.py` | encoder E and head H0 |
| `weights/refiner.safetensors` | refiner weights (about 1.7M parameters, shared core about 1.5M) |
| `weights/h0.safetensors` | head H0 weights (about 1.0M parameters) |
| `weights/encoder_tensors.sha256` | hash of the encoder weights the model expects |
| `SHA256SUMS` | sha256 of every file in this folder |
