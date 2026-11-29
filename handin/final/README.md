# EC523 Project A — final submission (looped road-segmentation refiner)

Inference only. One command turns an image or a folder of satellite tiles into road masks. Our own weights (head
H0, refiner) are in `weights/`. The frozen encoder is a public pretrained model that we use unchanged, so it is
not part of this package: `infer.py` downloads it once (about 1.2 GB, cached by `huggingface_hub`) or uses a copy
you pass with `--encoder-weights` (see "Encoder weights").

## Encoder weights

- Model: DINOv3 ViT-L/16 (timm `vit_large_patch16_dinov3.lvd1689m`), frozen. Download page (public, not gated):
  <https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m>, file `model.safetensors`. The exact revision
  is pinned in `weights/package.json` (`encoder.download`).
- Licence: the DINOv3 licence, <https://ai.meta.com/resources/models-and-libraries/dinov3-license>; a copy is in
  `LICENSE_encoder.txt`.
- `infer.py` takes the weights from, in this order: `--encoder-weights PATH` (your own copy of
  `model.safetensors`), `weights/encoder.safetensors` if present, else the download. Whatever the source, it
  stops unless every tensor matches the hash in `weights/package.json` (`encoder.tensors_sha256`): other
  weights are refused.
- No network (for example a cluster node)? Download `model.safetensors` from the page above on a machine that has
  one, copy it over and run `python infer.py ... --encoder-weights path/to/model.safetensors`. Without network
  and without that flag `infer.py` stops with a message naming the URL.

## Setup

```sh
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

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
| `--encoder-weights` | safetensors file with the frozen encoder weights (the Hugging Face `model.safetensors`); default: `weights/encoder.safetensors` if present, else a download |
| `--keep-features` | keep the temporary encoder features (`out/_features/`) |

## Output

- **`out/masks_K4/<id>.png`: the final masks** (after K = 4 refinement rounds; with `--steps K` the folder is
  `masks_K<K>/`). uint8, **1 = road, 0 = non-road**, same height and width as the input image.
  `<id>` is the image path relative to `--input` without its suffix (for a single image: its file name stem).
- `out/masks_K0/` .. `out/masks_K3/` (with `--all-rounds`): masks after 0 .. 3 rounds; `masks_K0` is the first
  guess y0 of H0. Round k equals a separate run with `--steps k` (the refiner never sees K).
- `out/probabilities_K<k>/<id>.npy` (with `--save-probs`): float32 road probability, same size.
- `out/run.json`: steps, which folder holds the final masks, device, encoder, recipe, weight hashes, parameter
  counts, timing, peak GPU memory.

## What runs

`weights/package.json` names the frozen encoder (timm model, input size, token grid) and the refiner recipe.

1. **Phase 1 (encoder):** each image is resized to 1024×1024 if needed, then the frozen pretrained encoder
   (see "Encoder weights"; `infer.py` stops if they cannot be found or downloaded or any tensor differs from the
   hash in `package.json`) gives one feature vector per 16×16 pixel block (a 64×64 grid). Features go to
   `out/_features/`; then the encoder is deleted and the GPU cache emptied, as staff advised. Phase 2 checks
   that every feature file is present and has the expected shape before it refines anything.
2. **Phase 2 (refiner):** our head H0 gives the first guess y0 (road logits). If the recipe reads the image
   (`rgb_readout`), the refiner's features are the encoder features plus the RGB tile rearranged onto the same
   grid (the image as a feature, allowed by the TA). The refiner builds its state z0 = initialize(f, y0), then
   runs exactly K updates (z, y) = step(f, z, y). Every update calls the same shared transformer core once
   (`submission/`); the refiner never receives K or a step index. The mask is sigmoid(y_K) ≥ 0.5, resized
   back to the input size if the input was not 1024×1024.

Hardware: one GPU with 48 GB is plenty. GPU memory use and time per image are recorded in `run.json`; the model
was trained on 1024×1024 tiles at about 0.3 m per pixel.

## Files

| File | Content |
|---|---|
| `infer.py` | the command above |
| `submission/` | the refiner (model.py: `build_refiner`; refiner.py, v2.py: layers) |
| `encoder.py`, `dinov2_core.py`, `encoders_common.py` | encoder E (loading, weight check, feature extraction) and head H0 |
| `weights/encoder.safetensors` | frozen pretrained encoder weights; only in packages built with the encoder bundled (otherwise downloaded, see above) |
| `weights/h0.safetensors` | head H0 weights |
| `weights/refiner.safetensors` | refiner weights (one checkpoint, one shared core) |
| `weights/package.json` | encoder description, tensor hash and download source, refiner recipe, source run and hashes |
| `LICENSE_encoder.txt` | licence of the pretrained encoder weights (always present when the encoder is a DINOv3 model) |
| `SHA256SUMS` | sha256 of every file in this folder |
