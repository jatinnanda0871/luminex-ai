# Image Restorer — Production Pipeline

Real-ESRGAN + GFPGAN with auto image-type detection and **auto-upscale for sub-HD images**.

## Auto upscale policy

When you don't pass `--upscale`, each image is examined and upscaled based on its short edge:

| Short edge | Decision | Reason |
|---|---|---|
| ≥ 720 px | **1×** (restore only) | already HD, just clean it up |
| 360–719 px | **2×** (upscale) | sub-HD → bring to HD |
| < 360 px | **4×** (upscale) | very small → max upscale |

Override with `--upscale 1` (force restore-only on every image) or `--upscale 4`
(force 4x on every image) when you want uniform behaviour.

## ⚡ Speed Tiers (RTX 3050)

| Mode | Per image (1500px source) | Use when |
|---|---|---|
| `--upscale 1` | **~1-3 sec** | Photo already HD+ |
| `--upscale 2` | ~5-8 sec | Sub-HD photo, want HD output |
| `--upscale 4` | ~10-15 sec | Tiny source, want max quality |

Default `--upscale 0` = auto, picks the right mode per image.

## Install

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Weights (place in `weights/`)

| File | Size |
|------|------|
| RealESRGAN_x4plus.pth | 64 MB |
| GFPGANv1_3.pth | 333 MB |
| detection_Resnet50_Final.pth | 105 MB |
| parsing_parsenet.pth | 82 MB |

```bash
mkdir -p gfpgan/weights
cp weights/detection_Resnet50_Final.pth weights/parsing_parsenet.pth gfpgan/weights/
```

## Usage

```bash
# Default: auto-handler + auto-upscale per image
python restore.py -i ./photos/ -o ./output/

# Preview classifier + upscale decisions for each image (no processing)
python restore.py -i ./photos/ --preview

# Force a specific upscale on all images
python restore.py -i ./photos/ --upscale 1   # restore only, never upscale
python restore.py -i ./photos/ --upscale 2   # 2x on all
python restore.py -i ./photos/ --upscale 4   # 4x on all

# See per-stage timing
python restore.py -i one.jpg --debug

# Benchmark throughput on your hardware
python benchmark.py -i ./photos/
```

## What's new in v5

- **Auto-upscale for sub-HD images** — the classifier now reports `suggested_upscale`
  based on resolution, and the pipeline applies it per-image when `--upscale 0` (default)
- Each output's metadata records the actual upscale factor used (`effective_upscale`)
- `--upscale N` (N>0) acts as a floor: a 200×300 image with `--upscale 1` still gets
  upgraded to 4x because at that size restore-only doesn't make sense

## What was slow before, what's fixed (v4 changes still apply)

- **Default `upscale=auto`** — most photos skip ESRGAN entirely (HD+)
- **Manual `.half()` on GFPGAN** — actually uses FP16 now (library doesn't natively)
- **`tile=0`** by default — single forward pass when image fits VRAM
- **cuDNN benchmark + TF32 + `inference_mode()`**
- **Shared ESRGAN instance** between handlers and as GFPGAN's bg_upsampler
- **CUDA kernel priming** in warmup

