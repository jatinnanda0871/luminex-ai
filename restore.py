"""
restore.py — Main CLI entry point.

DEFAULT BEHAVIOUR:
  - Auto-detects each image type (no --handler needed)
  - Auto-uses GPU if available, FP16 on Ampere+
  - upscale=1 (FAST path: face restoration only, no ESRGAN background)

For upscaling, pass --upscale 2 or --upscale 4 explicitly.

Usage:
    # Fast restore-only (default — recommended)
    python restore.py -i ./photos/ -o ./output/

    # 2x upscale
    python restore.py -i ./photos/ -o ./output/ --upscale 2

    # 4x upscale (highest quality)
    python restore.py -i ./photos/ -o ./output/ --upscale 4
"""
from __future__ import annotations
import argparse, logging, os, sys, time, warnings
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")

from utils.device     import get_device, recommend_tile, can_use_half, configure_torch_perf
from utils.classifier import classify
from utils.progress   import print_header, print_summary
from core.models      import warmup
from core.pipeline    import Pipeline
from handlers         import list_handlers, HandlerConfig

logging.basicConfig(level=logging.WARNING,         # suppress library noise
    format="%(levelname)s: %(message)s")
# Our own modules log at INFO — show only when --debug
_our_log = logging.getLogger("__main__")
log = logging.getLogger(__name__)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}


def collect_inputs(path: str) -> list[str]:
    p = Path(path)
    if p.is_file(): return [str(p)]
    if p.is_dir():
        return sorted(str(f) for f in p.iterdir()
                      if f.suffix.lower() in SUPPORTED_EXTS)
    raise FileNotFoundError(f"Not found: {path}")


def preview_classification(input_paths: list[str]) -> None:
    import cv2
    print("\n  Auto-classification preview:")
    print(f"  {'Image':<46} {'Resolution':<12} {'Handler':<10} {'Upscale':<8} Reason")
    print("  " + "─" * 110)
    for p in input_paths:
        img = cv2.imread(p)
        if img is None:
            print(f"  {Path(p).name:<46} ERROR"); continue
        r = classify(img)
        w, h = r.resolution
        print(f"  {Path(p).name:<46} {w}x{h:<7} {r.image_type.value:<10} "
              f"{r.suggested_upscale}x       {r.reason}")
    print()


def print_report(results, elapsed: float) -> None:
    """Detailed metrics report shown after the progress display finishes."""
    W = 72
    ok  = sum(1 for r in results if r.success)
    err = [r for r in results if not r.success]

    # Print failures if any
    if err:
        print(f"\n  {'─'*W}")
        for r in err:
            name = Path(r.input_path).name
            print(f"  ✗  {name}")
            print(f"     {r.error}")

    # Print metrics table
    has_metrics = any(r.comparison for r in results if r.success)
    if has_metrics:
        print(f"\n  {'─'*W}")
        print(f"  {'Metric':<20} {'Input':>10} {'Output':>10} {'Change':>10}")
        print(f"  {'─'*W}")
        for r in sorted(results, key=lambda x: x.input_path):
            if not r.success or not r.comparison: continue
            print(f"\n  {Path(r.input_path).name}  "
                  f"[{r.handler}  {r.effective_upscale}x  {r.elapsed_total:.1f}s]")
            for k, v in r.comparison.items():
                print(f"    {k:<20} {v}")

    print_summary(results, elapsed)


def main():
    ap = argparse.ArgumentParser(
        description="Image Restoration: Real-ESRGAN + GFPGAN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Tips:\n"
            "  --upscale 0  (default) AUTO: per-image based on resolution\n"
            "                  short edge >= 720 → restore-only (fast)\n"
            "                  short edge in [360, 720) → 2x upscale\n"
            "                  short edge < 360 → 4x upscale\n"
            "  --upscale 1  force restore-only on every image\n"
            "  --upscale 2  force 2x on every image\n"
            "  --upscale 4  force 4x on every image\n"
            "  --tile 0     no tiling (fastest, needs more VRAM)\n"
            "  --preview    show per-image classification only, exit\n"
        )
    )
    ap.add_argument("--input",   "-i", required=True)
    ap.add_argument("--output",  "-o", default="./output")
    ap.add_argument("--weights", "-w", default="./weights")
    ap.add_argument("--handler", "-H", default=None, choices=list_handlers())
    ap.add_argument("--upscale", "-s", type=int, default=0,
                    help="Output scale: 0=auto by resolution (default), "
                         "1=restore-only, 2=2x, 4=4x. "
                         "Auto upscales sub-HD images: short<360→4x, <720→2x, ≥720→1x.")
    ap.add_argument("--tile",    "-t", type=int, default=None,
                    help="ESRGAN tile size (default: auto). Use 0 to disable tiling.")
    ap.add_argument("--no-half",        action="store_true",
                    help="Disable FP16 (slower)")
    ap.add_argument("--face-weight",    type=float, default=0.3)
    ap.add_argument("--cpu",            action="store_true")
    ap.add_argument("--workers",        type=int, default=4)
    ap.add_argument("--prefetch",       type=int, default=3)
    ap.add_argument("--quality",        type=int, default=95)
    ap.add_argument("--preview",        action="store_true")
    ap.add_argument("--no-warmup",      action="store_true")
    ap.add_argument("--debug",          action="store_true",
                    help="Verbose timing logs (per-stage)")
    args = ap.parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
    else:
        for mod in ("core.pipeline", "core.models", "utils.classifier",
                    "handlers.portrait", "handlers.group",
                    "handlers.general", "handlers.screenshot"):
            logging.getLogger(mod).setLevel(logging.WARNING)

    configure_torch_perf()

    input_paths = collect_inputs(args.input)
    if not input_paths:
        print("No supported images found."); sys.exit(1)

    if args.preview:
        preview_classification(input_paths); return

    device = get_device(force_cpu=args.cpu)
    half   = (not args.no_half) and can_use_half(device)
    tile   = args.tile if args.tile is not None else recommend_tile(device, half=half)
    upscale_label = "auto" if args.upscale == 0 else f"{args.upscale}x"

    print_header(
        n_images=len(input_paths),
        device=str(device),
        fp16=half,
        upscale=upscale_label,
    )

    if args.handler:
        print(f"  Handler override: {args.handler}")

    cfg = HandlerConfig(
        weights_dir=args.weights, device=device, tile=tile, half=half,
        face_weight=args.face_weight, upscale=args.upscale,
        jpeg_quality=args.quality,
    )

    if not args.no_warmup:
        print(f"  Loading models...", end="", flush=True)
        warmup(args.weights, device, tile=tile, half=half)
        print(f"\r  Models ready.   ")

    pipe = Pipeline(
        cfg=cfg, handler_name=args.handler, output_dir=args.output,
        n_preprocess_workers=args.workers,
        n_postprocess_workers=args.workers,
        prefetch_depth=args.prefetch,
    )

    t0 = time.perf_counter()
    results = pipe.run(input_paths)
    print_report(results, time.perf_counter() - t0)


if __name__ == "__main__":
    main()
