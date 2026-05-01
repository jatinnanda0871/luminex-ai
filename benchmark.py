"""
benchmark.py — Measure throughput on your hardware.

Runs the pipeline twice on the same images to:
  1) Cold run: include model loading + cudnn auto-tune
  2) Warm run: steady-state per-image throughput

Usage:
    python benchmark.py --input ./photos/
    python benchmark.py --input ./photos/ --no-half --tile 400
"""
from __future__ import annotations
import argparse, logging, os, sys, time, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")

import torch

from utils.device     import get_device, recommend_tile, can_use_half, configure_torch_perf
from core.models      import warmup
from core.pipeline    import Pipeline
from handlers         import HandlerConfig

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")


def main():
    ap = argparse.ArgumentParser(description="Benchmark image restoration throughput")
    ap.add_argument("--input",    "-i", required=True)
    ap.add_argument("--weights",  "-w", default="./weights")
    ap.add_argument("--tile",     "-t", type=int, default=None)
    ap.add_argument("--no-half",         action="store_true")
    ap.add_argument("--cpu",             action="store_true")
    ap.add_argument("--workers",         type=int, default=4)
    ap.add_argument("--runs",            type=int, default=2,
                    help="Runs after warmup (default: 2)")
    args = ap.parse_args()

    configure_torch_perf()
    device = get_device(force_cpu=args.cpu)
    half   = (not args.no_half) and can_use_half(device)
    tile   = args.tile if args.tile is not None else recommend_tile(device, half=half)

    print("\n" + "═"*60)
    print(f"  BENCHMARK")
    print("═"*60)
    print(f"  Device : {device}")
    print(f"  FP16   : {half}")
    print(f"  Tile   : {tile or 'NO TILING (whole image)'}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"  GPU    : {props.name}  ({props.total_memory//1024**2} MB)")
    print()

    from pathlib import Path
    SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    p = Path(args.input)
    paths = ([str(p)] if p.is_file()
             else sorted(str(f) for f in p.iterdir() if f.suffix.lower() in SUPPORTED))
    if not paths:
        print("No images found"); return

    cfg = HandlerConfig(weights_dir=args.weights, device=device,
                        tile=tile, half=half, upscale=2)

    out_dir = "/tmp/bench_out"
    os.makedirs(out_dir, exist_ok=True)

    print("─"*60)
    print(f"  Cold run  (includes model load + CUDA auto-tune)...")
    t0 = time.perf_counter()
    warmup(args.weights, device, tile=tile, half=half)
    cold_load = time.perf_counter() - t0
    print(f"    Model load + warmup: {cold_load:.1f}s")

    pipeline = Pipeline(cfg=cfg, output_dir=out_dir,
                        n_preprocess_workers=args.workers,
                        n_postprocess_workers=args.workers)

    t0 = time.perf_counter()
    pipeline.run(paths)
    cold_run = time.perf_counter() - t0
    print(f"    First pass ({len(paths)} images): {cold_run:.1f}s "
          f"= {cold_run/len(paths):.2f}s/image")

    print("─"*60)
    print(f"  Warm runs ({args.runs} × {len(paths)} images)...")
    times = []
    for i in range(args.runs):
        t0 = time.perf_counter()
        pipeline.run(paths)
        dt = time.perf_counter() - t0
        times.append(dt)
        print(f"    Run {i+1}: {dt:.1f}s = {dt/len(paths):.2f}s/image")

    avg = sum(times) / len(times)
    print()
    print("═"*60)
    print(f"  STEADY-STATE THROUGHPUT")
    print("═"*60)
    print(f"  Per-image avg : {avg/len(paths):.2f}s")
    print(f"  Throughput    : {len(paths)/avg*60:.1f} images/min  "
          f"= {len(paths)/avg*3600:.0f} images/hr")
    print()

    if device.type == "cuda":
        peak = torch.cuda.max_memory_allocated() // 1024**2
        print(f"  Peak VRAM     : {peak} MB")
    print()


if __name__ == "__main__":
    main()
