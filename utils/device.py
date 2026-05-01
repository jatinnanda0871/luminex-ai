"""
utils/device.py — GPU/CPU device management with global perf settings.
"""
import torch
import logging

log = logging.getLogger(__name__)


def configure_torch_perf() -> None:
    """
    Apply global PyTorch performance settings.
    Call ONCE at startup before any model loading.
    """
    # cuDNN auto-tunes the best kernel for the actual input shapes seen.
    # Adds ~1s warmup but saves 10-30% per inference after that.
    torch.backends.cudnn.benchmark = True

    # We're running pure inference — no need for autograd state.
    torch.set_grad_enabled(False)

    # TF32 — Ampere (RTX 30xx+) speedup for FP32 matmul without quality loss.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def get_device(force_cpu: bool = False) -> torch.device:
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        props = torch.cuda.get_device_properties(0)
        vram_mb = props.total_memory // 1024 ** 2
        log.info(f"GPU: {props.name}  VRAM: {vram_mb} MB  "
                 f"Compute: sm_{props.major}{props.minor}")
        return dev
    log.warning("CUDA not available — running on CPU (will be slow)")
    return torch.device("cpu")


def recommend_tile(device: torch.device, half: bool = True) -> int:
    """
    Optimal ESRGAN tile size for the given device.

    Larger tile = fewer forward passes = faster, but more VRAM.
    tile=0 means no tiling (whole image in one pass — fastest).

    RTX 3050 4 GB / FP16 budget (per ESRGAN forward pass):
        ~  640 × 640 input tile fits comfortably
        ~  900 × 900 input tile maxes the card
        > 900       OOM risk

    With FP32 (--no-half), halve the budget.
    """
    if device.type == "cpu":
        return 256
    vram = torch.cuda.get_device_properties(0).total_memory // 1024 ** 2
    factor = 1.0 if half else 0.55

    # Returned values are tile sizes; tile=0 means "process whole image"
    if vram >= 12000:
        return 0          # 12+ GB: no tiling needed for any reasonable input
    if vram >= 8000:
        return int(800 * factor)
    if vram >= 6000:
        return int(700 * factor)
    if vram >= 4000:
        return int(640 * factor)   # RTX 3050: 640 fp16, 350 fp32
    return 384


def can_use_half(device: torch.device) -> bool:
    """FP16 is safe and fast on Ampere (RTX 30xx) and later."""
    if device.type != "cuda":
        return False
    return torch.cuda.get_device_properties(0).major >= 7   # Volta+
