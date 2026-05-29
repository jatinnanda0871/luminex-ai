"""
core/models.py — Singleton model registry with shared bg_upsampler.

KEY FIXES:
  1. GFPGAN doesn't honour a half= flag — we manually call .half() on the
     submodule after load. But its enhance() method always creates the face
     input tensor in FP32 (float32=True is hardcoded in utils.py line 120).
     That causes: "Input type (float) and bias type (c10::Half) should be same."
     Fix: monkey-patch enhance() to cast the input tensor to match the
     model's actual dtype (self.gfpgan.dtype) right before the forward pass.
  2. RLock (reentrant) prevents deadlock — get_gfpgan() calls get_esrgan().
  3. Single shared ESRGAN instance across all handlers.
"""
from __future__ import annotations
import threading, logging, types
import torch
from pathlib import Path

log = logging.getLogger(__name__)

_lock   = threading.RLock()
_loaded: dict = {}


def _weights(name: str, weights_dir: str) -> str:
    p = str(Path(weights_dir) / name)
    if not Path(p).exists():
        raise FileNotFoundError(f"Weight file not found: {p}")
    return p


# ── FP16-safe GFPGAN enhance patch ───────────────────────────────────────────

def _make_fp16_safe_enhance(original_enhance, model_dtype: torch.dtype):
    """
    Return a wrapped enhance() that casts the face input tensor to match
    the model weights dtype before the forward pass, then casts output back.

    This fixes: "Input type (float) and bias type (c10::Half) should be same"
    which happens because GFPGANer.enhance() always builds tensors in FP32
    but we've converted the model weights to FP16.
    """
    def _patched_enhance(self, img, has_aligned=False, only_center_face=False,
                         paste_back=True, weight=0.5):

        # Intercept the forward call inside the loop by temporarily replacing
        # self.gfpgan with a thin wrapper that auto-casts its input.
        original_gfpgan = self.gfpgan

        class _AutoCastWrapper(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self._inner = inner

            def forward(self, x, **kwargs):
                # Cast input to model's dtype, run, cast output back to float32
                x = x.to(dtype=model_dtype)
                out = self._inner(x, **kwargs)
                # out may be a tuple (output, _)
                if isinstance(out, (list, tuple)):
                    return (out[0].float(), *out[1:])
                return out.float()

        self.gfpgan = _AutoCastWrapper(original_gfpgan)
        try:
            result = original_enhance(
                self, img,
                has_aligned=has_aligned,
                only_center_face=only_center_face,
                paste_back=paste_back,
                weight=weight,
            )
        finally:
            # Always restore, even on exception
            self.gfpgan = original_gfpgan

        return result

    return _patched_enhance


def _patch_gfpgan_for_half(inst) -> None:
    """
    Convert model weights to FP16 and patch enhance() to auto-cast tensors.
    Safe to call multiple times (checks if already patched).
    """
    if getattr(inst, "_half_patched", False):
        return

    try:
        inst.gfpgan = inst.gfpgan.half()
        model_dtype = torch.float16

        original_enhance = inst.enhance.__func__          # unbound method
        patched = _make_fp16_safe_enhance(original_enhance, model_dtype)
        # Bind as instance method so self is passed correctly
        inst.enhance = types.MethodType(patched, inst)
        inst._half_patched = True
        log.info("GFPGAN: weights → FP16, enhance() patched for auto-cast.")
    except Exception as e:
        log.warning(f"GFPGAN FP16 patch failed, staying FP32: {e}")


# ── Model loaders ─────────────────────────────────────────────────────────────

def get_esrgan(weights_dir: str, device: torch.device,
               tile: int = 0, half: bool = True):
    """Single shared RealESRGANer instance."""
    key = "esrgan_singleton"
    with _lock:
        if key not in _loaded:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
            log.info(f"Loading Real-ESRGAN x4plus  tile={tile} half={half}")
            rrdb = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64,
                           num_block=23, num_grow_ch=32, scale=4)
            _loaded[key] = RealESRGANer(
                scale=4,
                model_path=_weights("RealESRGAN_x4plus.pth", weights_dir),
                model=rrdb,
                tile=tile, tile_pad=10, pre_pad=0,
                half=half, device=device,
            )
            log.info("Real-ESRGAN ready.")
    return _loaded[key]


def get_gfpgan(weights_dir: str, device: torch.device,
               upscale: int = 2, tile: int = 0,
               half: bool = True, use_bg_upsampler: bool = True):
    """
    GFPGANer with shared ESRGAN bg_upsampler.
    FP16 patch applied when half=True and device=cuda.
    """
    key = f"gfpgan_{upscale}_{use_bg_upsampler}_{half}"
    with _lock:
        if key not in _loaded:
            from gfpgan.utils import GFPGANer
            log.info(f"Loading GFPGAN v1.4  upscale={upscale} half={half}")
            bg_up = (
                get_esrgan(weights_dir, device, tile, half)
                if use_bg_upsampler else None
            )
            inst = GFPGANer(
                model_path=_weights("GFPGANv1_4.pth", weights_dir),
                upscale=upscale, arch="clean", channel_multiplier=2,
                bg_upsampler=bg_up, device=device,
            )
            if half and device.type == "cuda":
                _patch_gfpgan_for_half(inst)
            _loaded[key] = inst
            log.info("GFPGAN ready.")
    return _loaded[key]


def warmup(weights_dir: str, device: torch.device,
           tile: int = 0, half: bool = True,
           prime_kernels: bool = True) -> None:
    """Pre-load all models and optionally prime CUDA kernels."""
    import numpy as np, contextlib, io
    get_esrgan(weights_dir, device, tile, half)
    get_gfpgan(weights_dir, device, upscale=2, tile=tile,
               half=half, use_bg_upsampler=True)
    log.info("All models loaded.")

    if prime_kernels and device.type == "cuda":
        log.info("Priming CUDA kernels...")
        try:
            dummy = (np.random.rand(512, 512, 3) * 255).astype(np.uint8)
            with contextlib.redirect_stdout(io.StringIO()):
                _loaded["esrgan_singleton"].enhance(dummy, outscale=2)
            torch.cuda.synchronize()
            log.info("Kernels primed.")
        except Exception as e:
            log.warning(f"Kernel priming skipped: {e}")
