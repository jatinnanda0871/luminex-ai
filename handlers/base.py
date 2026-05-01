"""
handlers/base.py — Abstract base class for all image handlers.
"""
from __future__ import annotations
import io, sys, contextlib
import numpy as np
import torch
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class HandlerConfig:
    weights_dir:      str
    device:           torch.device
    tile:             int   = 0
    half:             bool  = True
    face_weight:      float = 0.5
    upscale:          int   = 1
    jpeg_quality:     int   = 95


@contextlib.contextmanager
def suppress_stdout():
    """
    Silence print() calls made by realesrgan/gfpgan during inference.
    Those libraries print tile-progress lines directly to sys.stdout which
    breaks ANSI cursor positioning in our progress display.
    stderr is left untouched so real errors still surface.
    """
    with contextlib.redirect_stdout(io.StringIO()):
        yield


class BaseHandler(ABC):
    name: str = "base"

    def __init__(self, cfg: HandlerConfig):
        self.cfg = cfg

    @abstractmethod
    def restore(self, img_bgr: np.ndarray) -> np.ndarray:
        ...

    def description(self) -> str:
        return (f"{self.__class__.__name__}("
                f"upscale={self.cfg.upscale}x, "
                f"tile={self.cfg.tile or 'none'}, "
                f"half={self.cfg.half})")
