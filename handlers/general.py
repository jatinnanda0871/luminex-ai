from __future__ import annotations
import numpy as np, logging
from handlers.base import BaseHandler, HandlerConfig, suppress_stdout
from core.models import get_esrgan
log = logging.getLogger(__name__)

class GeneralHandler(BaseHandler):
    name = "general"
    def restore(self, img: np.ndarray) -> np.ndarray:
        if self.cfg.upscale <= 1:
            return img
        upsampler = get_esrgan(self.cfg.weights_dir, self.cfg.device,
            tile=self.cfg.tile, half=self.cfg.half)
        with suppress_stdout():
            out, _ = upsampler.enhance(img, outscale=self.cfg.upscale)
        return out
