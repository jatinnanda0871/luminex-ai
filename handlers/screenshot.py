from __future__ import annotations
import cv2, numpy as np, logging
from handlers.base import BaseHandler, HandlerConfig, suppress_stdout
from core.models import get_gfpgan
log = logging.getLogger(__name__)

class ScreenshotHandler(BaseHandler):
    name = "screenshot"
    def restore(self, img: np.ndarray) -> np.ndarray:
        use_bg = self.cfg.upscale > 1
        restorer = get_gfpgan(self.cfg.weights_dir, self.cfg.device,
            upscale=self.cfg.upscale, tile=self.cfg.tile,
            half=self.cfg.half, use_bg_upsampler=use_bg)
        gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
        noise = float(__import__('numpy').std(gray - cv2.GaussianBlur(gray,(5,5),0)))
        if noise > 8:
            img = cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
        weight = min(self.cfg.face_weight, 0.4)
        with suppress_stdout():
            _, _, out = restorer.enhance(img, has_aligned=False,
                only_center_face=False, paste_back=True, weight=weight)
        return out
