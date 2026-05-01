from __future__ import annotations
import numpy as np, logging, time
from handlers.base import BaseHandler, HandlerConfig, suppress_stdout
from core.models import get_gfpgan
log = logging.getLogger(__name__)

class PortraitHandler(BaseHandler):
    name = "portrait"
    def __init__(self, cfg: HandlerConfig):
        super().__init__(cfg)
        if cfg.face_weight == 0.5:
            cfg.face_weight = 0.7
    def restore(self, img: np.ndarray) -> np.ndarray:
        use_bg = self.cfg.upscale > 1
        restorer = get_gfpgan(self.cfg.weights_dir, self.cfg.device,
            upscale=self.cfg.upscale, tile=self.cfg.tile,
            half=self.cfg.half, use_bg_upsampler=use_bg)
        with suppress_stdout():
            _, _, out = restorer.enhance(img, has_aligned=False,
                only_center_face=False, paste_back=True,
                weight=self.cfg.face_weight)
        return out
