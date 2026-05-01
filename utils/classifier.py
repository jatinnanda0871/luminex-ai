"""
utils/classifier.py
====================
Fully automatic image-type classifier. Zero user input needed.

Detection strategy (no external model downloads required):
  1. Frontal face cascade  (primary, reliable)
  2. Profile face cascade  (supplement, catches tilted/side faces)
  3. Horizontally-flipped profile  (catches faces looking the other way)
  4. Image-level signals  (noise, sharpness, aspect ratio)

Classification logic:
  PORTRAIT   — 1 dominant frontal face (>=10% image area)
  GROUP      — 2+ frontal faces, OR multiple total faces, OR 1 small face
  GENERAL    — no faces detected at any threshold

All classifier instances are thread-local (CascadeClassifier is NOT thread-safe).
"""
from __future__ import annotations
import threading, os, cv2, numpy as np
from dataclasses import dataclass
from enum import Enum

_tl = threading.local()


class ImageType(Enum):
    PORTRAIT = "portrait"
    GROUP    = "group"
    GENERAL  = "general"


@dataclass
class ClassifyResult:
    image_type:          ImageType
    confidence:          str       # "high" / "medium" / "low"
    reason:              str
    n_frontal_faces:     int
    n_total_faces:       int
    max_face_area_pct:   float
    total_face_area_pct: float
    noise_est:           float
    sharpness:           float
    is_blurry:           bool
    resolution:          tuple
    suggested_upscale:   int = 1   # 1, 2, or 4 — based on resolution tier

    def summary(self) -> str:
        return (f"type={self.image_type.value}  conf={self.confidence}  "
                f"reason='{self.reason}'  frontal={self.n_frontal_faces}  "
                f"total={self.n_total_faces}  max_face={self.max_face_area_pct:.1f}%  "
                f"noise={self.noise_est:.1f}  sharp={self.sharpness:.0f}")


def _get_cascades():
    if not hasattr(_tl, "frontal"):
        base = cv2.data.haarcascades
        _tl.frontal = cv2.CascadeClassifier(os.path.join(base, "haarcascade_frontalface_alt2.xml"))
        _tl.profile = cv2.CascadeClassifier(os.path.join(base, "haarcascade_profileface.xml"))
    return _tl.frontal, _tl.profile


def _detect_frontal(eq, casc, min_size):
    for min_n in [5, 3, 2]:
        faces = casc.detectMultiScale(eq, 1.05, min_n, cv2.CASCADE_SCALE_IMAGE, min_size)
        if len(faces) > 0:
            return [tuple(f) for f in faces]
    return []


def _detect_profile(eq, casc, min_size, img_w):
    found = []
    pf = casc.detectMultiScale(eq, 1.05, 2, 0, min_size)
    if len(pf) > 0: found.extend([tuple(f) for f in pf])
    pf2 = casc.detectMultiScale(cv2.flip(eq, 1), 1.05, 2, 0, min_size)
    if len(pf2) > 0: found.extend([(img_w-x-w, y, w, h) for x,y,w,h in pf2])
    return found


def _iou(a, b):
    ax,ay,aw,ah = a; bx,by,bw,bh = b
    ix = max(0, min(ax+aw,bx+bw)-max(ax,bx))
    iy = max(0, min(ay+ah,by+bh)-max(ay,by))
    inter = ix*iy; union = aw*ah+bw*bh-inter
    return inter/max(union,1)


def _dedup(boxes, thresh=0.3):
    if len(boxes) <= 1: return boxes
    keep, used = [], [False]*len(boxes)
    for i in range(len(boxes)):
        if used[i]: continue
        keep.append(boxes[i])
        for j in range(i+1, len(boxes)):
            if not used[j] and _iou(boxes[i], boxes[j]) > thresh:
                used[j] = True
    return keep


def detect_faces(img_bgr):
    """Returns (frontal_faces, all_faces) each as list of (x,y,w,h)."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    eq   = cv2.equalizeHist(gray)
    min_size = (max(20, w//25), max(20, h//25))
    fc, pc = _get_cascades()
    frontal = _detect_frontal(eq, fc, min_size)
    profile = _detect_profile(eq, pc, min_size, w)
    all_faces = _dedup(frontal + profile)
    return frontal, all_faces


def classify(img_bgr) -> ClassifyResult:
    """
    Fully automatic classification — no user input required.
    Returns PORTRAIT, GROUP, or GENERAL based on face detection + image signals.
    Thread-safe.
    """
    h, w = img_bgr.shape[:2]
    img_area = w * h

    frontal, all_faces = detect_faces(img_bgr)
    n_frontal = len(frontal)
    n_total   = len(all_faces)

    max_frontal_pct = max((fw*fh/img_area*100 for _,_,fw,fh in frontal), default=0.0)
    total_area_pct  = sum(fw*fh for _,_,fw,fh in frontal) / img_area * 100

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    noise_est = float(np.std(gray - cv2.GaussianBlur(gray,(5,5),0)))
    sharpness = float(np.var(cv2.Laplacian(gray, cv2.CV_32F)))

    # ── Decision tree ─────────────────────────────────────────────────────────
    if n_frontal == 1 and max_frontal_pct >= 10.0:
        itype, conf = ImageType.PORTRAIT, "high"
        reason = f"1 dominant frontal face ({max_frontal_pct:.1f}% area)"
    elif n_frontal >= 2:
        itype, conf = ImageType.GROUP, "high"
        reason = f"{n_frontal} frontal faces detected"
    elif n_total >= 2:
        itype, conf = ImageType.GROUP, "medium"
        reason = f"{n_total} faces total (frontal={n_frontal}, profile={n_total-n_frontal})"
    elif n_total == 1:
        itype, conf = ImageType.PORTRAIT, "medium"
        reason = f"1 face ({max_frontal_pct:.1f}% area)"
    else:
        itype, conf = ImageType.GENERAL, "high"
        reason = "no faces detected → general handler"

    # ── Resolution-based upscale suggestion ─────────────────────────────────
    # Policy: bring sub-HD images up to roughly HD on the short edge.
    #   short edge >= 720           → upscale 1 (already HD or better)
    #   short edge in [360, 720)    → upscale 2 (→ HD-ish)
    #   short edge < 360            → upscale 4 (very small source)
    short_edge = min(w, h)
    if short_edge >= 1500:
        suggested_upscale = 1.1
    elif short_edge >= 720:
        suggested_upscale = 2
    elif short_edge >= 360:
        suggested_upscale = 2
    else:
        suggested_upscale = 4

    return ClassifyResult(
        image_type=itype, confidence=conf, reason=reason,
        n_frontal_faces=n_frontal, n_total_faces=n_total,
        max_face_area_pct=max_frontal_pct, total_face_area_pct=total_area_pct,
        noise_est=noise_est, sharpness=sharpness, is_blurry=sharpness < 200,
        resolution=(w, h),
        suggested_upscale=suggested_upscale,
    )
