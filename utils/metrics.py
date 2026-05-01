"""
utils/metrics.py — Perceptual image quality metrics.

All comparisons are done at the INPUT image resolution so metrics
are apples-to-apples regardless of upscale factor.
"""
from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class ImageMetrics:
    sharpness:     float   # Laplacian variance — higher = sharper
    colorfulness:  float   # Hasler-Süsstrunk colorfulness score
    brightness:    float   # mean luminance (0-255)
    saturation:    float   # mean HSV saturation (0-255)
    contrast_rms:  float   # RMS contrast
    oversat_pct:   float   # % bright pixels (V≥50) with S > 220

    def report(self, label: str = "") -> str:
        tag = f"[{label}] " if label else ""
        return (f"{tag}sharp={self.sharpness:.0f}  color={self.colorfulness:.1f}  "
                f"bright={self.brightness:.1f}  sat={self.saturation:.1f}  "
                f"oversat={self.oversat_pct:.2f}%")


def compute(img_bgr: np.ndarray,
            ref_shape: Optional[tuple] = None) -> ImageMetrics:
    """
    Compute perceptual metrics.
    If ref_shape given, resize img to that shape first (for output vs input compare).
    """
    if ref_shape is not None:
        rh, rw = ref_shape[:2]
        if img_bgr.shape[:2] != (rh, rw):
            img_bgr = cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_LANCZOS4)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    s, v = hsv[:, :, 1], hsv[:, :, 2]

    # Sharpness
    lap       = cv2.Laplacian(gray, cv2.CV_32F)
    sharpness = float(np.var(lap))

    # Colorfulness (Hasler & Süsstrunk 2003)
    r = img_bgr[:, :, 2].astype(float)
    g = img_bgr[:, :, 1].astype(float)
    b = img_bgr[:, :, 0].astype(float)
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2) +
        0.3 * np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2)
    )

    # Brightness & contrast
    mu           = float(np.mean(gray))
    contrast_rms = float(np.sqrt(np.mean((gray - mu) ** 2)))

    # Oversaturation (only in non-dark pixels)
    bm      = v >= 50
    oversat = float(np.mean(s[bm] > 220) * 100) if bm.any() else 0.0

    return ImageMetrics(
        sharpness=sharpness,
        colorfulness=colorfulness,
        brightness=mu,
        saturation=float(np.mean(s)),
        contrast_rms=contrast_rms,
        oversat_pct=oversat,
    )


def compare(m_in: ImageMetrics, m_out: ImageMetrics) -> dict[str, str]:
    def d(a: float, b: float) -> str:
        pct = (b - a) / max(abs(a), 1e-6) * 100
        sign = "+" if pct >= 0 else ""
        return f"{a:.1f} → {b:.1f}  ({sign}{pct:.1f}%)"

    return {
        "sharpness":    d(m_in.sharpness,    m_out.sharpness),
        "colorfulness": d(m_in.colorfulness, m_out.colorfulness),
        "brightness":   d(m_in.brightness,   m_out.brightness),
        "saturation":   d(m_in.saturation,   m_out.saturation),
        "contrast_rms": d(m_in.contrast_rms, m_out.contrast_rms),
        "oversat%":     f"{m_in.oversat_pct:.3f}% → {m_out.oversat_pct:.3f}%",
    }


def make_comparison_image(img_in: np.ndarray, img_out: np.ndarray,
                           label_in: str = "ORIGINAL",
                           label_out: str = "RESTORED",
                           height: int = 900) -> np.ndarray:
    """Create a side-by-side comparison image at a fixed display height."""
    def fit(im: np.ndarray) -> np.ndarray:
        h, w = im.shape[:2]
        return cv2.resize(im, (int(w * height / h), height),
                          interpolation=cv2.INTER_LANCZOS4)

    left  = fit(img_in)
    right = fit(img_out)
    sep   = np.full((height, 6, 3), 150, dtype=np.uint8)
    comp  = np.hstack([left, sep, right])

    font, sc, tk = cv2.FONT_HERSHEY_DUPLEX, 0.9, 2
    for text, xo in [(label_in, 8), (label_out, left.shape[1] + 14)]:
        (_, fh), _ = cv2.getTextSize(text, font, sc, tk)
        cv2.putText(comp, text, (xo + 1, fh + 11), font, sc, (0, 0, 0),       tk + 1)
        cv2.putText(comp, text, (xo,     fh + 10), font, sc, (255, 255, 255),  tk)

    return comp
