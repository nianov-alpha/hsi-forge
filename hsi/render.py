"""Turn hyperspectral cubes into viewable RGB previews and spectral plots."""
from __future__ import annotations
import io
import base64
import numpy as np
from PIL import Image


def default_rgb_bands(wavelengths: np.ndarray):
    """Pick bands closest to 640/550/460 nm; fall back to spread indices."""
    wl = np.asarray(wavelengths, float)
    if wl.min() <= 460 and wl.max() >= 640:
        return [int(np.argmin(np.abs(wl - t))) for t in (640, 550, 460)]
    B = wl.size
    return [int(B * 0.7), int(B * 0.5), int(B * 0.25)]


def _stretch(band: np.ndarray, p_lo=2, p_hi=98) -> np.ndarray:
    lo, hi = np.percentile(band, [p_lo, p_hi])
    if hi - lo < 1e-8:
        hi = lo + 1e-8
    return np.clip((band - lo) / (hi - lo), 0, 1)


def composite_png(cube: np.ndarray, bands, p_lo=2, p_hi=98) -> str:
    """Return a base64 PNG (data URI body) of a 3-band composite with stretch."""
    r, g, b = [int(x) for x in bands]
    B = cube.shape[2]
    r, g, b = min(r, B - 1), min(g, B - 1), min(b, B - 1)
    rgb = np.stack([_stretch(cube[:, :, r], p_lo, p_hi),
                    _stretch(cube[:, :, g], p_lo, p_hi),
                    _stretch(cube[:, :, b], p_lo, p_hi)], axis=2)
    arr = (rgb * 255).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def spectrum_at(cube: np.ndarray, x: int, y: int) -> list:
    """Return the reflectance spectrum at fractional coords x,y in [0,1]."""
    h, w = cube.shape[:2]
    iy = int(np.clip(round(y * (h - 1)), 0, h - 1))
    ix = int(np.clip(round(x * (w - 1)), 0, w - 1))
    return [float(v) for v in cube[iy, ix, :]]
