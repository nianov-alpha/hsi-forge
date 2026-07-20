"""HSI-Forge enhancement engine: a modular all-in-one restoration pipeline.

Each stage is independently toggleable so the UI can show the contribution of
every step. The design draws on established HSI restoration methods:

  1. dead-pixel repair   -> spatial inpainting of zero / saturated pixels
  2. destriping          -> per-column moment matching (push-broom stripe removal)
  3. low-rank denoising  -> SVD spectral-subspace projection + edge-preserving
                            spatial smoothing of the score images (the HSI
                            signal lives in a low-dimensional subspace, so
                            noise outside the top-k components is discarded)
  4. super-resolution    -> iterative back-projection inside the low-rank
                            subspace (coupled spatial upsampling)
  5. contrast            -> CLAHE on the luminance component, spectrum-preserving

The pipeline runs stages in the order above; every stage receives and returns
a float32 (H, W, B) cube.
"""
from __future__ import annotations
import time
import numpy as np
from scipy.ndimage import (gaussian_filter, median_filter, zoom,
                           uniform_filter)


# --------------------------------------------------------------------------- #
# Stage 1: dead-pixel / dead-line repair
# --------------------------------------------------------------------------- #
def repair_dead(cube: np.ndarray) -> np.ndarray:
    out = cube.copy()
    # A pixel is "dead" if its whole spectrum is ~0 (dropout) or clips high.
    spec_energy = out.sum(axis=2)
    dead = spec_energy < 1e-4
    if not dead.any():
        return out
    for b in range(out.shape[2]):
        band = out[:, :, b]
        med = median_filter(band, size=3)
        band[dead] = med[dead]
        out[:, :, b] = band
    return out


# --------------------------------------------------------------------------- #
# Stage 2: destriping (column moment matching)
# --------------------------------------------------------------------------- #
def destripe(cube: np.ndarray, smooth: float = 6.0) -> np.ndarray:
    out = cube.copy()
    for b in range(out.shape[2]):
        band = out[:, :, b]
        col_mean = band.mean(axis=0)
        col_std = band.std(axis=0) + 1e-6
        # target = spatially smooth version of the per-column statistics
        tgt_mean = gaussian_filter(col_mean, smooth, mode="nearest")
        tgt_std = gaussian_filter(col_std, smooth, mode="nearest")
        band = (band - col_mean[None, :]) / col_std[None, :]
        band = band * tgt_std[None, :] + tgt_mean[None, :]
        out[:, :, b] = band
    return np.clip(out, 0.0, None).astype(np.float32)


# --------------------------------------------------------------------------- #
# Shared helper: low-rank spectral subspace via SVD
# --------------------------------------------------------------------------- #
def _subspace(cube: np.ndarray, k: int):
    h, w, B = cube.shape
    X = cube.reshape(-1, B).astype(np.float64)
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean
    # economy SVD; V rows are spectral basis vectors
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = int(max(1, min(k, Vt.shape[0])))
    basis = Vt[:k]                       # (k, B)
    scores = Xc @ basis.T                # (H*W, k)
    return scores.reshape(h, w, k), basis, mean, (h, w, B)


def _bilateral(img: np.ndarray, sigma_s: float, sigma_r: float,
               iters: int = 2) -> np.ndarray:
    """Fast separable-ish edge-preserving smoothing (domain transform style)."""
    out = img.astype(np.float64)
    for _ in range(iters):
        blur = gaussian_filter(out, sigma_s)
        diff = out - blur
        w = np.exp(-(diff ** 2) / (2 * sigma_r ** 2))
        out = blur + w * diff
    return out


# --------------------------------------------------------------------------- #
# Stage 3: low-rank + spatial denoising
# --------------------------------------------------------------------------- #
def denoise(cube: np.ndarray, k: int = 12, strength: float = 1.0) -> np.ndarray:
    scores, basis, mean, (h, w, B) = _subspace(cube, k)
    sigma_r = np.array([scores[:, :, i].std() for i in range(scores.shape[2])])
    sigma_r = np.maximum(sigma_r, 1e-3)
    for i in range(scores.shape[2]):
        # denoise leading components lightly, trailing (noisier) ones harder
        w_factor = 0.6 + 0.9 * (i / max(1, scores.shape[2] - 1))
        scores[:, :, i] = _bilateral(
            scores[:, :, i],
            sigma_s=1.2 * strength,
            sigma_r=sigma_r[i] * 0.5 / (w_factor),
        )
    X = scores.reshape(-1, scores.shape[2]) @ basis + mean
    return np.clip(X.reshape(h, w, B), 0.0, None).astype(np.float32)


# --------------------------------------------------------------------------- #
# Stage 4: super-resolution (iterative back-projection in low-rank subspace)
# --------------------------------------------------------------------------- #
def super_resolve(cube: np.ndarray, factor: int = 2, k: int = 12,
                  iters: int = 8, blur_sigma: float = 0.8) -> np.ndarray:
    if factor <= 1:
        return cube
    scores, basis, mean, (h, w, B) = _subspace(cube, k)
    H, W = h * factor, w * factor
    up = np.zeros((H, W, scores.shape[2]), np.float64)
    for i in range(scores.shape[2]):
        lr = scores[:, :, i]
        hr = zoom(lr, (factor, factor), order=3)          # bicubic init
        for _ in range(iters):
            # simulate the sensor: blur then downsample
            sim = gaussian_filter(hr, blur_sigma)
            sim_lr = sim[::factor, ::factor]
            sim_lr = sim_lr[:h, :w]
            residual = lr - sim_lr
            res_up = zoom(residual, (factor, factor), order=1)
            res_up = res_up[:H, :W]
            hr = hr + 0.7 * res_up                        # back-project
        up[:, :, i] = hr
    X = up.reshape(-1, up.shape[2]) @ basis + mean
    return np.clip(X.reshape(H, W, B), 0.0, None).astype(np.float32)


# --------------------------------------------------------------------------- #
# Stage 5: spectrum-preserving contrast enhancement (CLAHE on luminance)
# --------------------------------------------------------------------------- #
def _clahe(img: np.ndarray, tiles: int = 8, clip: float = 3.0,
           bins: int = 256) -> np.ndarray:
    h, w = img.shape
    lo, hi = np.percentile(img, [1, 99])
    if hi - lo < 1e-8:
        return img
    norm = np.clip((img - lo) / (hi - lo), 0, 1)
    q = np.floor(norm * (bins - 1)).astype(int)
    th, tw = max(1, h // tiles), max(1, w // tiles)
    out = np.zeros_like(norm)
    for ty in range(0, h, th):
        for tx in range(0, w, tw):
            block = q[ty:ty + th, tx:tx + tw]
            hist = np.bincount(block.ravel(), minlength=bins).astype(np.float64)
            # clip-limit and redistribute (the "CL" in CLAHE)
            climit = clip * block.size / bins
            excess = np.maximum(hist - climit, 0).sum()
            hist = np.minimum(hist, climit) + excess / bins
            cdf = np.cumsum(hist)
            cdf /= (cdf[-1] + 1e-9)
            out[ty:ty + th, tx:tx + tw] = cdf[block]
    return gaussian_filter(out, 1.0) * (hi - lo) + lo


def enhance_contrast(cube: np.ndarray, clip: float = 3.0) -> np.ndarray:
    lum = cube.mean(axis=2)
    new_lum = _clahe(lum, clip=clip)
    gain = (new_lum + 1e-4) / (lum + 1e-4)
    out = cube * gain[:, :, None]                 # scale spectrum uniformly
    return np.clip(out, 0.0, None).astype(np.float32)


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #
DEFAULT_PIPELINE = {
    "repair": True,
    "destripe": True,
    "denoise": True,
    "super_resolution": True,
    "contrast": True,
}


def run_pipeline(cube: np.ndarray, cfg: dict | None = None,
                 sr_factor: int = 2, rank: int = 12):
    """Execute the enabled stages in order. Returns (cube, per-stage timings)."""
    cfg = {**DEFAULT_PIPELINE, **(cfg or {})}
    out = cube.astype(np.float32).copy()
    timings = {}

    def timed(name, fn):
        t0 = time.perf_counter()
        res = fn(out)
        timings[name] = round((time.perf_counter() - t0) * 1000, 1)
        return res

    if cfg.get("repair"):
        out = timed("repair", repair_dead)
    if cfg.get("destripe"):
        out = timed("destripe", destripe)
    if cfg.get("denoise"):
        out = timed("denoise", lambda c: denoise(c, k=rank))
    if cfg.get("super_resolution") and sr_factor > 1:
        out = timed("super_resolution",
                    lambda c: super_resolve(c, factor=sr_factor, k=rank))
    if cfg.get("contrast"):
        out = timed("contrast", enhance_contrast)

    return out, timings
