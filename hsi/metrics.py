"""Scientific full-reference quality metrics for hyperspectral images.

All functions take cubes shaped (H, W, B) as float arrays.
Metrics are the ones used in the HSI restoration literature:
  - MPSNR : mean Peak Signal-to-Noise Ratio across bands (dB, higher better)
  - MSSIM : mean Structural Similarity across bands (0..1, higher better)
  - SAM   : Spectral Angle Mapper, mean over pixels (degrees, lower better)
  - ERGAS : Erreur Relative Globale Adimensionnelle de Synthese (lower better)
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter


def _data_range(ref: np.ndarray) -> float:
    r = float(ref.max() - ref.min())
    return r if r > 1e-8 else 1.0


def mpsnr(ref: np.ndarray, test: np.ndarray) -> float:
    ref = ref.astype(np.float64)
    test = test.astype(np.float64)
    B = ref.shape[2]
    rng = _data_range(ref)
    vals = []
    for b in range(B):
        mse = np.mean((ref[:, :, b] - test[:, :, b]) ** 2)
        if mse < 1e-12:
            vals.append(100.0)
        else:
            vals.append(10.0 * np.log10((rng ** 2) / mse))
    return float(np.mean(vals))


def _ssim_band(a: np.ndarray, b: np.ndarray, rng: float) -> float:
    # Gaussian-windowed SSIM (Wang et al. 2004), sigma=1.5.
    C1 = (0.01 * rng) ** 2
    C2 = (0.03 * rng) ** 2
    mu_a = gaussian_filter(a, 1.5)
    mu_b = gaussian_filter(b, 1.5)
    mu_a2, mu_b2, mu_ab = mu_a * mu_a, mu_b * mu_b, mu_a * mu_b
    sa = gaussian_filter(a * a, 1.5) - mu_a2
    sb = gaussian_filter(b * b, 1.5) - mu_b2
    sab = gaussian_filter(a * b, 1.5) - mu_ab
    ssim_map = ((2 * mu_ab + C1) * (2 * sab + C2)) / (
        (mu_a2 + mu_b2 + C1) * (sa + sb + C2)
    )
    return float(np.mean(ssim_map))


def mssim(ref: np.ndarray, test: np.ndarray) -> float:
    ref = ref.astype(np.float64)
    test = test.astype(np.float64)
    rng = _data_range(ref)
    return float(np.mean([_ssim_band(ref[:, :, b], test[:, :, b], rng)
                          for b in range(ref.shape[2])]))


def sam(ref: np.ndarray, test: np.ndarray) -> float:
    # Spectral Angle Mapper, degrees, averaged over pixels.
    r = ref.reshape(-1, ref.shape[2]).astype(np.float64)
    t = test.reshape(-1, test.shape[2]).astype(np.float64)
    dot = np.sum(r * t, axis=1)
    nr = np.linalg.norm(r, axis=1)
    nt = np.linalg.norm(t, axis=1)
    denom = nr * nt
    valid = denom > 1e-9
    cos = np.clip(dot[valid] / denom[valid], -1.0, 1.0)
    ang = np.degrees(np.arccos(cos))
    return float(np.mean(ang)) if ang.size else 0.0


def ergas(ref: np.ndarray, test: np.ndarray, ratio: float = 1.0) -> float:
    ref = ref.astype(np.float64)
    test = test.astype(np.float64)
    B = ref.shape[2]
    acc = 0.0
    for b in range(B):
        rmse2 = np.mean((ref[:, :, b] - test[:, :, b]) ** 2)
        mu = np.mean(ref[:, :, b])
        if abs(mu) > 1e-8:
            acc += rmse2 / (mu ** 2)
    return float(100.0 * ratio * np.sqrt(acc / B))


def all_metrics(ref: np.ndarray, test: np.ndarray, ratio: float = 1.0) -> dict:
    """Return every metric as a dict. `ref` and `test` must be same shape."""
    return {
        "mpsnr": round(mpsnr(ref, test), 3),
        "mssim": round(mssim(ref, test), 4),
        "sam": round(sam(ref, test), 3),
        "ergas": round(ergas(ref, test, ratio), 3),
    }
