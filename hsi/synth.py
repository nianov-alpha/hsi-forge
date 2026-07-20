"""Synthetic hyperspectral scene generation and physically-motivated degradation.

The clean scene follows the standard Linear Mixing Model used throughout HSI
remote sensing: every pixel is a convex combination of a small number of pure
material spectra (endmembers) weighted by abundance maps that sum to one.

Degradations mimic real push-broom / whisk-broom sensor artifacts:
  - band-dependent Gaussian read noise
  - column stripe noise (a hallmark of push-broom sensors)
  - dead pixels / dead lines
  - optical blur + spatial downsampling (for the super-resolution task)
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, zoom


def _rng(seed):
    return np.random.default_rng(seed)


def make_endmembers(n_mat: int, wavelengths: np.ndarray, rng) -> np.ndarray:
    """Smooth reflectance curves with random absorption features. (n_mat, B)."""
    B = wavelengths.size
    wl = (wavelengths - wavelengths.min()) / (np.ptp(wavelengths) + 1e-9)
    ems = np.zeros((n_mat, B))
    for m in range(n_mat):
        base = 0.35 + 0.4 * rng.random()
        slope = (rng.random() - 0.5) * 0.5
        curve = base + slope * wl
        # a few Gaussian absorption dips
        for _ in range(rng.integers(2, 5)):
            c = rng.random()
            w = 0.02 + 0.08 * rng.random()
            depth = 0.15 + 0.35 * rng.random()
            curve -= depth * np.exp(-((wl - c) ** 2) / (2 * w * w))
        curve = np.clip(curve, 0.02, 1.0)
        curve = gaussian_filter(curve, 1.0)
        ems[m] = curve
    return ems


def make_abundances(h: int, w: int, n_mat: int, rng) -> np.ndarray:
    """Spatially smooth abundance maps that sum to 1 per pixel. (H, W, n_mat)."""
    maps = np.zeros((h, w, n_mat))
    for m in range(n_mat):
        field = rng.random((h, w))
        field = gaussian_filter(field, sigma=max(h, w) / 12.0)
        maps[:, :, m] = field
    # add a couple of hard geometric regions for crisp edges
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx, r = h * 0.3, w * 0.35, min(h, w) * 0.18
    disk = ((yy - cy) ** 2 + (xx - cx) ** 2) < r * r
    maps[disk, rng.integers(0, n_mat)] += 2.0
    rect = (yy > h * 0.55) & (yy < h * 0.8) & (xx > w * 0.5) & (xx < w * 0.85)
    maps[rect, rng.integers(0, n_mat)] += 2.0
    # softmax-style normalization to enforce the sum-to-one constraint
    maps = np.clip(maps, 0, None)
    maps /= (maps.sum(axis=2, keepdims=True) + 1e-9)
    return maps


def generate_clean(h=140, w=140, bands=100, n_mat=6,
                   wl_range=(400.0, 1000.0), seed=7):
    """Return (clean_cube (H,W,B), wavelengths (B,))."""
    rng = _rng(seed)
    wavelengths = np.linspace(wl_range[0], wl_range[1], bands)
    ems = make_endmembers(n_mat, wavelengths, rng)          # (n_mat, B)
    ab = make_abundances(h, w, n_mat, rng)                   # (H, W, n_mat)
    cube = ab.reshape(-1, n_mat) @ ems                       # (H*W, B)
    cube = cube.reshape(h, w, bands)
    cube = np.clip(cube, 0.0, 1.0).astype(np.float32)
    return cube, wavelengths.astype(np.float32)


def degrade(clean: np.ndarray, *, noise_sigma=0.05, stripe_amp=0.06,
            dead_frac=0.004, blur_sigma=0.8, sr_factor=1, seed=11):
    """Apply sensor-like degradations. Returns (degraded_cube, info dict).

    If sr_factor > 1 the returned cube is spatially downsampled by that factor
    (the low-resolution observation for the super-resolution task); ground
    truth stays at full resolution for metric evaluation.
    """
    rng = _rng(seed)
    h, w, B = clean.shape
    obs = clean.copy().astype(np.float32)

    # optical blur (point spread function)
    if blur_sigma > 0:
        for b in range(B):
            obs[:, :, b] = gaussian_filter(obs[:, :, b], blur_sigma)

    # spatial downsampling to create the low-resolution observation
    if sr_factor > 1:
        obs = zoom(obs, (1.0 / sr_factor, 1.0 / sr_factor, 1.0), order=1)

    dh, dw = obs.shape[:2]

    # band-dependent Gaussian read noise (some bands noisier, as in real sensors)
    band_gain = 0.5 + 1.0 * rng.random(B)
    noise = rng.normal(0, noise_sigma, size=obs.shape) * band_gain[None, None, :]
    obs = obs + noise.astype(np.float32)

    # column stripe noise (push-broom detector non-uniformity), per band
    if stripe_amp > 0:
        stripes = rng.normal(0, stripe_amp, size=(dw, B)).astype(np.float32)
        obs += stripes[None, :, :]

    # dead pixels and a couple of dead columns
    mask = rng.random((dh, dw)) < dead_frac
    obs[mask, :] = 0.0
    for _ in range(rng.integers(1, 3)):
        col = rng.integers(0, dw)
        obs[:, col, :] = 0.0

    obs = np.clip(obs, 0.0, None).astype(np.float32)
    info = {
        "noise_sigma": noise_sigma, "stripe_amp": stripe_amp,
        "dead_frac": dead_frac, "blur_sigma": blur_sigma, "sr_factor": sr_factor,
        "lr_shape": [dh, dw, B], "hr_shape": [h, w, B],
    }
    return obs, info
