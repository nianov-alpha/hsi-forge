"""Reference spectral library (USGS-style) for classification & resource mapping.

Each material is a physically-motivated reflectance curve over 400-2500 nm with
the diagnostic absorption features used in real remote-sensing mineral/vegetation
mapping (e.g. USGS Tetracorder).  Curves are sampled on a fine grid and
resampled to any sensor wavelength vector via interpolation, so the same library
works for VNIR-only and full VNIR-SWIR sensors.

You can replace / extend any entry with a real USGS Spectral Library v7 spectrum
using loaders.load_usgs_ascii().

`kind` marks whether a class is primarily ENVIRONMENTAL or a RESOURCE indicator.
"""
from __future__ import annotations
import numpy as np

_GRID = np.linspace(400.0, 2500.0, 421)   # 5 nm sampling


def _absorb(wl, feats):
    """Sum of Gaussian absorption bands: list of (center_nm, depth, width_nm)."""
    a = np.zeros_like(wl)
    for c, d, w in feats:
        a += d * np.exp(-((wl - c) ** 2) / (2.0 * w * w))
    return a


def _sigmoid(wl, c, k):
    return 1.0 / (1.0 + np.exp(-(wl - c) / k))


def _water():
    wl = _GRID
    r = 0.09 * np.exp(-((wl - 480) ** 2) / (2 * 120 ** 2)) + 0.02
    r = r * _sigmoid(wl, 560, -60) + 0.012      # collapse in NIR/SWIR
    return np.clip(r, 0.003, 1)


def _veg_green():
    wl = _GRID
    plateau = 0.48 * _sigmoid(wl, 705, 22)              # red-edge rise to NIR
    base = 0.06 + 0.10 * np.exp(-((wl - 550) ** 2) / (2 * 35 ** 2))  # green peak
    r = base + plateau
    r -= _absorb(wl, [(450, 0.05, 40), (670, 0.09, 30),   # chlorophyll
                      (1450, 0.28, 60), (1940, 0.34, 70), # leaf water
                      (2100, 0.10, 80)])
    return np.clip(r, 0.01, 1)


def _veg_dry():
    wl = _GRID
    r = 0.10 + 0.42 * _sigmoid(wl, 720, 120)
    r -= _absorb(wl, [(1450, 0.14, 60), (1940, 0.20, 70),
                      (2100, 0.12, 60), (2300, 0.10, 70)])  # lignin/cellulose
    return np.clip(r, 0.02, 1)


def _soil():
    wl = _GRID
    r = 0.12 + 0.32 * _sigmoid(wl, 900, 500)
    r -= _absorb(wl, [(900, 0.05, 120), (1450, 0.06, 60),
                      (1940, 0.09, 70), (2200, 0.06, 60)])   # weak clay/moisture
    return np.clip(r, 0.03, 1)


def _iron_oxide():
    # hematite/goethite: red slope + ferric absorptions ~530 & ~900 nm
    wl = _GRID
    r = 0.05 + 0.42 * _sigmoid(wl, 640, 55)
    r -= _absorb(wl, [(530, 0.10, 45), (900, 0.22, 120), (650, 0.03, 40)])
    r += 0.10 * _sigmoid(wl, 1300, 400)          # brighter into SWIR
    return np.clip(r, 0.02, 1)


def _clay_altered():
    # kaolinite/illite (hydrothermal alteration): bright, Al-OH ~2200 nm
    wl = _GRID
    r = 0.20 + 0.40 * _sigmoid(wl, 1000, 300)
    r -= _absorb(wl, [(1400, 0.18, 40), (1900, 0.20, 50),
                      (2165, 0.22, 28), (2210, 0.26, 30)])   # Al-OH doublet
    return np.clip(r, 0.03, 1)


def _carbonate():
    # calcite/dolomite: diagnostic CO3 absorption ~2340 nm
    wl = _GRID
    r = 0.30 + 0.30 * _sigmoid(wl, 1000, 300)
    r -= _absorb(wl, [(2335, 0.24, 40), (1900, 0.10, 50)])
    return np.clip(r, 0.03, 1)


LIBRARY = {
    "Water":            {"refl": _water(),       "kind": "environmental", "color": [56, 135, 255]},
    "Green vegetation": {"refl": _veg_green(),    "kind": "environmental", "color": [61, 220, 132]},
    "Dry vegetation":   {"refl": _veg_dry(),      "kind": "environmental", "color": [200, 190, 90]},
    "Bare soil":        {"refl": _soil(),         "kind": "environmental", "color": [168, 120, 80]},
    "Iron oxide":       {"refl": _iron_oxide(),   "kind": "resource",      "color": [220, 70, 40]},
    "Clay / altered":   {"refl": _clay_altered(), "kind": "resource",      "color": [230, 150, 210]},
    "Carbonate":        {"refl": _carbonate(),    "kind": "resource",      "color": [150, 210, 230]},
}

RESOURCE_CLASSES = [k for k, v in LIBRARY.items() if v["kind"] == "resource"]
NAMES = list(LIBRARY.keys())


def resample(wavelengths: np.ndarray) -> np.ndarray:
    """Return the library resampled to the sensor grid: (n_classes, n_bands)."""
    wl = np.asarray(wavelengths, float)
    out = np.zeros((len(LIBRARY), wl.size), np.float32)
    for i, name in enumerate(NAMES):
        out[i] = np.interp(wl, _GRID, LIBRARY[name]["refl"])
    return out


def colors() -> np.ndarray:
    return np.array([LIBRARY[n]["color"] for n in NAMES], np.uint8)


def curve_on(name: str, wavelengths: np.ndarray) -> list:
    return [float(v) for v in np.interp(np.asarray(wavelengths, float),
                                        _GRID, LIBRARY[name]["refl"])]
