"""Environmental & natural-resource analysis for hyperspectral cubes.

Everything here is wavelength-driven, so it works on any sensor once a
wavelength vector (nm) is supplied.

  * spectral_indices()  -> NDVI, NDWI, iron-oxide, ferric, clay, carbonate, brightness
  * classify_sam()      -> per-pixel material class by Spectral Angle Mapper
  * resource_potential() -> abundance & potential score for resource minerals
  * anomaly_rx()        -> Reed-Xiaoli anomaly detector (pollution / rare targets)
  * colorize()          -> map a scalar field to an RGB PNG (base64)
"""
from __future__ import annotations
import io
import base64
import numpy as np
from PIL import Image
from . import speclib


# --------------------------------------------------------------------------- #
# band picking
# --------------------------------------------------------------------------- #
def _band(wl, target):
    return int(np.argmin(np.abs(np.asarray(wl, float) - target)))


def _has(wl, target, tol=60):
    return np.min(np.abs(np.asarray(wl, float) - target)) <= tol


def _norm_diff(a, b):
    return (a - b) / (a + b + 1e-6)


# --------------------------------------------------------------------------- #
# spectral indices
# --------------------------------------------------------------------------- #
def spectral_indices(cube: np.ndarray, wl: np.ndarray) -> dict:
    """Return {name: 2-D float map}. Only indices whose bands exist are included."""
    C = cube
    out = {}
    idx = {}

    def B(t):
        return C[:, :, _band(wl, t)]

    if _has(wl, 670) and _has(wl, 800):
        out["NDVI"] = _norm_diff(B(800), B(670))          # vegetation vigour
    if _has(wl, 560) and _has(wl, 860):
        out["NDWI"] = _norm_diff(B(560), B(860))          # open water
    if _has(wl, 670) and _has(wl, 480):
        out["Iron oxide"] = B(670) / (B(480) + 1e-6)      # hematite/goethite
    if _has(wl, 760) and _has(wl, 920):
        out["Ferric (900nm)"] = B(760) / (B(920) + 1e-6)  # ferric absorption depth
    if _has(wl, 2140) and _has(wl, 2210):
        out["Clay (Al-OH)"] = B(2140) / (B(2210) + 1e-6)  # kaolinite/illite / alteration
    if _has(wl, 2300) and _has(wl, 2340):
        out["Carbonate"] = B(2300) / (B(2340) + 1e-6)     # calcite/dolomite
    out["Brightness"] = C.mean(axis=2)
    # normalize each map to 0..1 robustly for display
    for k, v in out.items():
        lo, hi = np.nanpercentile(v, [2, 98])
        idx[k] = np.clip((v - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)
    return idx


# --------------------------------------------------------------------------- #
# SAM classification against the reference library
# --------------------------------------------------------------------------- #
def classify_sam(cube: np.ndarray, wl: np.ndarray):
    """Return (label_map int, confidence 0..1, names, colors)."""
    lib = speclib.resample(wl)                     # (K, B)
    names = speclib.NAMES
    h, w, B = cube.shape
    X = cube.reshape(-1, B).astype(np.float64)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    Ln = lib / (np.linalg.norm(lib, axis=1, keepdims=True) + 1e-9)
    cos = np.clip(Xn @ Ln.T, -1, 1)                # (N, K)
    ang = np.arccos(cos)                           # spectral angle (rad)
    labels = np.argmin(ang, axis=1)
    best = ang[np.arange(ang.shape[0]), labels]
    conf = 1.0 - best / (np.pi / 2)                # smaller angle -> higher conf
    return (labels.reshape(h, w).astype(np.int32),
            conf.reshape(h, w).astype(np.float32), names, speclib.colors())


# --------------------------------------------------------------------------- #
# continuum-removal band depth  (the USGS Tetracorder approach to mineral maps)
# --------------------------------------------------------------------------- #
def band_depth(cube, wl, center, left, right):
    """Continuum-removed absorption depth at `center` between two shoulders."""
    li, ci, ri = _band(wl, left), _band(wl, center), _band(wl, right)
    Rl, Rc, Rr = cube[:, :, li], cube[:, :, ci], cube[:, :, ri]
    wl_l, wl_c, wl_r = float(wl[li]), float(wl[ci]), float(wl[ri])
    frac = (wl_c - wl_l) / (wl_r - wl_l + 1e-9)
    continuum = Rl + (Rr - Rl) * frac
    depth = 1.0 - Rc / (continuum + 1e-9)
    return np.clip(depth, 0.0, 1.0).astype(np.float32)


# diagnostic absorption features (center, left-shoulder, right-shoulder) in nm
RESOURCE_FEATURES = {
    "Iron oxide":     (900, 750, 1050),    # ferric Fe3+ crystal-field (hematite/goethite)
    "Clay / altered": (2200, 2120, 2250),  # Al-OH (kaolinite/illite/alunite → alteration)
    "Carbonate":      (2340, 2270, 2430),  # CO3 (calcite/dolomite)
}


def resource_potential(cube: np.ndarray, wl: np.ndarray):
    """Band-depth maps for resource minerals whose features the sensor covers.

    Returns (depth_maps dict, summary list). Depth reflects true mineral
    absorption strength, so it is illumination-robust and does not confuse
    bright soil / vegetation with ore-bearing minerals.
    """
    depth_maps, summary = {}, []
    total = cube.shape[0] * cube.shape[1]
    for name, (c, l, r) in RESOURCE_FEATURES.items():
        if not (_has(wl, c, 80) and _has(wl, l, 90) and _has(wl, r, 90)):
            continue                                    # sensor lacks these bands
        d = band_depth(cube, wl, c, l, r)
        depth_maps[name] = d
        cover = float((d > 0.02).mean())
        summary.append({
            "name": name, "feature_nm": c,
            "mean_depth": round(float(d.mean()), 4),
            "max_depth": round(float(d.max()), 4),
            "cover_pct": round(cover * 100, 2),
            "potential": _rate(float(np.percentile(d, 99))),
            "color": speclib.LIBRARY[name]["color"],
        })
    return depth_maps, summary


def mineral_map(cube: np.ndarray, wl: np.ndarray, thresh: float = 0.015):
    """Dominant-mineral classification from band depths. Returns (labels, names, colors).

    Label 0 = 'Background / other'; remaining labels index the resource minerals
    whose diagnostic feature is strongest (above `thresh`) at each pixel.
    """
    depth_maps, _ = resource_potential(cube, wl)
    names = ["Background / other"] + list(depth_maps.keys())
    colors = np.array([[40, 46, 62]] +
                      [speclib.LIBRARY[n]["color"] for n in depth_maps],
                      np.uint8)
    if not depth_maps:
        h, w = cube.shape[:2]
        return np.zeros((h, w), np.int32), names, colors
    stack = np.stack(list(depth_maps.values()), axis=2)   # (H, W, M)
    strongest = stack.max(axis=2)
    labels = np.where(strongest > thresh, stack.argmax(axis=2) + 1, 0)
    return labels.astype(np.int32), names, colors


def _rate(x):
    if x >= 0.10:
        return "High"
    if x >= 0.04:
        return "Moderate"
    if x >= 0.015:
        return "Low"
    return "Negligible"


def landcover(labels: np.ndarray, names: list):
    """Colorize a ground-truth label map (e.g. Indian Pines crops)."""
    k = int(labels.max()) + 1
    rng = np.random.default_rng(3)
    palette = np.zeros((max(k, len(names)), 3), np.uint8)
    palette[0] = [24, 30, 44]                              # background
    for i in range(1, palette.shape[0]):
        palette[i] = rng.integers(60, 240, 3)
    frac = {}
    total = labels.size
    for i in range(k):
        c = int((labels == i).sum())
        if c:
            nm = names[i] if i < len(names) else f"Class {i}"
            frac[nm] = round(c / total * 100, 2)
    return palette[labels], frac


# --------------------------------------------------------------------------- #
# Reed-Xiaoli anomaly detector (pollution / rare-material screening)
# --------------------------------------------------------------------------- #
def anomaly_rx(cube: np.ndarray, wl: np.ndarray):
    """Global RX detector. Returns (score map 0..1, flagged fraction, threshold)."""
    h, w, B = cube.shape
    X = cube.reshape(-1, B).astype(np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    cov = np.cov(Xc, rowvar=False) + np.eye(B) * 1e-4
    inv = np.linalg.pinv(cov)
    # Mahalanobis distance per pixel (vectorised)
    d = np.einsum("ij,jk,ik->i", Xc, inv, Xc)
    d = np.sqrt(np.maximum(d, 0))
    thr = np.percentile(d, 99.0)
    flagged = float((d > thr).mean())
    lo, hi = np.percentile(d, [50, 99.5])
    score = np.clip((d - lo) / (hi - lo + 1e-9), 0, 1)
    return (score.reshape(h, w).astype(np.float32), flagged, float(thr))


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
_CMAPS = {
    "viridis": [(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)],
    "inferno": [(0, 0, 4), (87, 16, 110), (188, 55, 84), (249, 142, 9), (252, 255, 164)],
    "rdylgn":  [(215, 25, 28), (253, 174, 97), (255, 255, 191), (166, 217, 106), (26, 150, 65)],
    "thermal": [(3, 5, 26), (60, 20, 120), (200, 40, 90), (255, 160, 40), (255, 255, 210)],
}


def _apply_cmap(field01: np.ndarray, cmap: str) -> np.ndarray:
    stops = np.array(_CMAPS.get(cmap, _CMAPS["viridis"]), float)
    n = len(stops) - 1
    f = np.clip(field01, 0, 1) * n
    lo = np.floor(f).astype(int).clip(0, n - 1)
    t = (f - lo)[..., None]
    rgb = stops[lo] * (1 - t) + stops[lo + 1] * t
    return rgb.astype(np.uint8)


def colorize(field01: np.ndarray, cmap: str = "viridis") -> str:
    arr = _apply_cmap(field01, cmap)
    return _png(arr)


def colorize_labels(labels: np.ndarray, colors: np.ndarray) -> str:
    arr = colors[labels]
    return _png(arr)


def _png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, "RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
