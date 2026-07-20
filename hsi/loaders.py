"""Loaders for real hyperspectral data (USGS / NASA AVIRIS / ENVI / MATLAB).

Supports:
  * ENVI cubes (.hdr + .img/.raw/.dat)      -> AVIRIS, Hyperion, USGS releases
  * MATLAB .mat cubes                        -> the classic HSI benchmarks
  * USGS Spectral Library v7 ASCII spectra   -> reference endmember curves

A small registry describes the datasets bundled under ./data so the web UI can
offer them directly.  Every loader returns cubes as float32 (H, W, B) plus a
wavelength vector in nanometres (or None when unknown).
"""
from __future__ import annotations
import os
import re
import numpy as np
import scipy.io as sio

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

# ENVI "data type" code -> numpy dtype
_ENVI_DTYPES = {
    1: np.uint8, 2: np.int16, 3: np.int32, 4: np.float32, 5: np.float64,
    12: np.uint16, 13: np.uint32, 14: np.int64, 15: np.uint64,
}


# --------------------------------------------------------------------------- #
# ENVI
# --------------------------------------------------------------------------- #
def parse_envi_header(hdr_path: str) -> dict:
    txt = open(hdr_path, "r", errors="ignore").read()
    hdr: dict = {}
    # brace-delimited blocks (wavelength, description, band names, ...)
    for key, val in re.findall(r"(\w[\w ]*?)\s*=\s*\{([^}]*)\}", txt, re.S):
        hdr[key.strip().lower()] = val.strip()
    # simple scalar assignments
    for line in txt.splitlines():
        m = re.match(r"\s*([\w ]+?)\s*=\s*([^\{].*)$", line)
        if m:
            hdr.setdefault(m.group(1).strip().lower(), m.group(2).strip())
    return hdr


def load_envi(hdr_path: str, normalize: bool = True):
    hdr = parse_envi_header(hdr_path)
    samples = int(hdr["samples"]); lines = int(hdr["lines"]); bands = int(hdr["bands"])
    dtype = _ENVI_DTYPES[int(hdr.get("data type", 4))]
    interleave = hdr.get("interleave", "bsq").lower()
    offset = int(hdr.get("header offset", 0))
    order = "<" if int(hdr.get("byte order", 0)) == 0 else ">"

    img_path = _find_binary(hdr_path)
    raw = np.fromfile(img_path, dtype=np.dtype(dtype).newbyteorder(order),
                      offset=offset)
    raw = raw[: samples * lines * bands]
    if interleave == "bsq":       # band, line, sample
        cube = raw.reshape(bands, lines, samples).transpose(1, 2, 0)
    elif interleave == "bil":     # line, band, sample
        cube = raw.reshape(lines, bands, samples).transpose(0, 2, 1)
    else:                          # bip: line, sample, band
        cube = raw.reshape(lines, samples, bands)

    cube = cube.astype(np.float32)
    wl = None
    if "wavelength" in hdr:
        wl = np.array([float(x) for x in hdr["wavelength"].split(",") if x.strip()],
                      dtype=np.float32)
        if wl.size != bands:
            wl = None
    cube = _normalize(cube) if normalize else cube
    return cube, wl, hdr


def _find_binary(hdr_path: str) -> str:
    base = hdr_path[:-4] if hdr_path.lower().endswith(".hdr") else hdr_path
    for ext in (".img", ".dat", ".raw", ".bin", ""):
        if os.path.exists(base + ext):
            return base + ext
    raise FileNotFoundError(f"No ENVI binary found next to {hdr_path}")


# --------------------------------------------------------------------------- #
# MATLAB
# --------------------------------------------------------------------------- #
def load_mat(path: str, key: str | None = None, wavelengths=None,
             normalize: bool = True):
    d = sio.loadmat(path)
    keys = [k for k in d if not k.startswith("__")]
    if key is None:
        # pick the largest 3-D array
        cand = [(k, d[k]) for k in keys if getattr(d[k], "ndim", 0) == 3]
        if not cand:
            raise ValueError(f"No 3-D cube in {path}; keys={keys}")
        key = max(cand, key=lambda kv: kv[1].size)[0]
    cube = np.asarray(d[key]).astype(np.float32)
    wl = np.asarray(wavelengths, np.float32) if wavelengths is not None else None
    cube = _normalize(cube) if normalize else cube
    return cube, wl


def load_mat_labels(path: str, key: str | None = None) -> np.ndarray:
    d = sio.loadmat(path)
    keys = [k for k in d if not k.startswith("__")]
    if key is None:
        cand = [(k, d[k]) for k in keys if getattr(d[k], "ndim", 0) == 2]
        key = max(cand, key=lambda kv: kv[1].size)[0]
    return np.asarray(d[key]).astype(np.int32)


# --------------------------------------------------------------------------- #
# USGS Spectral Library v7 ASCII
# --------------------------------------------------------------------------- #
def load_usgs_ascii(path: str):
    """Read a USGS splib07 ASCII spectrum. Returns (wavelengths_nm, reflectance).

    The paired wavelength file (…_wavelengths.txt) is used when present; USGS
    stores wavelengths in micrometres, converted here to nanometres.
    """
    vals = _read_numbers(path)
    wl_path = _sibling_wavelengths(path)
    wl = _read_numbers(wl_path) if wl_path else np.arange(vals.size, dtype=float)
    if wl.size and wl.max() < 100:      # micrometres -> nm
        wl = wl * 1000.0
    refl = np.where(vals < -1, np.nan, vals)   # USGS uses -1.23e34 for deletions
    return wl.astype(np.float32), refl.astype(np.float32)


def _read_numbers(path: str) -> np.ndarray:
    nums = []
    for line in open(path, "r", errors="ignore"):
        for tok in line.replace(",", " ").split():
            try:
                nums.append(float(tok))
            except ValueError:
                pass
    return np.array(nums, dtype=float)


def _sibling_wavelengths(path: str):
    d = os.path.dirname(path)
    for f in os.listdir(d or "."):
        if "wavelength" in f.lower() and f.lower().endswith((".txt", ".asc")):
            return os.path.join(d, f)
    return None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _normalize(cube: np.ndarray) -> np.ndarray:
    """Robustly scale reflectance/DN cubes to roughly [0, 1] for display/analysis."""
    finite = cube[np.isfinite(cube)]
    if finite.size == 0:
        return cube
    hi = np.percentile(finite, 99.5)
    if hi <= 0:
        hi = float(finite.max()) or 1.0
    out = np.clip(cube / hi, 0.0, None)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


# --------------------------------------------------------------------------- #
# Indian Pines nominal AVIRIS wavelengths (200 corrected bands, 400-2500 nm).
# The .mat ships without a header; this is the standard nominal grid with the
# water-absorption bands [104-108,150-163,220] removed, matching band count.
# --------------------------------------------------------------------------- #
def indian_pines_wavelengths() -> np.ndarray:
    full = np.linspace(400.0, 2500.0, 220)
    remove = list(range(103, 108)) + list(range(149, 163)) + [219]  # 0-indexed
    keep = [i for i in range(220) if i not in remove]
    return full[keep].astype(np.float32)      # 200 values


# --------------------------------------------------------------------------- #
# Registry of bundled real datasets
# --------------------------------------------------------------------------- #
INDIAN_PINES_CLASSES = [
    "Background", "Alfalfa", "Corn-notill", "Corn-mintill", "Corn",
    "Grass-pasture", "Grass-trees", "Grass-pasture-mowed", "Hay-windrowed",
    "Oats", "Soybean-notill", "Soybean-mintill", "Soybean-clean", "Wheat",
    "Woods", "Buildings-Grass-Trees", "Stone-Steel-Towers",
]


def dataset_registry() -> list[dict]:
    reg = []
    ip = os.path.join(DATA_DIR, "Indian_pines_corrected.mat")
    if os.path.exists(ip):
        reg.append({
            "id": "indian_pines", "name": "Indian Pines (AVIRIS, agriculture)",
            "sensor": "AVIRIS", "source": "NASA JPL / Purdue — USGS benchmark",
            "focus": "vegetation · soil · water · pollution-anomaly",
            "shape": [145, 145, 200], "wl": "400–2500 nm (nominal)",
        })
    cu = os.path.join(DATA_DIR, "Cuprite_S1_R188.hdr")
    if os.path.exists(cu):
        reg.append({
            "id": "cuprite", "name": "Cuprite (AVIRIS, mineral district)",
            "sensor": "AVIRIS", "source": "NASA JPL / USGS Spectroscopy Lab test site",
            "focus": "iron-oxide · clay/altered minerals · resource potential",
            "shape": [250, 190, 188], "wl": "390–2470 nm (from header)",
        })
    return reg


def load_dataset(ds_id: str):
    """Return (cube (H,W,B) float32 ~[0,1], wavelengths nm, labels|None, meta)."""
    if ds_id == "indian_pines":
        cube, _ = load_mat(os.path.join(DATA_DIR, "Indian_pines_corrected.mat"))
        wl = indian_pines_wavelengths()
        try:
            labels = load_mat_labels(os.path.join(DATA_DIR, "Indian_pines_gt.mat"))
        except Exception:
            labels = None
        return cube, wl, labels, {"name": "Indian Pines", "sensor": "AVIRIS",
                                  "class_names": INDIAN_PINES_CLASSES}
    if ds_id == "cuprite":
        cube, wl, _ = load_envi(os.path.join(DATA_DIR, "Cuprite_S1_R188.hdr"))
        return cube, wl, None, {"name": "Cuprite", "sensor": "AVIRIS"}
    raise ValueError(f"unknown dataset {ds_id}")
