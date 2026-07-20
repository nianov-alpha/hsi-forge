# HSI-Forge — Hyperspectral Enhancement Studio

An all-in-one **hyperspectral image (HSI) restoration** web app. It generates a
physically-motivated synthetic hyperspectral scene, degrades it like a real
push-broom sensor, then runs a unified enhancement pipeline and scores the
result against ground truth with the standard remote-sensing quality metrics.

Most tools do *one* thing (denoise **or** super-resolve). HSI-Forge chains five
stages into a single coupled pipeline that operates in a learned low-rank
spectral subspace, so spatial and spectral restoration reinforce each other.

## What it does

**Synthetic scene** — Linear Mixing Model: each pixel is a convex mix of a few
material spectra (endmembers) weighted by smooth abundance maps. Wavelengths
400–1000 nm, configurable size / bands / materials.

**Sensor degradation** — band-dependent Gaussian read noise, column stripe
noise, dead pixels & dead lines, optical (PSF) blur, and spatial downsampling
for the super-resolution task.

**Enhancement pipeline** (each stage toggleable):

| Stage | Method |
|-------|--------|
| Dead-pixel repair | spatial median inpainting of spectral dropouts |
| Destriping | per-column moment matching (mean/std) toward a smooth profile |
| Low-rank denoise | SVD spectral-subspace projection + edge-preserving spatial smoothing of score images |
| Super-resolution | iterative back-projection inside the low-rank subspace |
| Contrast | CLAHE on the luminance component, spectrum-preserving |

**Metrics** (full-reference, vs. noise-free ground truth):
MPSNR (dB), MSSIM, SAM (spectral angle, °), ERGAS.

Typical result on defaults: **MPSNR 12 → 24 dB, MSSIM 0.07 → 0.51,
SAM 10° → 2.8°** in well under a second.

## Real data (USGS / NASA AVIRIS)

Bundled under `./data`, loadable from the UI ("0 · Real Data"):

| Dataset | Sensor | Use | Shape |
|---------|--------|-----|-------|
| **Indian Pines** | AVIRIS | agriculture — vegetation / soil / water | 145×145×200 |
| **Cuprite** | AVIRIS | Nevada mineral district — iron-oxide / clay alteration | 250×190×188 |

Loaders in `hsi/loaders.py` also read **ENVI** (.hdr+.img), **MATLAB** .mat, and
**USGS Spectral Library v7** ASCII spectra, so you can drop in your own AVIRIS /
Hyperion / EnMAP / PRISMA cubes. Wavelengths come from the ENVI header when
present.

## Environmental & natural-resource analysis

Run on the loaded cube (or on the enhanced result) — `hsi/analysis.py`:

| Output | Method | Tells you |
|--------|--------|-----------|
| **Spectral indices** | NDVI, NDWI, iron-oxide & ferric ratios, Al-OH clay, carbonate | vegetation, water, mineralogy |
| **Mineral band-depth maps** | continuum-removal band depth (USGS Tetracorder approach) | iron-oxide, clay/altered, carbonate abundance |
| **Resource potential** | per-mineral cover % + High/Moderate/Low rating | ore / alteration prospectivity |
| **Mineral map** | dominant-mineral classification from band depths | where each resource mineral is |
| **Land cover** | ground-truth classes (Indian Pines crops) | crop / cover types |
| **Anomaly (pollution)** | Reed-Xiaoli Mahalanobis detector | spectrally unusual pixels — contamination / rare targets |

Validated against real geology: Cuprite correctly reports **High clay-alteration
(≈74 % cover) + Moderate iron-oxide**; Indian Pines reports real crops (soybean,
corn, woods) and negligible minerals.

## Run

```bash
pip install -r requirements.txt
python scripts/download_data.py   # fetch the real AVIRIS datasets into ./data
python app.py
# open http://127.0.0.1:5000
```

The synthetic-scene mode works without any download; `download_data.py` is only
needed for the real USGS/NASA datasets.

1. Adjust the scene & degradation sliders → **Generate Scene**.
2. Toggle pipeline stages, set the subspace rank → **Enhance**.
3. Drag the split handle to compare input vs. enhanced.
4. Change the R/G/B composite bands, or **click any pixel** to inspect its
   spectral signature (ground truth vs. degraded vs. enhanced).

## Project layout

```
app.py                 Flask server + REST API + in-memory session store
hsi/
  synth.py             linear-mixing scene generator + sensor degradations
  engine.py            the 5-stage restoration pipeline
  metrics.py           MPSNR / MSSIM / SAM / ERGAS (pure numpy + scipy)
  render.py            RGB composites & spectral extraction
static/                index.html, style.css, app.js  (vanilla, no build step)
```

## Notes & honest scope

This is a **real, working restoration engine** using established HSI methods
(low-rank subspace modeling, back-projection SR, CLAHE, moment-matching
destripe) — not a photo filter. It is a strong classical/model-based baseline,
runs on CPU with no training data, and is fully modular so you can drop in a
deep-learning stage (e.g. a spectral-spatial transformer or an unsupervised
deep image prior) as a sixth stage later. It also loads real cubes if you swap
`synth.generate_clean` for an ENVI/.mat/GeoTIFF loader.
