"""HSI-Forge web server — hyperspectral enhancement + environmental / resource analysis.

Run:  python app.py   then open http://127.0.0.1:5000
"""
from __future__ import annotations
import uuid
import numpy as np
from scipy.ndimage import zoom
from flask import Flask, request, jsonify, send_from_directory

from hsi import synth, engine, metrics, render, loaders, analysis

app = Flask(__name__, static_folder="static", static_url_path="")

SESSIONS: dict[str, dict] = {}
_ORDER: list[str] = []
MAX_SESSIONS = 6
MAX_DIM = 220
MAX_BANDS = 220

# per-index colour maps for analysis previews
INDEX_CMAPS = {
    "NDVI": "rdylgn", "NDWI": "viridis", "Iron oxide": "inferno",
    "Ferric (900nm)": "inferno", "Clay (Al-OH)": "viridis",
    "Carbonate": "viridis", "Brightness": "viridis",
}


def _remember(sid, data):
    SESSIONS[sid] = data
    _ORDER.append(sid)
    while len(_ORDER) > MAX_SESSIONS:
        SESSIONS.pop(_ORDER.pop(0), None)


def _clampi(v, lo, hi, d):
    try:
        return int(min(hi, max(lo, int(v))))
    except (TypeError, ValueError):
        return d


def _clampf(v, lo, hi, d):
    try:
        return float(min(hi, max(lo, float(v))))
    except (TypeError, ValueError):
        return d


def _stage_cube(s, stage):
    if stage == "enhanced":
        return s.get("enhanced") if s.get("enhanced") is not None else s["observed"]
    if stage == "clean":
        return s.get("clean") if s.get("clean") is not None else s["observed"]
    return s["observed"]        # degraded / input / observed


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


# --------------------------------------------------------------------------- #
# synthetic scene
# --------------------------------------------------------------------------- #
@app.route("/api/generate", methods=["POST"])
def api_generate():
    p = request.get_json(force=True) or {}
    h = _clampi(p.get("height"), 48, MAX_DIM, 140)
    w = _clampi(p.get("width"), 48, MAX_DIM, 140)
    bands = _clampi(p.get("bands"), 12, MAX_BANDS, 100)
    n_mat = _clampi(p.get("n_mat"), 3, 12, 6)
    seed = _clampi(p.get("seed"), 0, 10_000_000, 7)
    sr = _clampi(p.get("sr_factor"), 1, 3, 2)
    clean, wl = synth.generate_clean(h, w, bands, n_mat, seed=seed)
    degraded, info = synth.degrade(
        clean, noise_sigma=_clampf(p.get("noise_sigma"), 0, .3, .05),
        stripe_amp=_clampf(p.get("stripe_amp"), 0, .3, .06),
        dead_frac=_clampf(p.get("dead_frac"), 0, .05, .004),
        blur_sigma=_clampf(p.get("blur_sigma"), 0, 3, .8), sr_factor=sr, seed=seed + 1)

    rgb = render.default_rgb_bands(wl)
    if sr > 1:
        base = zoom(degraded, (sr, sr, 1), order=3)[:h, :w, :]
    else:
        base = degraded
    base = np.clip(base, 0, None).astype(np.float32)

    sid = uuid.uuid4().hex[:12]
    _remember(sid, {"mode": "synthetic", "clean": clean, "observed": degraded,
                    "wl": wl, "sr_factor": sr, "enhanced": None,
                    "labels": None, "class_names": None})
    return jsonify({
        "sid": sid, "mode": "synthetic",
        "wavelengths": [float(x) for x in wl], "bands": bands, "rgb_bands": rgb,
        "sr_factor": sr, "has_gt": True,
        "shapes": {"hr": list(clean.shape), "lr": list(degraded.shape)},
        "previews": {"clean": render.composite_png(clean, rgb),
                     "degraded": render.composite_png(degraded, rgb)},
        "baseline_metrics": metrics.all_metrics(clean, base, ratio=1.0 / sr),
    })


# --------------------------------------------------------------------------- #
# real datasets (USGS / NASA AVIRIS)
# --------------------------------------------------------------------------- #
@app.route("/api/datasets", methods=["GET"])
def api_datasets():
    return jsonify({"datasets": loaders.dataset_registry()})


@app.route("/api/load_dataset", methods=["POST"])
def api_load_dataset():
    p = request.get_json(force=True) or {}
    ds_id = p.get("id")
    try:
        cube, wl, labels, meta = loaders.load_dataset(ds_id)
    except Exception as e:
        return jsonify({"error": f"load failed: {e}"}), 400
    if wl is None:
        wl = np.linspace(400, 1000, cube.shape[2]).astype(np.float32)
    rgb = render.default_rgb_bands(wl)
    sid = uuid.uuid4().hex[:12]
    _remember(sid, {"mode": "real", "clean": None, "observed": cube, "wl": wl,
                    "sr_factor": 1, "enhanced": None, "labels": labels,
                    "class_names": meta.get("class_names")})
    return jsonify({
        "sid": sid, "mode": "real", "name": meta.get("name", ds_id),
        "wavelengths": [float(x) for x in wl], "bands": int(cube.shape[2]),
        "rgb_bands": rgb, "sr_factor": 1, "has_gt": labels is not None,
        "shapes": {"hr": list(cube.shape), "lr": list(cube.shape)},
        "previews": {"clean": render.composite_png(cube, rgb),
                     "degraded": render.composite_png(cube, rgb)},
        "baseline_metrics": None,
    })


# --------------------------------------------------------------------------- #
# enhancement
# --------------------------------------------------------------------------- #
@app.route("/api/enhance", methods=["POST"])
def api_enhance():
    p = request.get_json(force=True) or {}
    s = SESSIONS.get(p.get("sid"))
    if not s:
        return jsonify({"error": "unknown or expired session"}), 404
    cfg = {k: bool(v) for k, v in (p.get("cfg") or {}).items()}
    rank = _clampi(p.get("rank"), 2, 40, 12)
    rgb = p.get("rgb_bands") or render.default_rgb_bands(s["wl"])
    out, timings = engine.run_pipeline(s["observed"], cfg,
                                       sr_factor=s["sr_factor"], rank=rank)
    s["enhanced"] = out
    m = None
    if s.get("clean") is not None and out.shape[:2] == s["clean"].shape[:2]:
        m = metrics.all_metrics(s["clean"], out, ratio=1.0 / s["sr_factor"])
    return jsonify({"sid": p.get("sid"), "timings": timings, "metrics": m,
                    "shape": list(out.shape), "preview": render.composite_png(out, rgb)})


# --------------------------------------------------------------------------- #
# environmental & resource analysis
# --------------------------------------------------------------------------- #
@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    p = request.get_json(force=True) or {}
    s = SESSIONS.get(p.get("sid"))
    if not s:
        return jsonify({"error": "unknown session"}), 404
    cube = _stage_cube(s, "enhanced" if p.get("source") == "enhanced" else "observed")
    wl = s["wl"]

    idx = analysis.spectral_indices(cube, wl)
    index_pngs = {k: analysis.colorize(v, INDEX_CMAPS.get(k, "viridis"))
                  for k, v in idx.items()}

    depth_maps, res_summary = analysis.resource_potential(cube, wl)
    resource_pngs = {k: analysis.colorize(v, "inferno") for k, v in depth_maps.items()}

    mlab, mnames, mcols = analysis.mineral_map(cube, wl)
    mfrac = [{"name": mnames[i], "color": mcols[i].tolist(),
              "pct": round(float((mlab == i).mean()) * 100, 2)}
             for i in range(len(mnames)) if (mlab == i).any()]
    mineral = {"png": analysis.colorize_labels(mlab, mcols), "legend": mfrac}

    land = None
    if s.get("labels") is not None:
        names = s.get("class_names") or [f"Class {i}" for i in range(int(s["labels"].max()) + 1)]
        rgb, frac = analysis.landcover(s["labels"], names)
        legend = sorted(({"name": k, "pct": v} for k, v in frac.items()),
                        key=lambda d: -d["pct"])
        land = {"png": analysis._png(rgb), "legend": legend}

    score, flagged, thr = analysis.anomaly_rx(cube, wl)
    anomaly = {"png": analysis.colorize(score, "thermal"),
               "flagged_pct": round(flagged * 100, 2)}

    return jsonify({"indices": index_pngs, "resources": res_summary,
                    "resource_maps": resource_pngs, "mineral_map": mineral,
                    "landcover": land, "anomaly": anomaly,
                    "source": p.get("source", "observed")})


# --------------------------------------------------------------------------- #
# composite & spectrum
# --------------------------------------------------------------------------- #
@app.route("/api/composite", methods=["POST"])
def api_composite():
    p = request.get_json(force=True) or {}
    s = SESSIONS.get(p.get("sid"))
    if not s:
        return jsonify({"error": "unknown session"}), 404
    cube = _stage_cube(s, p.get("stage", "clean"))
    bands = p.get("bands") or render.default_rgb_bands(s["wl"])
    return jsonify({"preview": render.composite_png(cube, bands)})


@app.route("/api/spectrum", methods=["POST"])
def api_spectrum():
    p = request.get_json(force=True) or {}
    s = SESSIONS.get(p.get("sid"))
    if not s:
        return jsonify({"error": "unknown session"}), 404
    x = _clampf(p.get("x"), 0, 1, .5)
    y = _clampf(p.get("y"), 0, 1, .5)
    out = {"wavelengths": [float(v) for v in s["wl"]],
           "degraded": render.spectrum_at(s["observed"], x, y)}
    if s.get("clean") is not None:
        out["clean"] = render.spectrum_at(s["clean"], x, y)
    if s.get("enhanced") is not None:
        out["enhanced"] = render.spectrum_at(s["enhanced"], x, y)
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
