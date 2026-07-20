"use strict";
const $ = (id) => document.getElementById(id);
const state = { sid: null, wl: [], bands: 100, rgb: [0, 0, 0], sr: 2,
  spectrum: null, mode: "synthetic", hasGT: true, ana: null, hasEnhanced: false };

/* ---- live slider labels ---- */
const bind = (id, valId, fmt = (v) => v) => {
  const el = $(id), out = $(valId);
  const upd = () => (out.textContent = fmt(el.value));
  el.addEventListener("input", upd); upd();
};
bind("size", "sizeVal");
bind("bands", "bandsVal");
bind("nmat", "matVal");
bind("seed", "seedVal");
bind("noise", "noiseVal", (v) => (+v).toFixed(3));
bind("stripe", "stripeVal", (v) => (+v).toFixed(3));
bind("dead", "deadVal", (v) => (+v).toFixed(1));
bind("blur", "blurVal", (v) => (+v).toFixed(1));
bind("sr", "srVal");
bind("rank", "rankVal");

function toast(msg, ms = 2400) {
  const t = $("toast"); t.textContent = msg; t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), ms);
}
const img = (b64) => "data:image/png;base64," + b64;
async function post(url, body) {
  const r = await fetch(url, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
  return r.json();
}

/* ---- apply a loaded scene (synthetic or real) ---- */
function applyScene(d, hint) {
  state.sid = d.sid; state.wl = d.wavelengths; state.bands = d.bands;
  state.rgb = d.rgb_bands; state.sr = d.sr_factor; state.baseline = d.baseline_metrics;
  state.mode = d.mode; state.hasGT = d.has_gt; state.hasEnhanced = false;
  $("bR").value = d.rgb_bands[0]; $("bG").value = d.rgb_bands[1]; $("bB").value = d.rgb_bands[2];
  [$("bR"), $("bG"), $("bB")].forEach((e) => (e.max = d.bands - 1));
  $("imgDegraded").src = img(d.previews.degraded);
  $("imgClean").src = img(d.previews.clean);
  $("imgEnhanced").src = img(d.previews.degraded);
  $("labelLeft").textContent = d.mode === "real" ? "Loaded cube" : "Degraded input";
  $("enhBtn").disabled = false; $("anaBtn").disabled = false;
  $("asrc_enh").disabled = true; $("asrc_obs").checked = true;
  $("viewerHint").textContent = hint;
  renderMetrics(d.baseline_metrics, null);
  $("timingList").textContent = "run enhancement →";
  $("marker").hidden = true; state.spectrum = null; state.specData = null; drawSpectrum();
  $("analysisSection").hidden = true; state.ana = null;
}

/* ---- generate synthetic scene ---- */
$("genBtn").addEventListener("click", async () => {
  const btn = $("genBtn"); btn.classList.add("spin"); btn.textContent = "Generating…";
  try {
    const d = await post("/api/generate", {
      height: +$("size").value, width: +$("size").value, bands: +$("bands").value,
      n_mat: +$("nmat").value, seed: +$("seed").value, sr_factor: +$("sr").value,
      noise_sigma: +$("noise").value, stripe_amp: +$("stripe").value,
      dead_frac: +$("dead").value / 100, blur_sigma: +$("blur").value,
    });
    applyScene(d, `${d.shapes.hr[0]}×${d.shapes.hr[1]}×${d.bands} cube · LR input ${d.shapes.lr[0]}×${d.shapes.lr[1]}`);
    toast("Scene generated. Enhance and/or Analyze.");
  } catch (e) { toast("Error: " + e.message, 4000); }
  finally { btn.classList.remove("spin"); btn.textContent = "Generate Scene"; }
});

/* ---- real datasets ---- */
async function loadDatasetList() {
  try {
    const d = await (await fetch("/api/datasets")).json();
    const box = $("datasetList");
    if (!d.datasets.length) { box.textContent = "No datasets in ./data"; return; }
    box.innerHTML = "";
    d.datasets.forEach((ds) => {
      const b = document.createElement("button");
      b.className = "dsbtn";
      b.innerHTML = `<b>${ds.name}</b><small><span class="tag">${ds.sensor}</span> · ${ds.focus}<br>${ds.shape.join("×")} · ${ds.wl}</small>`;
      b.onclick = () => loadDataset(ds.id, b);
      box.appendChild(b);
    });
  } catch (e) { $("datasetList").textContent = "failed to list datasets"; }
}
async function loadDataset(id, btn) {
  const t = btn.innerHTML; btn.classList.add("spin"); btn.querySelector("b").textContent = "Loading…";
  try {
    const d = await post("/api/load_dataset", { id });
    applyScene(d, `${d.name}: ${d.shapes.hr[0]}×${d.shapes.hr[1]}×${d.bands} · real ${d.name.includes("Cuprite") ? "mineral" : "scene"} data`);
    $("imgClean").src = img(d.previews.clean);
    toast(`Loaded ${d.name}. Enhance and/or Analyze.`);
  } catch (e) { toast("Error: " + e.message, 4000); }
  finally { btn.classList.remove("spin"); btn.innerHTML = t; }
}
loadDatasetList();

/* ---- enhance ---- */
$("enhBtn").addEventListener("click", async () => {
  if (!state.sid) return;
  const btn = $("enhBtn"); btn.classList.add("spin"); btn.textContent = "Enhancing…";
  try {
    const d = await post("/api/enhance", {
      sid: state.sid, rgb_bands: state.rgb,
      rank: +$("rank").value,
      cfg: {
        repair: $("st_repair").checked, destripe: $("st_destripe").checked,
        denoise: $("st_denoise").checked, super_resolution: $("st_sr").checked,
        contrast: $("st_contrast").checked,
      },
    });
    $("imgEnhanced").src = img(d.preview);
    renderMetrics(state.baseline, d.metrics);
    const names = { repair: "Dead-pixel repair", destripe: "Destriping",
      denoise: "Low-rank denoise", super_resolution: "Super-resolution", contrast: "Contrast" };
    $("timingList").innerHTML = Object.entries(d.timings)
      .map(([k, v]) => `<div>${names[k] || k}<b>${v} ms</b></div>`).join("")
      + `<div style="border-top:1px solid var(--line);margin-top:6px;padding-top:6px">Total<b>${
        Object.values(d.timings).reduce((a, b) => a + b, 0).toFixed(1)} ms</b></div>`;
    state.hasEnhanced = true; $("asrc_enh").disabled = false;
    if (state.spectrum) refreshSpectrum();
    toast("Enhanced ✓");
  } catch (e) { toast("Error: " + e.message, 4000); }
  finally { btn.classList.remove("spin"); btn.textContent = "Enhance"; }
});

/* ---- band re-selection ---- */
$("applyBands").addEventListener("click", async () => {
  if (!state.sid) return;
  state.rgb = [+$("bR").value, +$("bG").value, +$("bB").value];
  const [deg, cln] = await Promise.all([
    post("/api/composite", { sid: state.sid, stage: "degraded", bands: state.rgb }),
    post("/api/composite", { sid: state.sid, stage: "clean", bands: state.rgb }),
  ]);
  $("imgDegraded").src = img(deg.preview);
  $("imgClean").src = img(cln.preview);
  try {
    const enh = await post("/api/composite", { sid: state.sid, stage: "enhanced", bands: state.rgb });
    $("imgEnhanced").src = img(enh.preview);
  } catch {}
});

/* ---- metrics cards ---- */
function renderMetrics(base, enh) {
  const defs = [
    { k: "mpsnr", name: "MPSNR", unit: " dB", better: "up", dp: 1 },
    { k: "mssim", name: "MSSIM", unit: "", better: "up", dp: 3 },
    { k: "sam", name: "SAM", unit: "°", better: "down", dp: 2 },
    { k: "ergas", name: "ERGAS", unit: "", better: "down", dp: 2 },
  ];
  $("metrics").innerHTML = defs.map((m) => {
    const b = base ? base[m.k] : null;
    const e = enh ? enh[m.k] : null;
    const shown = e != null ? e : b;
    let delta = "";
    if (e != null && b != null) {
      const diff = e - b, improved = m.better === "up" ? diff > 0 : diff < 0;
      const arrow = improved ? "▲" : "▼";
      delta = `<div class="delta ${improved ? "up" : "down"}">${arrow} ${
        (diff > 0 ? "+" : "")}${diff.toFixed(m.dp)} vs input</div>`;
    }
    const baseLine = e != null && b != null
      ? `<div class="base">input: ${b.toFixed(m.dp)}${m.unit}</div>` : "";
    return `<div class="metric"><div class="name">${m.name}</div>
      <div class="val">${shown != null ? shown.toFixed(m.dp) : "—"}${m.unit}</div>
      ${delta}${baseLine}</div>`;
  }).join("");
}

/* ---- comparison slider ---- */
(function () {
  const comp = $("compare"), clip = $("clip"), handle = $("handle");
  let drag = false;
  const move = (clientX) => {
    const r = comp.getBoundingClientRect();
    let pct = ((clientX - r.left) / r.width) * 100;
    pct = Math.max(2, Math.min(98, pct));
    clip.style.width = pct + "%"; handle.style.left = pct + "%";
    clip.querySelector("img").style.width = r.width + "px";
  };
  handle.addEventListener("pointerdown", (e) => { drag = true; e.preventDefault(); });
  window.addEventListener("pointermove", (e) => drag && move(e.clientX));
  window.addEventListener("pointerup", () => (drag = false));
  window.addEventListener("resize", () => {
    clip.querySelector("img").style.width = comp.getBoundingClientRect().width + "px";
  });
  new ResizeObserver(() => {
    clip.querySelector("img").style.width = comp.getBoundingClientRect().width + "px";
  }).observe(comp);
})();

/* ---- click to sample spectrum ---- */
$("compare").addEventListener("click", (e) => {
  if (!state.sid) return;
  if (e.target.closest(".handle")) return;
  const r = $("compare").getBoundingClientRect();
  const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
  const mk = $("marker");
  mk.hidden = false; mk.style.left = x * 100 + "%"; mk.style.top = y * 100 + "%";
  state.spectrum = { x, y };
  $("specCoord").textContent = `(x=${x.toFixed(2)}, y=${y.toFixed(2)})`;
  refreshSpectrum();
});

async function refreshSpectrum() {
  if (!state.sid || !state.spectrum) return;
  const d = await post("/api/spectrum", { sid: state.sid, ...state.spectrum });
  state.specData = d; drawSpectrum();
}

/* ---- spectral plot ---- */
function drawSpectrum() {
  const cv = $("specCanvas"), ctx = cv.getContext("2d");
  const W = cv.width, H = cv.height, pad = 34;
  ctx.clearRect(0, 0, W, H);
  const d = state.specData;
  if (!d) { ctx.fillStyle = "#8595ad"; ctx.font = "13px Segoe UI";
    ctx.fillText("Click a point on the image to inspect its spectrum", 60, H / 2); return; }
  const wl = d.wavelengths, n = wl.length;
  const series = [
    { data: d.clean, color: "#3ddc84" }, { data: d.degraded, color: "#ff7ce0" },
    { data: d.enhanced, color: "#7c8cff" },
  ].filter((s) => s.data);
  let vmax = 0; series.forEach((s) => s.data.forEach((v) => (vmax = Math.max(vmax, v))));
  vmax = vmax || 1;
  const wl0 = wl[0], wl1 = wl[n - 1];
  const X = (i) => pad + (i / (n - 1)) * (W - pad - 12);
  const Y = (v) => H - pad - (v / vmax) * (H - pad - 12);
  // axes
  ctx.strokeStyle = "#1e2a3f"; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(pad, 12); ctx.lineTo(pad, H - pad); ctx.lineTo(W - 12, H - pad); ctx.stroke();
  ctx.fillStyle = "#8595ad"; ctx.font = "10px Segoe UI";
  ctx.fillText(wl0.toFixed(0) + "nm", pad - 4, H - pad + 14);
  ctx.fillText(wl1.toFixed(0) + "nm", W - 52, H - pad + 14);
  ctx.save(); ctx.translate(11, H / 2); ctx.rotate(-Math.PI / 2);
  ctx.fillText("reflectance", -28, 0); ctx.restore();
  // lines
  series.forEach((s) => {
    ctx.strokeStyle = s.color; ctx.lineWidth = 1.8; ctx.beginPath();
    s.data.forEach((v, i) => (i ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v))));
    ctx.stroke();
  });
}
drawSpectrum();

/* ---- environmental & resource analysis ---- */
const MAP_DESC = {
  "NDVI": "Vegetation vigour (NIR vs red). Bright green = dense healthy canopy, red = bare/stressed.",
  "NDWI": "Open water & moisture (green vs NIR). Bright = water / wet surfaces.",
  "Iron oxide": "Iron-oxide index (red/blue). High = hematite/goethite — gossans, iron ore, acid-mine drainage.",
  "Ferric (900nm)": "Ferric-iron absorption strength near 900 nm.",
  "Clay (Al-OH)": "Clay / hydrothermal-alteration index (Al-OH ~2200 nm).",
  "Carbonate": "Carbonate index (CO₃ ~2340 nm) — calcite/dolomite.",
  "Brightness": "Mean reflectance across all bands.",
};
function analyzeDesc(label) {
  if (MAP_DESC[label]) return MAP_DESC[label];
  if (label.endsWith("depth")) return "Continuum-removed band depth — illumination-robust mineral-abundance proxy (USGS Tetracorder method).";
  if (label.startsWith("Mineral")) return "Dominant resource mineral per pixel, from diagnostic band depths.";
  if (label.startsWith("Land")) return "Ground-truth land-cover classes shipped with the dataset.";
  if (label.startsWith("Anomaly")) return "Reed-Xiaoli anomaly score. Bright = spectrally unusual pixels — candidate contamination / rare materials.";
  return "";
}

$("anaBtn").addEventListener("click", async () => {
  if (!state.sid) return;
  const btn = $("anaBtn"); btn.classList.add("spin"); btn.textContent = "Analyzing…";
  const source = $("asrc_enh").checked ? "enhanced" : "observed";
  try {
    const d = await post("/api/analyze", { sid: state.sid, source });
    const maps = [];
    Object.entries(d.indices).forEach(([k, png]) => maps.push({ label: k, png }));
    Object.entries(d.resource_maps).forEach(([k, png]) =>
      maps.push({ label: `${k} depth`, png }));
    if (d.mineral_map) maps.push({ label: "Mineral map", png: d.mineral_map.png, legend: d.mineral_map.legend });
    if (d.landcover) maps.push({ label: "Land cover (GT)", png: d.landcover.png, legend: d.landcover.legend });
    if (d.anomaly) maps.push({ label: "Anomaly (RX)", png: d.anomaly.png });
    state.ana = { maps, active: 0 };

    // resource table
    $("resBody").innerHTML = d.resources.length ? d.resources.map((r) => {
      const c = r.color;
      return `<tr><td><span class="sw" style="display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;background:rgb(${c[0]},${c[1]},${c[2]})"></span>${r.name}</td>
        <td>${r.feature_nm} nm</td><td>${r.cover_pct}%</td>
        <td><span class="pot ${r.potential}">${r.potential}</span></td></tr>`;
    }).join("") : `<tr><td colspan="4" style="color:var(--muted)">No SWIR/VNIR mineral features in this sensor's range.</td></tr>`;

    $("anomalyInfo").innerHTML =
      `<b>${d.anomaly.flagged_pct}%</b> of pixels flagged as spectrally anomalous (top-percentile Mahalanobis distance) — inspect these for contamination or unusual materials.`;

    $("anaSource").textContent = `source: ${source === "enhanced" ? "enhanced result" : "input cube"}`;
    $("analysisSection").hidden = false;
    renderMapTabs();
    $("analysisSection").scrollIntoView({ behavior: "smooth", block: "start" });
    toast("Analysis complete ✓");
  } catch (e) { toast("Error: " + e.message, 4000); }
  finally { btn.classList.remove("spin"); btn.textContent = "Run Analysis"; }
});

function renderMapTabs() {
  const a = state.ana; if (!a) return;
  $("mapTabs").innerHTML = a.maps.map((m, i) =>
    `<span class="mtab ${i === a.active ? "active" : ""}" data-i="${i}">${m.label}</span>`).join("");
  $("mapTabs").querySelectorAll(".mtab").forEach((el) =>
    el.addEventListener("click", () => { a.active = +el.dataset.i; renderMapTabs(); }));
  const m = a.maps[a.active];
  $("anaMap").src = img(m.png);
  $("mapDesc").textContent = analyzeDesc(m.label);
  const lg = $("mapLegend");
  if (m.legend && m.legend.length) {
    lg.style.display = "";
    lg.innerHTML = m.legend.slice(0, 8).map((r) => {
      const c = r.color ? `rgb(${r.color[0]},${r.color[1]},${r.color[2]})` : "#888";
      return `<div class="row"><span class="sw" style="background:${c}"></span>${r.name} · ${r.pct}%</div>`;
    }).join("");
  } else { lg.style.display = "none"; }
}
