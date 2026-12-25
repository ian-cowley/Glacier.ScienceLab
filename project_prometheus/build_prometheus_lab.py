#!/usr/bin/env python3
"""Builds the single-file offline PROJECT PROMETHEUS Master Lab HTML5 studio."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
zoo = json.loads((ROOT / "colab" / "nca_zoo_weights.json").read_text(encoding="utf-8"))
s1 = json.loads((ROOT / "colab" / "stage1_fno_summary.json").read_text(encoding="utf-8"))
s2 = json.loads((ROOT / "colab" / "stage2_nca_summary.json").read_text(encoding="utf-8"))

payload = json.dumps({"zoo": zoo, "s1": s1, "s2": s2}, separators=(",", ":"))
payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PROJECT PROMETHEUS — Neural Fluid Operator &amp; Self-Healing Zoo</title>
<style>
:root {
  --bg: #05080f;
  --panel: #0d121d;
  --panel-2: #141c2c;
  --border: #243048;
  --gold: #d9b26f;
  --gold-soft: rgba(217, 178, 111, 0.18);
  --cyan: #5eead4;
  --text: #eee8dc;
  --muted: #8c97ad;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0;
  background: radial-gradient(circle at 22% 10%, #162036 0%, #05080f 65%);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.45;
}
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
.wrap { max-width: 1460px; margin: 0 auto; padding: 18px 20px 60px; }
.hero {
  background: var(--panel); border: 1px solid rgba(217, 178, 111, 0.36); border-radius: 18px;
  padding: 20px 24px; display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 14px;
  box-shadow: 0 20px 54px rgba(0, 0, 0, 0.5);
}
.hero h1 { margin: 0; font-size: 1.48rem; letter-spacing: 0.2em; color: var(--gold); }
.hero p { margin: 3px 0 0; color: var(--muted); font-size: 0.86rem; }
.kpi-bar { display: flex; flex-wrap: wrap; gap: 10px; }
.kpi { background: var(--panel-2); border: 1px solid var(--border); border-radius: 11px; padding: 7px 13px; }
.kpi span { display: block; font-size: 0.65rem; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
.kpi strong { font-size: 1.02rem; color: var(--cyan); }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 14px; }
.tab-btn {
  padding: 9px 16px; border-radius: 10px; font-weight: 600; font-size: 0.84rem;
  background: var(--panel); border: 1px solid var(--border); color: var(--text); cursor: pointer;
}
.tab-btn.active { background: var(--gold-soft); border-color: var(--gold); color: #f8e4bc; }
.panel { background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 18px; box-shadow: 0 18px 46px rgba(0, 0, 0, 0.35); }
.hidden { display: none !important; }
.split { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 18px; align-items: start; }
@media (max-width: 980px) { .split { grid-template-columns: 1fr; } }
.stage {
  background: #04070c; border: 1px solid var(--border); border-radius: 14px;
  display: flex; align-items: center; justify-content: center; padding: 14px;
}
canvas.dish {
  width: min(64vmin, 560px); height: min(64vmin, 560px); max-width: 100%; aspect-ratio: 1/1;
  border-radius: 12px; cursor: crosshair; touch-action: none; border: 1px solid rgba(94, 234, 212, 0.28);
}
canvas.pixel { image-rendering: pixelated; }
.dock { display: flex; flex-direction: column; gap: 12px; }
.card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 12px 13px; }
.card h3 { margin: 0 0 8px; font-size: 0.72rem; letter-spacing: 0.13em; text-transform: uppercase; color: var(--gold); }
.grid2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
button, select {
  font: inherit; font-size: 0.79rem; color: var(--text); background: #1a2335;
  border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; cursor: pointer;
}
button:hover { border-color: var(--gold); }
button.active { background: var(--gold-soft); border-color: var(--gold); color: #f8e4bc; font-weight: 600; }
.stat { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); padding: 3px 0; }
.stat strong { color: var(--text); }
.hint { font-size: 0.77rem; color: var(--muted); line-height: 1.48; }
.media-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 16px; }
@media (max-width: 900px) { .media-grid { grid-template-columns: 1fr; } }
.media-card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
.media-card video { width: 100%; aspect-ratio: 16/9; display: block; background: #03050a; }
.media-card .mb { padding: 12px 14px; }
.media-card h4 { margin: 0 0 4px; font-size: 0.96rem; }
.media-card p { margin: 0; font-size: 0.81rem; color: var(--muted); }
.gal { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 16px; }
.shot { background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; cursor: zoom-in; margin: 0; }
.shot img { width: 100%; aspect-ratio: 16/10; object-fit: cover; display: block; background: #04070c; }
.shot figcaption { padding: 8px 10px; font-size: 0.78rem; color: var(--muted); }
.shot figcaption strong { display: block; color: var(--text); }
.links { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.lnk {
  text-decoration: none; padding: 8px 13px; border-radius: 9px; font-size: 0.81rem; font-weight: 600;
  background: var(--gold-soft); border: 1px solid var(--gold); color: #f8e4bc;
}
.lnk.alt { background: var(--panel-2); border-color: var(--border); color: var(--text); }
.lb { position: fixed; inset: 0; background: rgba(3, 5, 10, 0.92); display: none; align-items: center; justify-content: center; z-index: 999; padding: 24px; cursor: zoom-out; }
.lb.open { display: flex; }
.lb img { max-width: 94vw; max-height: 88vh; border-radius: 12px; border: 1px solid rgba(217, 178, 111, 0.5); }
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div>
      <h1>PROJECT PROMETHEUS</h1>
      <p>Scratch-Trained Spectral Neural Fluid Operator (FNO2d) &bull; 4-Species Self-Healing Neural Zoo &bull; 3D Liquid-Gold Turbulence</p>
    </div>
    <div class="kpi-bar">
      <div class="kpi"><span>FNO2d Speedup</span><strong class="mono" id="k-speed">-</strong></div>
      <div class="kpi"><span>1-Step Rel L2</span><strong class="mono" id="k-l2">-</strong></div>
      <div class="kpi"><span>FNO Params</span><strong class="mono" id="k-par">-</strong></div>
      <div class="kpi"><span>NCA Species</span><strong class="mono">4 Live</strong></div>
    </div>
  </header>

  <nav class="tabs">
    <button class="tab-btn active" data-tab="zoo" type="button">1. Self-Healing Neural Zoo (4 Species)</button>
    <button class="tab-btn" data-tab="fluid" type="button">2. Interactive Navier&ndash;Stokes Fluid</button>
    <button class="tab-btn" data-tab="cinema" type="button">3. Cinema, FNO Plate &amp; Vault</button>
  </nav>

  <main>
    <section id="tab-zoo" class="panel">
      <div class="split">
        <div class="stage">
          <canvas id="zoo-canvas" class="dish pixel" width="48" height="48"></canvas>
        </div>
        <aside class="dock">
          <div class="card">
            <h3>Select Trained Organism</h3>
            <div class="grid2" id="zoo-species-btns"></div>
          </div>
          <div class="card">
            <h3>Scalpel &amp; Playback</h3>
            <div class="grid2">
              <button id="zoo-seed" type="button">1-px Seed</button>
              <button id="zoo-slice" type="button">Slice 50% Off!</button>
              <button id="zoo-pause" type="button">Pause</button>
              <button id="zoo-step" type="button">Step +1</button>
            </div>
            <div style="margin-top:8px">
              <label style="font-size:0.74rem;color:var(--muted);display:block;margin-bottom:4px">Neural Channel View</label>
              <select id="zoo-ch" style="width:100%">
                <option value="rgba">Visible RGBA Organism</option>
                <option value="4">Hidden Channel 4</option>
                <option value="6">Hidden Channel 6</option>
                <option value="9">Hidden Channel 9</option>
                <option value="12">Hidden Channel 12</option>
              </select>
            </div>
          </div>
          <div class="card">
            <h3>Live Regeneration Telemetry</h3>
            <div class="stat"><span>Step</span><strong class="mono" id="z-step">0</strong></div>
            <div class="stat"><span>Alive Cells</span><strong class="mono" id="z-alive">1</strong></div>
            <div class="stat"><span>Live MSE</span><strong class="mono" id="z-mse">0.0000</strong></div>
            <div class="stat"><span>Colab Healed MSE</span><strong class="mono" id="z-ref">-</strong></div>
          </div>
          <div class="card">
            <p class="hint">Drag anywhere across the organism to amputate wings, shells, tentacles, or crystal arms. Every pixel runs the real <strong>48&rarr;96&rarr;16 PyTorch neural network</strong> trained on Colab CUDA.</p>
          </div>
        </aside>
      </div>
    </section>

    <section id="tab-fluid" class="panel hidden">
      <div class="split">
        <div class="stage">
          <canvas id="fluid-canvas" class="dish" width="128" height="128"></canvas>
        </div>
        <aside class="dock">
          <div class="card">
            <h3>Stable-Fluids Navier&ndash;Stokes</h3>
            <div class="grid2">
              <button class="dye-btn active" data-dye="gold" type="button">Molten Gold</button>
              <button class="dye-btn" data-dye="cyan" type="button">Bio Cyan</button>
              <button class="dye-btn" data-dye="plasma" type="button">Plasma Mix</button>
              <button id="fl-clear" type="button">Clear Basin</button>
            </div>
            <div style="margin-top:8px">
              <button id="fl-burst" type="button" style="width:100%">Inject Dual Vortex Jet</button>
            </div>
          </div>
          <div class="card">
            <p class="hint">Drag across the <strong>128&times;128 real-time 2D Navier&ndash;Stokes solver</strong> (semi-Lagrangian advection + Jacobi pressure projection + vorticity confinement) to paint swirling Kelvin&ndash;Helmholtz eddies at 60 FPS.</p>
          </div>
        </aside>
      </div>
    </section>

    <section id="tab-cinema" class="panel hidden">
      <div class="media-grid">
        <article class="media-card">
          <video controls preload="metadata" poster="colab/prometheus_turbulence_contact_sheet.png">
            <source src="colab/prometheus_turbulence_4k.mp4" type="video/mp4">
          </video>
          <div class="mb">
            <h4>PROMETHEUS — 4K Turbulence &amp; FNO Showdown (3840&times;2160, 30fps)</h4>
            <p>Act I: 512&times;512 CUDA Navier&ndash;Stokes &bull; Act II: Ground-Truth DNS vs. scratch-trained FNO2d &bull; Act III: 600,000 golden/cyan silk filaments.</p>
          </div>
        </article>
        <article class="media-card">
          <video controls preload="metadata" poster="cinema/prometheus_liquid_gold_cycles.png">
            <source src="cinema/prometheus_liquid_gold_3d.mp4" type="video/mp4">
          </video>
          <div class="mb">
            <h4>3D Liquid-Gold Vortex Relief (1080p24 Blender 5.3)</h4>
            <p>Real Colab Navier&ndash;Stokes vorticity field displacing a glossy 220&times;220 molten-gold &amp; obsidian-teal surface on RTX 4060.</p>
          </div>
        </article>
      </div>
      <div class="gal">
        <figure class="shot" data-src="colab/prometheus_fno_paper_plate_4k.png">
          <img src="colab/prometheus_fno_paper_plate_4k.png" alt="FNO2d Scientific Paper Plate 4K">
          <figcaption><strong>FNO2d Scientific Benchmark Plate (4K)</strong>Energy spectrum E(k) vs k^-3 cascade, convergence, rollout error, and error maps.</figcaption>
        </figure>
        <figure class="shot" data-src="colab/nca_zoo_regeneration_4k.png">
          <img src="colab/nca_zoo_regeneration_4k.png" alt="4-Species Neural Zoo 4K">
          <figcaption><strong>4-Species Neural Zoo (4K Proof)</strong>Butterfly, Nautilus, Jellyfish &amp; Glacier Crystal regenerating from 48% wounds.</figcaption>
        </figure>
        <figure class="shot" data-src="cinema/prometheus_liquid_gold_cycles.png">
          <img src="cinema/prometheus_liquid_gold_cycles.png" alt="Cycles OptiX Liquid Gold Hero Still">
          <figcaption><strong>Cycles OptiX Liquid-Gold Hero</strong>Path-traced molten-gold vorticity relief on laptop RTX 4060.</figcaption>
        </figure>
        <figure class="shot" data-src="colab/prometheus_turbulence_contact_sheet.png">
          <img src="colab/prometheus_turbulence_contact_sheet.png" alt="4K Turbulence Contact Sheet">
          <figcaption><strong>4K Turbulence Contact Sheet</strong>Acts I&ndash;III across 600 streamed UHD frames.</figcaption>
        </figure>
      </div>
      <div class="links">
        <a class="lnk" href="../project_genesis/genesis_living_lab.html">Open PROJECT GENESIS &rarr;</a>
        <a class="lnk alt" href="../resonance_suite/resonance_exhibition.html">Open RESONANCE Exhibition &rarr;</a>
        <a class="lnk alt" href="../orbital_harmonics.html">Open ORBITAL HARMONICS &rarr;</a>
      </div>
    </section>
  </main>
</div>

<div class="lb" id="lb"><img id="lb-img" alt="Zoomed plate"></div>

<script id="prom-data" type="application/json">__PROM_PAYLOAD__</script>
<script>
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("prom-data").textContent);
  document.getElementById("k-speed").textContent = (D.s1.speedup_x || 0) + "x";
  document.getElementById("k-l2").textContent = Number(D.s1.final_test_1step_rel_l2 || 0).toFixed(4);
  document.getElementById("k-par").textContent = ((D.s1.fno_params || 0) / 1e6).toFixed(2) + "M";

  let activeTab = "zoo";
  const tabs = document.querySelectorAll(".tab-btn");
  tabs.forEach(function (b) {
    b.addEventListener("click", function () {
      activeTab = b.getAttribute("data-tab");
      tabs.forEach(function (x) { x.classList.toggle("active", x === b); });
      ["zoo", "fluid", "cinema"].forEach(function (id) { document.getElementById("tab-" + id).classList.toggle("hidden", id !== activeTab); });
    });
  });

  const lb = document.getElementById("lb"), lbImg = document.getElementById("lb-img");
  document.querySelectorAll(".shot").forEach(function (s) { s.addEventListener("click", function () { lbImg.src = s.getAttribute("data-src"); lb.classList.add("open"); }); });
  lb.addEventListener("click", function () { lb.classList.remove("open"); });

  // ---------------- TAB 1: 4-SPECIES SELF-HEALING NEURAL ZOO ----------------
  const SPECIES = D.zoo.species;
  let curSp = null, NSIZE = 48, NCH = 16, NHID = 96, NPERC = 48;
  let w1, b1, w2, b2, targetArr, state, next, perc, hid, zSteps = 0, zPaused = false, zView = "rgba";

  function loadSpecies(sp) {
    curSp = sp;
    NSIZE = sp.grid_size; NCH = sp.channels; NHID = sp.hidden; NPERC = NCH * 3;
    w1 = new Float32Array(NHID * NPERC); b1 = new Float32Array(NHID);
    w2 = new Float32Array(NCH * NHID); b2 = new Float32Array(NCH);
    for (let o = 0; o < NHID; o++) { b1[o] = sp.b1[o]; for (let i = 0; i < NPERC; i++) w1[o * NPERC + i] = sp.w1[o][i]; }
    for (let o = 0; o < NCH; o++) { b2[o] = sp.b2[o]; for (let i = 0; i < NHID; i++) w2[o * NHID + i] = sp.w2[o][i]; }
    targetArr = new Float32Array(NSIZE * NSIZE * 4);
    for (let y = 0; y < NSIZE; y++) for (let x = 0; x < NSIZE; x++) {
      const p = sp.target_rgba_u8[y][x], k = (y * NSIZE + x) * 4;
      targetArr[k] = p[0] / 255; targetArr[k + 1] = p[1] / 255; targetArr[k + 2] = p[2] / 255; targetArr[k + 3] = p[3] / 255;
    }
    state = new Float32Array(NSIZE * NSIZE * NCH);
    next = new Float32Array(NSIZE * NSIZE * NCH);
    perc = new Float32Array(NPERC);
    hid = new Float32Array(NHID);
    resetSeed();
    document.getElementById("z-ref").textContent = Number(sp.healed_mse).toFixed(5);
  }
  function resetSeed() {
    state.fill(0);
    const mid = ((NSIZE >> 1) * NSIZE + (NSIZE >> 1)) * NCH;
    for (let c = 3; c < NCH; c++) state[mid + c] = 1.0;
    zSteps = 0;
  }
  function sliceHalf() {
    for (let y = 0; y < NSIZE; y++) for (let x = Math.floor(NSIZE * 0.52); x < NSIZE; x++) {
      const b = (y * NSIZE + x) * NCH; for (let c = 0; c < NCH; c++) state[b + c] = 0;
    }
  }
  function isAlive(arr, x, y) {
    for (let dy = -1; dy <= 1; dy++) {
      const yy = y + dy; if (yy < 0 || yy >= NSIZE) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx; if (xx < 0 || xx >= NSIZE) continue;
        if (arr[(yy * NSIZE + xx) * NCH + 3] > 0.1) return true;
      }
    }
    return false;
  }
  function stepNca(determ) {
    for (let y = 0; y < NSIZE; y++) {
      for (let x = 0; x < NSIZE; x++) {
        const base = (y * NSIZE + x) * NCH;
        if (!isAlive(state, x, y)) { for (let c = 0; c < NCH; c++) next[base + c] = 0; continue; }
        if (!determ && Math.random() > 0.5) { for (let c = 0; c < NCH; c++) next[base + c] = state[base + c]; continue; }
        for (let c = 0; c < NCH; c++) {
          let sx = 0, sy = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = y + dy; if (yy < 0 || yy >= NSIZE) continue;
            const wy = dy === 0 ? 2 : 1;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx; if (xx < 0 || xx >= NSIZE) continue;
              const v = state[(yy * NSIZE + xx) * NCH + c];
              if (dx !== 0) sx += v * dx * wy;
              if (dy !== 0) sy += v * dy * (dx === 0 ? 2 : 1);
            }
          }
          perc[c * 3] = state[base + c]; perc[c * 3 + 1] = sx * 0.125; perc[c * 3 + 2] = sy * 0.125;
        }
        for (let h = 0; h < NHID; h++) {
          let sum = b1[h], off = h * NPERC;
          for (let i = 0; i < NPERC; i++) sum += w1[off + i] * perc[i];
          hid[h] = sum > 0 ? sum : 0;
        }
        for (let c = 0; c < NCH; c++) {
          let sum = b2[c], off = c * NHID;
          for (let h = 0; h < NHID; h++) sum += w2[off + h] * hid[h];
          const nv = state[base + c] + sum;
          next[base + c] = nv > 4 ? 4 : (nv < -4 ? -4 : nv);
        }
      }
    }
    for (let y = 0; y < NSIZE; y++) for (let x = 0; x < NSIZE; x++) {
      if (!isAlive(next, x, y)) { const b = (y * NSIZE + x) * NCH; for (let c = 0; c < NCH; c++) next[b + c] = 0; }
    }
    const tmp = state; state = next; next = tmp; zSteps++;
  }
  function ncaStats() {
    let sum = 0, alive = 0;
    for (let i = 0; i < NSIZE * NSIZE; i++) {
      const b = i * NCH, t = i * 4;
      if (state[b + 3] > 0.1) alive++;
      for (let c = 0; c < 4; c++) { const d = state[b + c] - targetArr[t + c]; sum += d * d; }
    }
    return { mse: sum / (NSIZE * NSIZE * 4), alive: alive };
  }

  window.__PROM_API__ = { SPECIES: SPECIES, loadSpecies: loadSpecies, stepNca: stepNca, sliceHalf: sliceHalf, ncaStats: ncaStats, stepFluid: stepFluid, getFluidMax: function () { let m = 0; for (let i = 0; i < FN2; i++) m = Math.max(m, Math.abs(fu[i]), Math.abs(fv[i])); return m; } };

  const spBtns = document.getElementById("zoo-species-btns");
  SPECIES.forEach(function (sp, idx) {
    const b = document.createElement("button"); b.type = "button"; b.textContent = sp.label.split(" ").pop();
    b.title = sp.label; if (idx === 0) b.classList.add("active");
    b.addEventListener("click", function () {
      spBtns.querySelectorAll("button").forEach(function (x) { x.classList.remove("active"); });
      b.classList.add("active"); loadSpecies(sp); renderZoo();
    });
    spBtns.appendChild(b);
  });

  const zCanvas = document.getElementById("zoo-canvas");
  const zCtx = zCanvas.getContext("2d");
  const zImg = zCtx.createImageData(48, 48);
  let zDrag = false;
  function cutZoo(ev) {
    const r = zCanvas.getBoundingClientRect();
    const cx = Math.floor(((ev.clientX - r.left) / r.width) * NSIZE);
    const cy = Math.floor(((ev.clientY - r.top) / r.height) * NSIZE);
    for (let dy = -5; dy <= 5; dy++) for (let dx = -5; dx <= 5; dx++) {
      if (dx * dx + dy * dy > 26) continue;
      const xx = cx + dx, yy = cy + dy;
      if (xx >= 0 && xx < NSIZE && yy >= 0 && yy < NSIZE) { const b = (yy * NSIZE + xx) * NCH; for (let c = 0; c < NCH; c++) state[b + c] = 0; }
    }
  }
  zCanvas.addEventListener("pointerdown", function (ev) { zDrag = true; zCanvas.setPointerCapture(ev.pointerId); cutZoo(ev); });
  zCanvas.addEventListener("pointermove", function (ev) { if (zDrag) cutZoo(ev); });
  zCanvas.addEventListener("pointerup", function () { zDrag = false; });
  document.getElementById("zoo-seed").addEventListener("click", function () { resetSeed(); renderZoo(); });
  document.getElementById("zoo-slice").addEventListener("click", function () { sliceHalf(); renderZoo(); });
  document.getElementById("zoo-pause").addEventListener("click", function () { zPaused = !zPaused; this.textContent = zPaused ? "Resume" : "Pause"; this.classList.toggle("active", zPaused); });
  document.getElementById("zoo-step").addEventListener("click", function () { stepNca(false); renderZoo(); });
  document.getElementById("zoo-ch").addEventListener("change", function () { zView = this.value; renderZoo(); });

  function renderZoo() {
    const d = zImg.data;
    for (let i = 0; i < NSIZE * NSIZE; i++) {
      const b = i * NCH, o = i * 4;
      if (zView === "rgba") {
        const a = Math.max(0, Math.min(1, state[b + 3]));
        d[o] = Math.round((Math.max(0, Math.min(1, state[b])) + 0.025 * (1 - a)) * 255);
        d[o + 1] = Math.round((Math.max(0, Math.min(1, state[b + 1])) + 0.036 * (1 - a)) * 255);
        d[o + 2] = Math.round((Math.max(0, Math.min(1, state[b + 2])) + 0.06 * (1 - a)) * 255);
      } else {
        const ch = parseInt(zView, 10), v = state[b + ch];
        d[o] = Math.min(255, Math.max(0, Math.round(v * 200)));
        d[o + 1] = Math.min(255, Math.max(0, Math.round(Math.abs(v) * 145)));
        d[o + 2] = Math.min(255, Math.max(0, Math.round(-v * 210 + 30)));
      }
      d[o + 3] = 255;
    }
    zCtx.putImageData(zImg, 0, 0);
    const st = ncaStats();
    document.getElementById("z-step").textContent = String(zSteps);
    document.getElementById("z-alive").textContent = String(st.alive);
    document.getElementById("z-mse").textContent = st.mse.toFixed(5);
  }

  // ---------------- TAB 2: STABLE-FLUIDS 2D NAVIER-STOKES ----------------
  const FN = 128, FN2 = FN * FN;
  let fu = new Float32Array(FN2), fv = new Float32Array(FN2);
  let fu0 = new Float32Array(FN2), fv0 = new Float32Array(FN2);
  let fp = new Float32Array(FN2), fdiv = new Float32Array(FN2);
  let dr = new Float32Array(FN2), dg = new Float32Array(FN2), db = new Float32Array(FN2);
  let dr0 = new Float32Array(FN2), dg0 = new Float32Array(FN2), db0 = new Float32Array(FN2);
  let dyeMode = "gold";

  function advect(out, src, u, v, dt) {
    for (let j = 1; j < FN - 1; j++) {
      for (let i = 1; i < FN - 1; i++) {
        let x = i - dt * u[j * FN + i] * FN;
        let y = j - dt * v[j * FN + i] * FN;
        x = Math.max(0.5, Math.min(FN - 1.5, x));
        y = Math.max(0.5, Math.min(FN - 1.5, y));
        const i0 = Math.floor(x), j0 = Math.floor(y), sx = x - i0, sy = y - j0;
        const a = j0 * FN + i0, b = a + 1, c = a + FN, d = c + 1;
        out[j * FN + i] = ((1 - sx) * src[a] + sx * src[b]) * (1 - sy) + ((1 - sx) * src[c] + sx * src[d]) * sy;
      }
    }
  }
  function project(u, v) {
    for (let j = 1; j < FN - 1; j++) for (let i = 1; i < FN - 1; i++) {
      const k = j * FN + i;
      fdiv[k] = -0.5 * (u[k + 1] - u[k - 1] + v[k + FN] - v[k - FN]) / FN;
      fp[k] = 0;
    }
    for (let it = 0; it < 14; it++) {
      for (let j = 1; j < FN - 1; j++) for (let i = 1; i < FN - 1; i++) {
        const k = j * FN + i;
        fp[k] = (fdiv[k] + fp[k - 1] + fp[k + 1] + fp[k - FN] + fp[k + FN]) * 0.25;
      }
    }
    for (let j = 1; j < FN - 1; j++) for (let i = 1; i < FN - 1; i++) {
      const k = j * FN + i;
      u[k] -= 0.5 * FN * (fp[k + 1] - fp[k - 1]);
      v[k] -= 0.5 * FN * (fp[k + FN] - fp[k - FN]);
    }
  }
  function injectJet(cx, cy, vx, vy, col) {
    for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) {
      if (dx * dx + dy * dy > 18) continue;
      const i = cx + dx, j = cy + dy;
      if (i > 1 && i < FN - 2 && j > 1 && j < FN - 2) {
        const k = j * FN + i;
        fu[k] = Math.max(-2, Math.min(2, fu[k] + vx));
        fv[k] = Math.max(-2, Math.min(2, fv[k] + vy));
        dr[k] = Math.min(1.5, dr[k] + col[0]);
        dg[k] = Math.min(1.5, dg[k] + col[1]);
        db[k] = Math.min(1.5, db[k] + col[2]);
      }
    }
  }
  function burstJets() {
    injectJet(30, 64, 1.15, 0.14, [1.1, 0.85, 0.35]);
    injectJet(98, 64, -1.15, -0.14, [0.25, 0.95, 1.05]);
  }
  function stepFluid(dt) {
    fu0.set(fu); fv0.set(fv);
    advect(fu, fu0, fu0, fv0, dt);
    advect(fv, fv0, fu0, fv0, dt);
    project(fu, fv);
    dr0.set(dr); dg0.set(dg); db0.set(db);
    advect(dr, dr0, fu, fv, dt);
    advect(dg, dg0, fu, fv, dt);
    advect(db, db0, fu, fv, dt);
    for (let i = 0; i < FN2; i++) { dr[i] *= 0.992; dg[i] *= 0.992; db[i] *= 0.992; fu[i] *= 0.995; fv[i] *= 0.995; }
  }
  const fCanvas = document.getElementById("fluid-canvas");
  const fCtx = fCanvas.getContext("2d");
  const fImg = fCtx.createImageData(FN, FN);
  let fDrag = false, fLx = 0, fLy = 0;
  fCanvas.addEventListener("pointerdown", function (ev) { fDrag = true; fLx = ev.clientX; fLy = ev.clientY; fCanvas.setPointerCapture(ev.pointerId); });
  fCanvas.addEventListener("pointermove", function (ev) {
    if (!fDrag) return;
    const r = fCanvas.getBoundingClientRect();
    const cx = Math.floor(((ev.clientX - r.left) / r.width) * FN);
    const cy = Math.floor(((ev.clientY - r.top) / r.height) * FN);
    const vx = (ev.clientX - fLx) * 0.08, vy = (ev.clientY - fLy) * 0.08;
    fLx = ev.clientX; fLy = ev.clientY;
    const col = dyeMode === "gold" ? [0.95, 0.72, 0.25] : (dyeMode === "cyan" ? [0.22, 0.92, 0.98] : [0.92, 0.35, 0.75]);
    injectJet(cx, cy, vx, vy, col);
  });
  fCanvas.addEventListener("pointerup", function () { fDrag = false; });
  document.querySelectorAll(".dye-btn").forEach(function (b) {
    b.addEventListener("click", function () {
      dyeMode = b.getAttribute("data-dye");
      document.querySelectorAll(".dye-btn").forEach(function (x) { x.classList.toggle("active", x === b); });
    });
  });
  document.getElementById("fl-clear").addEventListener("click", function () { fu.fill(0); fv.fill(0); dr.fill(0); dg.fill(0); db.fill(0); });
  document.getElementById("fl-burst").addEventListener("click", burstJets);

  function renderFluid() {
    const d = fImg.data;
    for (let i = 0; i < FN2; i++) {
      const o = i * 4;
      d[o] = Math.min(255, Math.round(6 + dr[i] * 240));
      d[o + 1] = Math.min(255, Math.round(10 + dg[i] * 235));
      d[o + 2] = Math.min(255, Math.round(18 + db[i] * 240));
      d[o + 3] = 255;
    }
    fCtx.putImageData(fImg, 0, 0);
  }

  loadSpecies(SPECIES[0]);
  burstJets();
  renderZoo();

  function tick() {
    if (activeTab === "zoo" && !zPaused) { stepNca(false); renderZoo(); }
    else if (activeTab === "fluid") { stepFluid(0.016); renderFluid(); }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""

out = ROOT / "prometheus_master_lab.html"
out.write_text(HTML.replace("__PROM_PAYLOAD__", payload), encoding="utf-8")
print(f"[build] Wrote {out} ({out.stat().st_size:,} B)")
