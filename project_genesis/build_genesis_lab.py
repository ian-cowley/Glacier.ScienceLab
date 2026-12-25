#!/usr/bin/env python3
"""Builds the single-file offline interactive PROJECT GENESIS Living Lab HTML5 app.

Embeds:
  - REAL Colab PyTorch-trained Growing NCA weights (nca_trained_weights.json)
  - REAL Colab evolved Lenia species genomes (evolved_lenia_species.json)
  - REAL EVO-X1 24-core 2,304-world Gray-Scott phase map (turing_phase_map.json)
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
nca = json.loads((ROOT / "colab" / "nca_trained_weights.json").read_text(encoding="utf-8"))
lenia = json.loads((ROOT / "colab" / "evolved_lenia_species.json").read_text(encoding="utf-8"))
turing = json.loads((ROOT / "evox1" / "turing_phase_map.json").read_text(encoding="utf-8"))

payload = json.dumps({"nca": nca, "lenia": lenia, "turing": turing}, separators=(",", ":"))
payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PROJECT GENESIS — Living Neural &amp; Artificial Life Laboratory</title>
<style>
:root {
  --bg: #05080f;
  --panel: #0d121d;
  --panel-2: #131a29;
  --border: #232f46;
  --gold: #d9b26f;
  --gold-soft: rgba(217, 178, 111, 0.18);
  --cyan: #5eead4;
  --pink: #f472b6;
  --text: #eee8dc;
  --muted: #8d98ae;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  background: radial-gradient(circle at 28% 12%, #131d30 0%, #05080f 65%);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.45;
}
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; }
.shell { max-width: 1460px; margin: 0 auto; padding: 18px 20px 56px; }
.topbar {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  background: var(--panel); border: 1px solid rgba(217, 178, 111, 0.34); border-radius: 16px;
  padding: 18px 22px; box-shadow: 0 18px 50px rgba(0, 0, 0, 0.45);
}
.topbar h1 { margin: 0; font-size: 1.4rem; letter-spacing: 0.2em; color: var(--gold); }
.topbar p { margin: 3px 0 0; color: var(--muted); font-size: 0.84rem; }
.pills { display: flex; flex-wrap: wrap; gap: 8px; }
.pill { font-size: 0.75rem; padding: 4px 10px; border-radius: 999px; background: var(--panel-2); border: 1px solid var(--border); color: var(--muted); }
.pill strong { color: var(--cyan); }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 14px; }
.tab-btn {
  padding: 9px 15px; border-radius: 10px; font-weight: 600; font-size: 0.84rem;
  background: var(--panel); border: 1px solid var(--border); color: var(--text); cursor: pointer;
}
.tab-btn:hover { border-color: var(--gold); }
.tab-btn.active { background: var(--gold-soft); border-color: var(--gold); color: #f8e4bc; }
.panel {
  background: var(--panel); border: 1px solid var(--border); border-radius: 16px; padding: 18px;
  box-shadow: 0 18px 46px rgba(0, 0, 0, 0.35);
}
.hidden { display: none !important; }
.split { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 18px; align-items: start; }
@media (max-width: 980px) { .split { grid-template-columns: 1fr; } }
.stage-box {
  background: #04070c; border: 1px solid var(--border); border-radius: 14px;
  display: flex; align-items: center; justify-content: center; padding: 14px; position: relative;
}
canvas.dish {
  width: min(64vmin, 560px); height: min(64vmin, 560px); max-width: 100%; aspect-ratio: 1/1;
  border-radius: 12px; cursor: crosshair; touch-action: none; image-rendering: pixelated;
  background: #050910; border: 1px solid rgba(94, 234, 212, 0.25);
}
canvas.smooth { image-rendering: auto; }
.dock { display: flex; flex-direction: column; gap: 12px; }
.card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 12px 13px; }
.card h3 { margin: 0 0 8px; font-size: 0.72rem; letter-spacing: 0.13em; text-transform: uppercase; color: var(--gold); }
.row { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
button, select {
  font: inherit; font-size: 0.79rem; color: var(--text); background: #1a2335;
  border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; cursor: pointer;
}
button:hover, select:hover { border-color: var(--gold); }
button.active { background: var(--gold-soft); border-color: var(--gold); color: #f8e4bc; font-weight: 600; }
button.on { background: rgba(94, 234, 212, 0.16); border-color: var(--cyan); color: var(--cyan); font-weight: 600; }
.stat-line { display: flex; justify-content: space-between; font-size: 0.8rem; color: var(--muted); padding: 3px 0; }
.stat-line strong { color: var(--text); }
.hint { font-size: 0.78rem; color: var(--muted); line-height: 1.48; }
.phase-canvas { width: 100%; aspect-ratio: 1/1; border-radius: 9px; border: 1px solid var(--border); cursor: pointer; image-rendering: pixelated; }
.landmark-list { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 8px; }
.lm-btn { font-size: 0.72rem; padding: 4px 8px; }
.media-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 16px; }
@media (max-width: 900px) { .media-grid { grid-template-columns: 1fr; } }
.media-card { background: var(--panel-2); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; }
.media-card video { width: 100%; aspect-ratio: 16/9; display: block; background: #03050a; }
.media-card .mb { padding: 12px 14px; }
.media-card h4 { margin: 0 0 4px; font-size: 0.96rem; }
.media-card p { margin: 0; font-size: 0.81rem; color: var(--muted); }
.gal-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-top: 16px; }
.shot { background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; cursor: zoom-in; margin: 0; }
.shot img { width: 100%; aspect-ratio: 16/10; object-fit: cover; display: block; background: #05080f; }
.shot figcaption { padding: 8px 10px; font-size: 0.78rem; color: var(--muted); }
.shot figcaption strong { display: block; color: var(--text); }
.dl-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 16px; }
.btn-link {
  text-decoration: none; display: inline-flex; align-items: center; padding: 8px 13px; border-radius: 9px;
  background: var(--gold-soft); border: 1px solid var(--gold); color: #f8e4bc; font-size: 0.81rem; font-weight: 600;
}
.btn-link.alt { background: var(--panel-2); border-color: var(--border); color: var(--text); }
.lb { position: fixed; inset: 0; background: rgba(3, 5, 10, 0.92); display: none; align-items: center; justify-content: center; z-index: 999; padding: 24px; cursor: zoom-out; }
.lb.open { display: flex; }
.lb img { max-width: 94vw; max-height: 88vh; border-radius: 12px; border: 1px solid rgba(217, 178, 111, 0.5); }
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div>
      <h1>PROJECT GENESIS</h1>
      <p>Live PyTorch-Trained Neural Regeneration &bull; Evolved Continuous Lenia &bull; 2,304-World Turing Phase Map &bull; 4D Spacetime Fossil</p>
    </div>
    <div class="pills">
      <span class="pill">NCA Weights: <strong>Real Colab CUDA</strong></span>
      <span class="pill">Lenia Species: <strong>8 Evolved</strong></span>
      <span class="pill">Phase Map: <strong>EVO-X1 24-Core</strong></span>
      <span class="pill">Zero-CDN Offline</span>
    </div>
  </header>

  <nav class="tabs">
    <button class="tab-btn active" data-tab="nca" type="button">1. Neural Regeneration (NCA)</button>
    <button class="tab-btn" data-tab="lenia" type="button">2. Evolved Lenia Ocean</button>
    <button class="tab-btn" data-tab="turing" type="button">3. Turing &amp; 2,304-World Map</button>
    <button class="tab-btn" data-tab="cinema" type="button">4. Cinema, 4K Prints &amp; 3D Fossil</button>
  </nav>

  <main>
    <!-- TAB 1: REAL PYTORCH NCA -->
    <section id="tab-nca" class="panel">
      <div class="split">
        <div class="stage-box">
          <canvas id="nca-canvas" class="dish" width="48" height="48"></canvas>
        </div>
        <aside class="dock">
          <div class="card">
            <h3>Living Organism Controls</h3>
            <div class="row">
              <button id="nca-seed" type="button">Reset to 1-px Seed</button>
              <button id="nca-slice" type="button">Slice 50% Off!</button>
              <button id="nca-pause" type="button">Pause</button>
              <button id="nca-step" type="button">Step +1</button>
            </div>
            <div style="margin-top:8px">
              <label style="font-size:0.74rem;color:var(--muted);display:block;margin-bottom:4px">Inspect Neural Channel</label>
              <select id="nca-view" style="width:100%">
                <option value="rgba">Visible RGBA Organism</option>
                <option value="4">Hidden Channel 4 (Signal)</option>
                <option value="5">Hidden Channel 5 (Signal)</option>
                <option value="6">Hidden Channel 6 (Signal)</option>
                <option value="7">Hidden Channel 7 (Signal)</option>
                <option value="8">Hidden Channel 8 (Signal)</option>
              </select>
            </div>
          </div>
          <div class="card">
            <h3>Live Neural Telemetry</h3>
            <div class="stat-line"><span>Step</span><strong class="mono" id="nca-steps">0</strong></div>
            <div class="stat-line"><span>Target MSE</span><strong class="mono" id="nca-mse">0.0000</strong></div>
            <div class="stat-line"><span>Alive Cells</span><strong class="mono" id="nca-alive">1</strong></div>
            <div class="stat-line"><span>Colab Train Mature MSE</span><strong class="mono" id="nca-ref-mat">-</strong></div>
            <div class="stat-line"><span>Colab Train Healed MSE</span><strong class="mono" id="nca-ref-heal">-</strong></div>
          </div>
          <div class="card">
            <h3>Laser Scalpel Tool</h3>
            <p class="hint">Click and drag across the living organism to blast away cells! Every single pixel runs the <strong>exact 36&rarr;48&rarr;12 neural network</strong> trained on Google Colab CUDA &mdash; watch its missing arms regrow autonomously from local cell-to-cell signaling.</p>
          </div>
        </aside>
      </div>
    </section>

    <!-- TAB 2: EVOLVED LENIA OCEAN -->
    <section id="tab-lenia" class="panel hidden">
      <div class="split">
        <div class="stage-box">
          <canvas id="lenia-canvas" class="dish smooth" width="128" height="128"></canvas>
        </div>
        <aside class="dock">
          <div class="card">
            <h3>Colab-Evolved Species</h3>
            <select id="lenia-species" style="width:100%;margin-bottom:8px"></select>
            <div class="row">
              <button id="lenia-spawn" type="button">Spawn Colony</button>
              <button id="lenia-clear" type="button">Reset Dish</button>
              <button id="lenia-audio" type="button">Audio: Off</button>
              <button id="lenia-pause" type="button">Pause</button>
            </div>
          </div>
          <div class="card">
            <h3>Genome Parameters</h3>
            <div class="stat-line"><span>Radius R</span><strong class="mono" id="len-r">-</strong></div>
            <div class="stat-line"><span>Growth Center &mu;</span><strong class="mono" id="len-mu">-</strong></div>
            <div class="stat-line"><span>Width &sigma;</span><strong class="mono" id="len-sig">-</strong></div>
            <div class="stat-line"><span>Biomass</span><strong class="mono" id="len-mass">0.000</strong></div>
          </div>
          <div class="card">
            <h3>Petri Dish Tool</h3>
            <p class="hint">Click anywhere in the petri dish to seed a new living ring colony of the selected Colab-evolved species! Toggle <strong>Audio: On</strong> (or press <strong>M</strong>) for a soft generative chord tracking total live biomass.</p>
          </div>
        </aside>
      </div>
    </section>

    <!-- TAB 3: TURING & EVO-X1 PHASE MAP -->
    <section id="tab-turing" class="panel hidden">
      <div class="split">
        <div class="stage-box">
          <canvas id="turing-canvas" class="dish smooth" width="144" height="144"></canvas>
        </div>
        <aside class="dock">
          <div class="card">
            <h3>EVO-X1 48&times;48 Phase Map (2,304 Worlds)</h3>
            <canvas id="phase-canvas" class="phase-canvas" width="48" height="48"></canvas>
            <div class="stat-line" style="margin-top:6px"><span>Feed F</span><strong class="mono" id="tur-f">0.0370</strong></div>
            <div class="stat-line"><span>Kill k</span><strong class="mono" id="tur-k">0.0600</strong></div>
            <div class="row" style="margin-top:6px">
              <button id="tur-seed" type="button">Reseed Dish</button>
              <button id="tur-pause" type="button">Pause</button>
            </div>
          </div>
          <div class="card">
            <h3>Curated Regimes</h3>
            <div class="landmark-list" id="tur-landmarks"></div>
          </div>
        </aside>
      </div>
    </section>

    <!-- TAB 4: CINEMA, 4K PRINTS & 3D FOSSIL -->
    <section id="tab-cinema" class="panel hidden">
      <div class="media-grid">
        <article class="media-card">
          <video controls preload="metadata" poster="colab/genesis_reef_contact_sheet.png">
            <source src="colab/genesis_reef_4k.mp4" type="video/mp4">
          </video>
          <div class="mb">
            <h4>GENESIS REEF — 4K Multi-Species Ecosystem (3840&times;2160, 30fps)</h4>
            <p>Streamed live on Google Colab CUDA &bull; 540 frames &bull; 512&times;512 3-species coupled Lenia ecosystem with deep-sea stereo score.</p>
          </div>
        </article>
        <article class="media-card">
          <video controls preload="metadata" poster="cinema/genesis_fossil_hero_cycles.png">
            <source src="cinema/genesis_fossil_turntable.mp4" type="video/mp4">
          </video>
          <div class="mb">
            <h4>4D Spacetime Fossil — 360&deg; Museum Turntable (1080p24)</h4>
            <p>Blender 5.3 (Baku GPU, RTX 4060) &bull; Colab-evolved Genesis-1 organism extruded across time onto a Sculta anodized-brass plinth.</p>
          </div>
        </article>
      </div>

      <div class="gal-grid">
        <figure class="shot" data-src="colab/nca_regeneration_proof.png">
          <img src="colab/nca_regeneration_proof.png" alt="NCA Regeneration Proof">
          <figcaption><strong>NCA Wound-Healing Proof</strong>1-px seed &rarr; mature &rarr; sliced 48% &rarr; full neural regeneration!</figcaption>
        </figure>
        <figure class="shot" data-src="colab/lenia_species_atlas_4k.png">
          <img src="colab/lenia_species_atlas_4k.png" alt="Evolved Lenia Taxonomy Atlas 4K">
          <figcaption><strong>Evolved Lenia Taxonomy Atlas (4K)</strong>8 diverse living species discovered across 2,048 GPU universes.</figcaption>
        </figure>
        <figure class="shot" data-src="evox1/turing_phase_atlas_4k.png">
          <img src="evox1/turing_phase_atlas_4k.png" alt="EVO-X1 2,304-World Turing Phase Atlas 4K">
          <figcaption><strong>EVO-X1 2,304-World Turing Phase Atlas (4K)</strong>3.22M Gray-Scott PDE steps computed in 15.9s across 24 CPU cores.</figcaption>
        </figure>
        <figure class="shot" data-src="cinema/genesis_fossil_hero_cycles.png">
          <img src="cinema/genesis_fossil_hero_cycles.png" alt="Cycles OptiX Spacetime Fossil Hero">
          <figcaption><strong>Cycles OptiX Spacetime Fossil Still</strong>Path-traced 81,828-vertex sculpture on Sculta brass museum pedestal.</figcaption>
        </figure>
        <figure class="shot" data-src="cad/specimen_pedestal_quad.png">
          <img src="cad/specimen_pedestal_quad.png" alt="Sculta Specimen Pedestal CAD">
          <figcaption><strong>Sculta Specimen Pedestal (7/7 WT=ok)</strong>Anodized obsidian &amp; brushed-brass museum plinth (7.5 ms build).</figcaption>
        </figure>
        <figure class="shot" data-src="colab/genesis_reef_contact_sheet.png">
          <img src="colab/genesis_reef_contact_sheet.png" alt="Genesis Reef 4K Contact Sheet">
          <figcaption><strong>GENESIS REEF Contact Sheet</strong>Frames 45&ndash;520 of the 4K UHD 3-species ecosystem film.</figcaption>
        </figure>
      </div>

      <div class="dl-row">
        <a class="btn-link" href="cinema/genesis_spacetime_fossil.stl" download>genesis_spacetime_fossil.stl (3D Print!)</a>
        <a class="btn-link alt" href="cad/specimen_pedestal.3mf" download>specimen_pedestal.3mf</a>
        <a class="btn-link alt" href="cad/specimen_pedestal.step" download>specimen_pedestal.step</a>
        <a class="btn-link alt" href="cad/specimen_pedestal_blueprint.svg">specimen_pedestal_blueprint.svg</a>
        <a class="btn-link alt" href="../resonance_suite/resonance_exhibition.html">Open RESONANCE Exhibition &rarr;</a>
      </div>
    </section>
  </main>
</div>

<div class="lb" id="lb"><img id="lb-img" alt="Zoomed image"></div>

<script id="genesis-data" type="application/json">__GENESIS_PAYLOAD__</script>
<script>
(function () {
  "use strict";
  const DATA = JSON.parse(document.getElementById("genesis-data").textContent);

  // ---------------- TABS & LIGHTBOX ----------------
  const tabs = document.querySelectorAll(".tab-btn");
  tabs.forEach(function (b) {
    b.addEventListener("click", function () {
      const t = b.getAttribute("data-tab");
      tabs.forEach(function (x) { x.classList.toggle("active", x === b); });
      ["nca", "lenia", "turing", "cinema"].forEach(function (id) {
        document.getElementById("tab-" + id).classList.toggle("hidden", id !== t);
      });
    });
  });
  const lb = document.getElementById("lb"), lbImg = document.getElementById("lb-img");
  document.querySelectorAll(".shot").forEach(function (f) {
    f.addEventListener("click", function () { lbImg.src = f.getAttribute("data-src"); lb.classList.add("open"); });
  });
  lb.addEventListener("click", function () { lb.classList.remove("open"); });

  // ---------------- TAB 1: REAL GROWING NCA ----------------
  const NCA = DATA.nca;
  const NSIZE = NCA.grid_size, NCH = NCA.channels, NHID = NCA.hidden, NPERC = NCH * 3;
  const w1 = new Float32Array(NHID * NPERC);
  const b1 = new Float32Array(NHID);
  const w2 = new Float32Array(NCH * NHID);
  const b2 = new Float32Array(NCH);
  for (let o = 0; o < NHID; o++) {
    b1[o] = NCA.b1[o];
    for (let i = 0; i < NPERC; i++) w1[o * NPERC + i] = NCA.w1[o][i];
  }
  for (let o = 0; o < NCH; o++) {
    b2[o] = NCA.b2[o];
    for (let i = 0; i < NHID; i++) w2[o * NHID + i] = NCA.w2[o][i];
  }
  const targetArr = new Float32Array(NSIZE * NSIZE * 4);
  for (let y = 0; y < NSIZE; y++) {
    for (let x = 0; x < NSIZE; x++) {
      const p = NCA.target_rgba_u8[y][x];
      const k = (y * NSIZE + x) * 4;
      targetArr[k] = p[0] / 255; targetArr[k + 1] = p[1] / 255; targetArr[k + 2] = p[2] / 255; targetArr[k + 3] = p[3] / 255;
    }
  }

  let ncaState = new Float32Array(NSIZE * NSIZE * NCH);
  let ncaNext = new Float32Array(NSIZE * NSIZE * NCH);
  const percVec = new Float32Array(NPERC);
  const hidVec = new Float32Array(NHID);
  let ncaSteps = 0, ncaPaused = false, ncaView = "rgba";

  function ncaResetSeed() {
    ncaState.fill(0);
    const mid = ((NSIZE >> 1) * NSIZE + (NSIZE >> 1)) * NCH;
    for (let c = 3; c < NCH; c++) ncaState[mid + c] = 1.0;
    ncaSteps = 0;
  }

  function isCellAlive(arr, x, y) {
    for (let dy = -1; dy <= 1; dy++) {
      const yy = y + dy;
      if (yy < 0 || yy >= NSIZE) continue;
      for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx;
        if (xx < 0 || xx >= NSIZE) continue;
        if (arr[(yy * NSIZE + xx) * NCH + 3] > 0.1) return true;
      }
    }
    return false;
  }

  function ncaStepOnce(determ) {
    const fr = determ ? 1.0 : 0.5;
    for (let y = 0; y < NSIZE; y++) {
      for (let x = 0; x < NSIZE; x++) {
        const base = (y * NSIZE + x) * NCH;
        const pre = isCellAlive(ncaState, x, y);
        if (!pre) {
          for (let c = 0; c < NCH; c++) ncaNext[base + c] = 0;
          continue;
        }
        if (!determ && Math.random() > fr) {
          for (let c = 0; c < NCH; c++) ncaNext[base + c] = ncaState[base + c];
          continue;
        }
        // 3x3 Identity + Sobel-X + Sobel-Y perception (zero-padded matching PyTorch)
        for (let c = 0; c < NCH; c++) {
          let sx = 0, sy = 0;
          for (let dy = -1; dy <= 1; dy++) {
            const yy = y + dy;
            if (yy < 0 || yy >= NSIZE) continue;
            const wy = dy === 0 ? 2 : 1;
            for (let dx = -1; dx <= 1; dx++) {
              const xx = x + dx;
              if (xx < 0 || xx >= NSIZE) continue;
              const v = ncaState[(yy * NSIZE + xx) * NCH + c];
              if (dx !== 0) sx += v * dx * wy;
              if (dy !== 0) sy += v * dy * (dx === 0 ? 2 : 1);
            }
          }
          percVec[c * 3] = ncaState[base + c];
          percVec[c * 3 + 1] = sx * 0.125;
          percVec[c * 3 + 2] = sy * 0.125;
        }
        for (let h = 0; h < NHID; h++) {
          let sum = b1[h];
          const off = h * NPERC;
          for (let i = 0; i < NPERC; i++) sum += w1[off + i] * percVec[i];
          hidVec[h] = sum > 0 ? sum : 0;
        }
        for (let c = 0; c < NCH; c++) {
          let sum = b2[c];
          const off = c * NHID;
          for (let h = 0; h < NHID; h++) sum += w2[off + h] * hidVec[h];
          const nv = ncaState[base + c] + sum;
          ncaNext[base + c] = nv > 4 ? 4 : (nv < -4 ? -4 : nv);
        }
      }
    }
    // Post alive masking
    for (let y = 0; y < NSIZE; y++) {
      for (let x = 0; x < NSIZE; x++) {
        if (!isCellAlive(ncaNext, x, y)) {
          const base = (y * NSIZE + x) * NCH;
          for (let c = 0; c < NCH; c++) ncaNext[base + c] = 0;
        }
      }
    }
    const tmp = ncaState; ncaState = ncaNext; ncaNext = tmp;
    ncaSteps++;
  }

  function ncaComputeMse() {
    let sum = 0, alive = 0;
    for (let i = 0; i < NSIZE * NSIZE; i++) {
      const b = i * NCH, t = i * 4;
      if (ncaState[b + 3] > 0.1) alive++;
      for (let c = 0; c < 4; c++) {
        const d = ncaState[b + c] - targetArr[t + c];
        sum += d * d;
      }
    }
    return { mse: sum / (NSIZE * NSIZE * 4), alive: alive };
  }

  window.__GENESIS_API__ = { ncaResetSeed: ncaResetSeed, ncaStepOnce: ncaStepOnce, ncaComputeMse: ncaComputeMse, ncaSliceHalf: ncaSliceHalf, NSIZE: NSIZE, NCH: NCH, getState: function () { return ncaState; } };

  function ncaSliceHalf() {
    for (let y = 0; y < NSIZE; y++) {
      for (let x = Math.floor(NSIZE * 0.52); x < NSIZE; x++) {
        const b = (y * NSIZE + x) * NCH;
        for (let c = 0; c < NCH; c++) ncaState[b + c] = 0;
      }
    }
  }

  const ncaCanvas = document.getElementById("nca-canvas");
  const ncaCtx = ncaCanvas.getContext("2d");
  const ncaImg = ncaCtx.createImageData(NSIZE, NSIZE);
  let ncaDragging = false;

  function renderNca() {
    const d = ncaImg.data;
    for (let i = 0; i < NSIZE * NSIZE; i++) {
      const b = i * NCH, o = i * 4;
      if (ncaView === "rgba") {
        const a = Math.max(0, Math.min(1, ncaState[b + 3]));
        const r = Math.max(0, Math.min(1, ncaState[b]));
        const g = Math.max(0, Math.min(1, ncaState[b + 1]));
        const bl = Math.max(0, Math.min(1, ncaState[b + 2]));
        d[o] = Math.round((r + 0.03 * (1 - a)) * 255);
        d[o + 1] = Math.round((g + 0.045 * (1 - a)) * 255);
        d[o + 2] = Math.round((bl + 0.07 * (1 - a)) * 255);
        d[o + 3] = 255;
      } else {
        const ch = parseInt(ncaView, 10);
        const v = ncaState[b + ch];
        d[o] = Math.min(255, Math.max(0, Math.round(v * 200)));
        d[o + 1] = Math.min(255, Math.max(0, Math.round(Math.abs(v) * 140)));
        d[o + 2] = Math.min(255, Math.max(0, Math.round(-v * 220 + 30)));
        d[o + 3] = 255;
      }
    }
    ncaCtx.putImageData(ncaImg, 0, 0);
    const m = ncaComputeMse();
    document.getElementById("nca-steps").textContent = String(ncaSteps);
    document.getElementById("nca-mse").textContent = m.mse.toFixed(5);
    document.getElementById("nca-alive").textContent = String(m.alive);
  }

  function cutAt(ev) {
    const r = ncaCanvas.getBoundingClientRect();
    const cx = Math.floor(((ev.clientX - r.left) / r.width) * NSIZE);
    const cy = Math.floor(((ev.clientY - r.top) / r.height) * NSIZE);
    for (let dy = -5; dy <= 5; dy++) {
      for (let dx = -5; dx <= 5; dx++) {
        if (dx * dx + dy * dy > 26) continue;
        const xx = cx + dx, yy = cy + dy;
        if (xx >= 0 && xx < NSIZE && yy >= 0 && yy < NSIZE) {
          const b = (yy * NSIZE + xx) * NCH;
          for (let c = 0; c < NCH; c++) ncaState[b + c] = 0;
        }
      }
    }
  }
  ncaCanvas.addEventListener("pointerdown", function (ev) { ncaDragging = true; ncaCanvas.setPointerCapture(ev.pointerId); cutAt(ev); });
  ncaCanvas.addEventListener("pointermove", function (ev) { if (ncaDragging) cutAt(ev); });
  ncaCanvas.addEventListener("pointerup", function () { ncaDragging = false; });

  document.getElementById("nca-ref-mat").textContent = Number(NCA.mature_mse).toFixed(5);
  document.getElementById("nca-ref-heal").textContent = Number(NCA.healed_mse).toFixed(5);
  document.getElementById("nca-seed").addEventListener("click", function () { ncaResetSeed(); renderNca(); });
  document.getElementById("nca-slice").addEventListener("click", function () { ncaSliceHalf(); renderNca(); });
  document.getElementById("nca-pause").addEventListener("click", function () { ncaPaused = !ncaPaused; this.textContent = ncaPaused ? "Resume" : "Pause"; this.classList.toggle("active", ncaPaused); });
  document.getElementById("nca-step").addEventListener("click", function () { ncaStepOnce(false); renderNca(); });
  document.getElementById("nca-view").addEventListener("change", function () { ncaView = this.value; renderNca(); });

  // ---------------- TAB 2: EVOLVED LENIA OCEAN ----------------
  const LS = 128;
  let lenA = new Float32Array(LS * LS);
  let lenNext = new Float32Array(LS * LS);
  let lenSpecies = DATA.lenia[0];
  let lenKOffs = [], lenKW = [], lenPaused = false;

  function rebuildLeniaKernel(sp) {
    lenSpecies = sp;
    lenKOffs = []; lenKW = [];
    const R = Math.min(14, Math.max(7, Math.round(sp.R)));
    const betas = sp.beta || [1];
    let sum = 0;
    for (let dy = -R; dy <= R; dy++) {
      for (let dx = -R; dx <= R; dx++) {
        const d = Math.hypot(dx, dy) / R;
        if (d >= 1) continue;
        const br = d * betas.length;
        const bi = Math.min(betas.length - 1, Math.floor(br));
        const loc = br - bi;
        const w = betas[bi] * Math.exp(-((loc - 0.5) * (loc - 0.5)) / (2 * 0.15 * 0.15));
        if (w > 0.04) { lenKOffs.push([dx, dy]); lenKW.push(w); sum += w; }
      }
    }
    for (let i = 0; i < lenKW.length; i++) lenKW[i] /= sum;
    document.getElementById("len-r").textContent = String(sp.R);
    document.getElementById("len-mu").textContent = String(sp.mu);
    document.getElementById("len-sig").textContent = String(sp.sigma);
  }
  function spawnLenia(cx, cy) {
    for (let dy = -12; dy <= 12; dy++) {
      for (let dx = -12; dx <= 12; dx++) {
        const d = Math.hypot(dx, dy);
        const v = Math.exp(-((d - 6.5) * (d - 6.5)) / 8.5);
        const x = ((cx + dx) % LS + LS) % LS;
        const y = ((cy + dy) % LS + LS) % LS;
        lenA[y * LS + x] = Math.max(lenA[y * LS + x], v * 0.92);
      }
    }
  }
  function resetLeniaDish() {
    lenA.fill(0);
    for (let i = 0; i < 6; i++) spawnLenia(Math.floor(24 + Math.random() * 80), Math.floor(24 + Math.random() * 80));
  }
  const lenSel = document.getElementById("lenia-species");
  DATA.lenia.forEach(function (sp, idx) {
    lenSel.appendChild(Object.assign(document.createElement("option"), { value: String(idx), textContent: sp.name + " (speed " + sp.speed + ", score " + sp.score + ")" }));
  });
  lenSel.addEventListener("change", function () { rebuildLeniaKernel(DATA.lenia[parseInt(this.value, 10)]); resetLeniaDish(); });
  document.getElementById("lenia-spawn").addEventListener("click", function () { spawnLenia(Math.floor(20 + Math.random() * 88), Math.floor(20 + Math.random() * 88)); });
  document.getElementById("lenia-clear").addEventListener("click", resetLeniaDish);
  document.getElementById("lenia-pause").addEventListener("click", function () { lenPaused = !lenPaused; this.textContent = lenPaused ? "Resume" : "Pause"; this.classList.toggle("active", lenPaused); });

  const lenCanvas = document.getElementById("lenia-canvas");
  const lenCtx = lenCanvas.getContext("2d");
  const lenImg = lenCtx.createImageData(LS, LS);
  lenCanvas.addEventListener("pointerdown", function (ev) {
    const r = lenCanvas.getBoundingClientRect();
    spawnLenia(Math.floor(((ev.clientX - r.left) / r.width) * LS), Math.floor(((ev.clientY - r.top) / r.height) * LS));
  });

  // Gentle Lenia biomass WebAudio chord (starts muted)
  const laudio = { ctx: null, on: false, master: null, o1: null, o2: null };
  document.getElementById("lenia-audio").addEventListener("click", function () {
    if (!laudio.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      const master = ctx.createGain(); master.gain.value = 0.0001;
      const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 900;
      const o1 = ctx.createOscillator(); o1.type = "sine"; o1.frequency.value = 146.83;
      const o2 = ctx.createOscillator(); o2.type = "triangle"; o2.frequency.value = 220.25; o2.detune.value = 3;
      o1.connect(lp); o2.connect(lp); lp.connect(master); master.connect(ctx.destination);
      o1.start(); o2.start();
      laudio.ctx = ctx; laudio.master = master; laudio.o1 = o1; laudio.o2 = o2;
    }
    if (laudio.ctx.state === "suspended") laudio.ctx.resume();
    laudio.on = !laudio.on;
    laudio.master.gain.setTargetAtTime(laudio.on ? 0.08 : 0.0001, laudio.ctx.currentTime, 0.1);
    this.textContent = laudio.on ? "Audio: On" : "Audio: Off";
    this.classList.toggle("on", laudio.on);
  });

  function stepLenia() {
    const mu = lenSpecies.mu, sig = lenSpecies.sigma, inv2s2 = 1 / (2 * sig * sig);
    let mass = 0;
    for (let y = 0; y < LS; y++) {
      for (let x = 0; x < LS; x++) {
        let u = 0;
        for (let i = 0; i < lenKOffs.length; i += 2) {
          const xx = (x + lenKOffs[i][0] + LS) & 127;
          const yy = (y + lenKOffs[i][1] + LS) & 127;
          u += lenA[yy * LS + xx] * lenKW[i];
        }
        u *= 2.0; // compensate stride-2 subsampling for smooth 60fps CPU speed
        const g = 2 * Math.exp(-((u - mu) * (u - mu)) * inv2s2) - 1;
        const idx = y * LS + x;
        const nv = Math.max(0, Math.min(1, lenA[idx] + 0.12 * g));
        lenNext[idx] = nv;
        mass += nv;
      }
    }
    const t = lenA; lenA = lenNext; lenNext = t;
    const meanMass = mass / (LS * LS);
    document.getElementById("len-mass").textContent = meanMass.toFixed(3);
    if (laudio.ctx && laudio.on) {
      laudio.o2.frequency.setTargetAtTime(196 + meanMass * 260, laudio.ctx.currentTime, 0.2);
    }
  }
  function renderLenia() {
    const d = lenImg.data;
    for (let i = 0; i < LS * LS; i++) {
      const v = lenA[i], o = i * 4;
      d[o] = Math.min(255, Math.round(6 + v * 90 + v * v * 155));
      d[o + 1] = Math.min(255, Math.round(10 + v * 218));
      d[o + 2] = Math.min(255, Math.round(18 + v * 224));
      d[o + 3] = 255;
    }
    lenCtx.putImageData(lenImg, 0, 0);
  }

  // ---------------- TAB 3: TURING + EVO-X1 PHASE MAP ----------------
  const TS = 144, TDATA = DATA.turing;
  let tU = new Float32Array(TS * TS), tV = new Float32Array(TS * TS);
  let tU2 = new Float32Array(TS * TS), tV2 = new Float32Array(TS * TS);
  let tF = 0.037, tk = 0.060, tPaused = false;

  function seedTuring() {
    tU.fill(1); tV.fill(0);
    const c = TS >> 1;
    for (let y = c - 8; y < c + 8; y++) for (let x = c - 8; x < c + 8; x++) { tU[y * TS + x] = 0.5; tV[y * TS + x] = 0.25; }
    for (let i = 0; i < 6; i++) {
      const px = Math.floor(20 + Math.random() * (TS - 40)), py = Math.floor(20 + Math.random() * (TS - 40));
      for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) { tU[(py + dy) * TS + px + dx] = 0.5; tV[(py + dy) * TS + px + dx] = 0.25; }
    }
  }
  function setTuringParams(F, k) {
    tF = F; tk = k;
    document.getElementById("tur-f").textContent = F.toFixed(4);
    document.getElementById("tur-k").textContent = k.toFixed(4);
  }
  const phCanvas = document.getElementById("phase-canvas");
  const phCtx = phCanvas.getContext("2d");
  const phImg = phCtx.createImageData(TDATA.nx, TDATA.ny);
  for (let iy = 0; iy < TDATA.ny; iy++) {
    for (let ix = 0; ix < TDATA.nx; ix++) {
      const s = TDATA.std_grid[TDATA.ny - 1 - iy][ix];
      const v = Math.min(1, s / 0.22);
      const o = (iy * TDATA.nx + ix) * 4;
      phImg.data[o] = Math.round(12 + v * 238);
      phImg.data[o + 1] = Math.round(18 + v * 182);
      phImg.data[o + 2] = Math.round(32 + (1 - v) * 45 + v * 65);
      phImg.data[o + 3] = 255;
    }
  }
  phCtx.putImageData(phImg, 0, 0);
  phCanvas.addEventListener("click", function (ev) {
    const r = phCanvas.getBoundingClientRect();
    const fx = (ev.clientX - r.left) / r.width;
    const fy = 1 - (ev.clientY - r.top) / r.height;
    setTuringParams(TDATA.f_min + fy * (TDATA.f_max - TDATA.f_min), TDATA.k_min + fx * (TDATA.k_max - TDATA.k_min));
    seedTuring();
  });
  const lmRoot = document.getElementById("tur-landmarks");
  TDATA.landmarks.forEach(function (lm) {
    const b = document.createElement("button");
    b.type = "button"; b.className = "lm-btn"; b.textContent = lm.name.split(" ")[0];
    b.title = lm.name + " (F=" + lm.F + ", k=" + lm.k + ")";
    b.addEventListener("click", function () { setTuringParams(lm.F, lm.k); seedTuring(); });
    lmRoot.appendChild(b);
  });
  document.getElementById("tur-seed").addEventListener("click", seedTuring);
  document.getElementById("tur-pause").addEventListener("click", function () { tPaused = !tPaused; this.textContent = tPaused ? "Resume" : "Pause"; this.classList.toggle("active", tPaused); });

  const tCanvas = document.getElementById("turing-canvas");
  const tCtx = tCanvas.getContext("2d");
  const tImg = tCtx.createImageData(TS, TS);
  tCanvas.addEventListener("pointerdown", function (ev) {
    const r = tCanvas.getBoundingClientRect();
    const cx = Math.floor(((ev.clientX - r.left) / r.width) * TS);
    const cy = Math.floor(((ev.clientY - r.top) / r.height) * TS);
    for (let dy = -5; dy <= 5; dy++) for (let dx = -5; dx <= 5; dx++) {
      const xx = (cx + dx + TS) % TS, yy = (cy + dy + TS) % TS;
      tU[yy * TS + xx] = 0.5; tV[yy * TS + xx] = 0.25;
    }
  });
  function stepTuring(sub) {
    for (let s = 0; s < sub; s++) {
      for (let y = 0; y < TS; y++) {
        const ym = ((y - 1 + TS) % TS) * TS, yp = ((y + 1) % TS) * TS, y0 = y * TS;
        for (let x = 0; x < TS; x++) {
          const xm = (x - 1 + TS) % TS, xp = (x + 1) % TS, idx = y0 + x;
          const u = tU[idx], v = tV[idx];
          const lu = tU[y0 + xm] + tU[y0 + xp] + tU[ym + x] + tU[yp + x] - 4 * u;
          const lv = tV[y0 + xm] + tV[y0 + xp] + tV[ym + x] + tV[yp + x] - 4 * v;
          const uvv = u * v * v;
          tU2[idx] = Math.max(0, Math.min(1, u + 0.16 * lu - uvv + tF * (1 - u)));
          tV2[idx] = Math.max(0, Math.min(1, v + 0.08 * lv + uvv - (tF + tk) * v));
        }
      }
      let tmp = tU; tU = tU2; tU2 = tmp;
      tmp = tV; tV = tV2; tV2 = tmp;
    }
  }
  function renderTuring() {
    const d = tImg.data;
    for (let i = 0; i < TS * TS; i++) {
      const v = Math.min(1, tV[i] * 2.5), o = i * 4;
      d[o] = Math.round(10 + v * 210);
      d[o + 1] = Math.round(16 + v * 192);
      d[o + 2] = Math.round(28 + v * 110 + (1 - v) * 20);
      d[o + 3] = 255;
    }
    tCtx.putImageData(tImg, 0, 0);
  }

  // ---------------- MAIN LOOP ----------------
  let activeTab = "nca";
  tabs.forEach(function (b) { b.addEventListener("click", function () { activeTab = b.getAttribute("data-tab"); }); });
  ncaResetSeed();
  rebuildLeniaKernel(DATA.lenia[0]);
  resetLeniaDish();
  seedTuring();

  function frame() {
    if (activeTab === "nca" && !ncaPaused) { ncaStepOnce(false); renderNca(); }
    else if (activeTab === "lenia" && !lenPaused) { stepLenia(); renderLenia(); }
    else if (activeTab === "turing" && !tPaused) { stepTuring(6); renderTuring(); }
    requestAnimationFrame(frame);
  }
  renderNca();
  requestAnimationFrame(frame);
})();
</script>
</body>
</html>
"""

out_html = ROOT / "genesis_living_lab.html"
out_html.write_text(HTML.replace("__GENESIS_PAYLOAD__", payload), encoding="utf-8")
print(f"[build] Wrote {out_html} ({out_html.stat().st_size:,} B)")
