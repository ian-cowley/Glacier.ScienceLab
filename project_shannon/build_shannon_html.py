import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_JSON = os.path.join(ROOT, "shannon_gauntlet_results.json")
DATA_NPZ = os.path.join(ROOT, "shannon_visual_data.npz")
OUT_HTML = os.path.join(ROOT, "shannon_quantum_rng_lab.html")


def main():
    data = json.load(open(DATA_JSON))
    npz = np.load(DATA_NPZ)

    cloud_keys = [
        "ctrl_randu_lcg",
        "linux_rdrand",
        "linux_rdtscp_jitter_whitened",
        "linux_core_race_whitened",
        "win11_cng_csprng",
        "win11_webcam_qrng_nz_raw",
        "win11_webcam_qrng_whitened",
        "win11_audio_adc_whitened",
        "mac_secrandom",
        "mac_metal_gpu_race_whitened",
        "mac_cntvct_jitter_whitened",
        "mac_core_race_whitened",
    ]
    clouds = {}
    for k in cloud_keys:
        if f"{k}_cloud" in npz:
            pts = npz[f"{k}_cloud"][:1800]
            clouds[k] = np.round(pts, 4).tolist()

    payload = {
        "results": data,
        "clouds": clouds,
    }
    embedded_json = json.dumps(payload, separators=(",", ":"))

    html = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PROJECT SHANNON — Hardware &amp; Quantum Entropy Lab</title>
<style>
  :root {
    --bg: #070b14;
    --card: #0c1322;
    --card2: #10192d;
    --border: #20314f;
    --text: #e6eef9;
    --muted: #8ea3c2;
    --cyan: #22d3ee;
    --emerald: #34d399;
    --amber: #fbbf24;
    --coral: #f87171;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 0;
    background: radial-gradient(circle at 18% 8%, #0f1b33 0%, var(--bg) 52%);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.48;
  }
  header {
    padding: 28px 32px 22px;
    border-bottom: 1px solid var(--border);
    background: rgba(9, 14, 26, 0.88);
  }
  .kicker { color: var(--cyan); font-size: 12px; letter-spacing: 0.16em; text-transform: uppercase; font-weight: 700; }
  h1 { margin: 6px 0 8px; font-size: 30px; letter-spacing: -0.02em; }
  .sub { color: var(--muted); font-size: 14px; max-width: 980px; }
  .badges { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }
  .badge {
    background: var(--card2); border: 1px solid var(--border); border-radius: 999px;
    padding: 5px 12px; font-size: 12px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  }
  .badge.ok { border-color: rgba(52,211,153,0.45); color: var(--emerald); }
  .badge.warn { border-color: rgba(251,191,36,0.45); color: var(--amber); }
  .badge.bad { border-color: rgba(248,113,113,0.45); color: var(--coral); }
  .badge.info { border-color: rgba(34,211,238,0.45); color: var(--cyan); }
  main { max-width: 1420px; margin: 0 auto; padding: 24px 24px 60px; display: grid; gap: 20px; }
  .grid-2 { display: grid; grid-template-columns: 1.18fr 0.82fr; gap: 20px; }
  @media (max-width: 1020px) { .grid-2 { grid-template-columns: 1fr; } }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 16px;
    padding: 20px 22px; box-shadow: 0 12px 32px rgba(0,0,0,0.28);
  }
  .card h2 { margin: 0 0 6px; font-size: 18px; }
  .card .desc { color: var(--muted); font-size: 13px; margin-bottom: 14px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; align-items: center; }
  select, button {
    background: var(--card2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 12px; font-size: 12.5px; cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  select:hover, button:hover { border-color: var(--cyan); }
  button.primary { background: rgba(34,211,238,0.14); border-color: var(--cyan); color: var(--cyan); font-weight: 600; }
  button.emerald { background: rgba(52,211,153,0.14); border-color: var(--emerald); color: var(--emerald); font-weight: 600; }
  canvas { display: block; width: 100%; border-radius: 10px; background: #050811; border: 1px solid var(--border); }
  .canvas-hint { font-size: 11.5px; color: var(--muted); margin-top: 8px; font-family: ui-monospace, monospace; }
  .stats-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 12px; }
  @media (max-width: 700px) { .stats-row { grid-template-columns: repeat(2, 1fr); } }
  .stat { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }
  .stat .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; }
  .stat .val { font-size: 16px; font-weight: 700; font-family: ui-monospace, monospace; margin-top: 2px; }
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; font-family: ui-monospace, monospace; }
  th, td { padding: 8px 10px; border-bottom: 1px solid rgba(32,49,79,0.7); text-align: right; white-space: nowrap; }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--cyan); font-size: 11.5px; cursor: pointer; user-select: none; }
  tr:hover td { background: rgba(34,211,238,0.05); }
  .pill { padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; display: inline-block; }
  .pill.PASS { background: rgba(52,211,153,0.16); color: var(--emerald); }
  .pill.RAW_BIASED { background: rgba(251,191,36,0.16); color: var(--amber); }
  .pill.FAIL { background: rgba(248,113,113,0.16); color: var(--coral); }
  .pill.UNSUPPORTED { background: rgba(142,163,194,0.16); color: var(--muted); }
  .findings { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }
  @media (max-width: 960px) { .findings { grid-template-columns: 1fr; } }
  .finding {
    background: var(--card2); border-left: 3px solid var(--cyan); border-radius: 10px; padding: 14px 16px;
    font-size: 13px;
  }
  .finding.amber { border-left-color: var(--amber); }
  .finding.emerald { border-left-color: var(--emerald); }
  .finding.coral { border-left-color: var(--coral); }
  .finding h3 { margin: 0 0 6px; font-size: 14px; }
  pre {
    margin: 10px 0 0; padding: 12px 14px; background: #050811; border: 1px solid var(--border);
    border-radius: 10px; overflow-x: auto; font-size: 12px; color: #b9d2f5;
  }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <div class="kicker">Glacier.ScienceLab &nbsp;//&nbsp; Suite #11</div>
  <h1>PROJECT SHANNON &mdash; Hardware &amp; Quantum Entropy Lab</h1>
  <div class="sub">Live bare-metal entropy harvest across <b>three machines</b>: Windows 11 (Ryzen AI 9 HX 370), Linux (Ryzen AI 9 HX 370), and macOS (Apple M6 Mac Mini + Metal 4 GPU atomic race). Zero external CDN dependencies &mdash; all measurements embedded directly from real hardware dumps.</div>
  <div class="badges" id="header-badges"></div>
</header>

<main>
  <div class="grid-2">
    <section class="card">
      <h2>3D Marsaglia Spectral Cube &mdash; Normal (9, &minus;6, 1)</h2>
      <div class="desc">Consecutive 31-bit words plotted as (u<sub>n</sub>, u<sub>n+1</sub>, u<sub>n+2</sub>) in [0,1)<sup>3</sup>. Snap edge-on to the Marsaglia plane normal to watch IBM RANDU (1968) collapse onto 15 discrete hyperplanes while hardware TRNG &amp; physical photon/ADC noise fill space uniformly.</div>
      <div class="controls">
        <select id="cube-source"></select>
        <button class="primary" id="btn-snap-marsaglia">Snap to (9,&minus;6,1) Planes</button>
        <button id="btn-iso">Isometric</button>
        <button id="btn-live-csprng">Sample Live Browser CSPRNG</button>
        <button id="btn-spin">Pause Spin</button>
      </div>
      <canvas id="marsaglia-canvas" width="760" height="440"></canvas>
      <div class="canvas-hint" id="cube-hint">Drag canvas to orbit &bull; 1,800 consecutive 3D triples per stream</div>
    </section>

    <section class="card">
      <h2>Live In-Browser Entropy Bench</h2>
      <div class="desc">Run a live <code>performance.now()</code> microarchitectural jitter harvest or optionally engage your webcam for real-time photon/read-noise LSB extraction conditioned with Web Crypto SHA-256.</div>
      <div class="controls">
        <button class="primary" id="btn-run-jitter">Harvest Live Timer Jitter</button>
        <button class="emerald" id="btn-webcam">Start Webcam QRNG (Opt-in)</button>
        <button id="btn-stop-webcam" class="hidden">Stop Camera</button>
      </div>
      <canvas id="live-bitmap" width="520" height="220"></canvas>
      <video id="webcam-video" autoplay playsinline muted class="hidden"></video>
      <canvas id="webcam-scratch" width="160" height="120" class="hidden"></canvas>
      <div class="stats-row">
        <div class="stat"><div class="lbl">Source</div><div class="val" id="live-src" style="font-size:13px">Idle</div></div>
        <div class="stat"><div class="lbl">Shannon H1</div><div class="val" id="live-h1">&mdash;</div></div>
        <div class="stat"><div class="lbl">Bit Bias (1s)</div><div class="val" id="live-bias">&mdash;</div></div>
        <div class="stat"><div class="lbl">SHA-256 H1</div><div class="val" id="live-wh1">&mdash;</div></div>
      </div>
      <div class="canvas-hint">Left half: raw physical/jitter bit matrix (128&times;128). Right half: SHA-256 whitened output.</div>
      <pre id="live-hex">Click "Harvest Live Timer Jitter" to generate conditioned random bytes locally in your browser.</pre>
    </section>
  </div>

  <section class="card">
    <h2>Real Hardware Discoveries (Uncensored Physics)</h2>
    <div class="findings">
      <div class="finding coral">
        <h3>1. Zen 5 Coarse-TSC Stuck-LSB Trap</h3>
        On Linux (.200) AMD Ryzen AI 9 HX 370, a naive tight loop reading <code>RDTSCP</code> delta bit-0 produced <b>H1 = 0.0000 bits/byte</b> (constant!). Feeding constant blocks into SHA-256 produced only one repeating 32-byte digest (<b>H1 = 5.0000 = log<sub>2</sub>(32)</b>). Adding L1/L2 cache-bouncing + clock-domain parity fold recovered full entropy after whitening.
      </div>
      <div class="finding amber">
        <h3>2. Webcam ISP Zero-Clamping</h3>
        In a dim room (luma 20.5, mean abs delta 0.15), the ASUS FHD webcam's ISP clamped <b>86.8%</b> of consecutive frame deltas to zero, causing naive raw LSBs to drop to H1 = 0.4968. Filtering strictly to <b>nonzero photon/read-noise deltas</b> plus SHA-256 conditioning restored cryptographic quality without touching privacy or scene content.
      </div>
      <div class="finding emerald">
        <h3>3. Apple M6 Metal 4 Race &amp; 1,287 MB/s SecRandom</h3>
        First attempt on M6 GPU (<code>TPB=128</code>) hit hardware SIMD-group coalescing, collapsing to 4 exact Gray-code bytes (<b>H1 = 2.0000</b>). Switching to zero-seed inter-core threadgroup racing (<b>512&times;1</b>) flipped <b>55.81%</b> of bits between identical runs (<b>6.06 MB/s</b> raw; 7/8 pass at 4:1 SHA-256). <code>SecRandomCopyBytes</code> topped <b>1,287 MB/s</b> (~3&times; Win11/Linux), and <code>FEAT_RNG</code> is absent on M6.
      </div>
    </div>
  </section>

  <section class="card">
    <h2>8-Test Cryptographic &amp; Physical Gauntlet Scorecard</h2>
    <div class="desc">Click any column header to sort. Exact finite-sample min-entropy bound accounts for bin variance at each stream's byte length (64 KB vs 128 KB).</div>
    <div class="table-wrap">
      <table id="score-table">
        <thead>
          <tr>
            <th data-k="name">Source</th>
            <th data-k="verdict">Verdict</th>
            <th data-k="h1">H1 (b/B)</th>
            <th data-k="h_inf">H&infin;</th>
            <th data-k="monobit_p">Mono p</th>
            <th data-k="chi2_p">&chi;&sup2; p</th>
            <th data-k="runs_p">Runs p</th>
            <th data-k="max_abs_autocorr">Max |r|</th>
            <th data-k="zlib_ratio">zlib-9</th>
            <th data-k="marsaglia_ks_p">Marsaglia p</th>
            <th data-k="mc_pi_err">|&pi;&#770;&minus;&pi;|</th>
            <th data-k="mb_per_s">MB/s</th>
          </tr>
        </thead>
        <tbody id="score-tbody"></tbody>
      </table>
    </div>
  </section>

  <section class="card">
    <h2>Autocorrelation Lag Spectrum (k = 1..16) &amp; Apple Silicon M6 Probe</h2>
    <div class="grid-2">
      <div>
        <canvas id="ac-canvas" width="760" height="260"></canvas>
        <div class="canvas-hint">Serial byte correlation r<sub>k</sub> for selected stream in the 3D cube vs. white-noise &plusmn;0.02 band.</div>
      </div>
      <div>
        <div class="desc" style="margin-bottom:6px"><b>LIVE on Apple M6 Mac Mini</b> (<code>arm64</code>, macOS 27.3, Metal 4 UMA). Re-run both the CPU probe and the zero-seed 512&times;1 Metal GPU inter-core arrival race anytime via:</div>
        <pre>bash project_shannon/probes/run_mac_quantum_entropy.sh
# Outputs: mac_secrandom, mac_cntvct_jitter_{raw,whitened},
#          mac_core_race_{raw,whitened}, mac_metal_gpu_race_{raw,whitened}</pre>
      </div>
    </div>
  </section>
</main>

<script id="shannon-data" type="application/json">__EMBEDDED_JSON__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById("shannon-data").textContent);
  const RES = DATA.results;
  const CLOUDS = DATA.clouds;
  const byName = Object.fromEntries(RES.sources.map(s => [s.name, s]));

  // Header badges
  const hb = document.getElementById("header-badges");
  const addBadge = (txt, cls) => {
    const el = document.createElement("span");
    el.className = "badge " + cls;
    el.textContent = txt;
    hb.appendChild(el);
  };
  addBadge(`${RES.total_sources_tested} Live Streams`, "info");
  addBadge(`${RES.sources_passed} PASS`, "ok");
  addBadge(`${RES.sources_raw_biased} RAW WARN`, "warn");
  addBadge(`${RES.sources_failed} FAIL`, "bad");
  addBadge(`${RES.sources_unsupported} UNSUPP (RDSEED)`, "");

  // Populate 3D Marsaglia cube dropdown
  const sel = document.getElementById("cube-source");
  const labelMap = {
    ctrl_randu_lcg: "IBM RANDU (1968) — 15 Planes FAIL",
    linux_rdrand: "Linux RDRAND (AMD On-Die TRNG/DRBG)",
    linux_rdtscp_jitter_whitened: "Linux RDTSCP + L1/L2 + SHA-256",
    linux_core_race_whitened: "Linux Core Race + SHA-256",
    win11_cng_csprng: "Win11 CNG CSPRNG (BCryptGenRandom)",
    win11_webcam_qrng_nz_raw: "Win11 Webcam NonZero Raw",
    win11_webcam_qrng_whitened: "Win11 Webcam NonZero + SHA-256",
    win11_audio_adc_whitened: "Win11 Mic ADC + SHA-256",
    mac_secrandom: "Apple M6 SecRandom (1,287 MB/s)",
    mac_metal_gpu_race_whitened: "Apple M6 Metal GPU Race + SHA-256",
    mac_cntvct_jitter_whitened: "Apple M6 CNTVCT+L1/L2 + SHA-256",
    mac_core_race_whitened: "Apple M6 Core Race + SHA-256",
  };
  Object.keys(CLOUDS).forEach(k => {
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = labelMap[k] || k;
    sel.appendChild(opt);
  });
  const liveOpt = document.createElement("option");
  liveOpt.value = "__browser_csprng__";
  liveOpt.textContent = "LIVE Browser crypto.getRandomValues()";
  sel.appendChild(liveOpt);

  // Build dynamic browser CSPRNG cloud
  const makeLiveCloud = () => {
    const u = new Uint32Array(1800 * 3);
    crypto.getRandomValues(u);
    const pts = [];
    for (let i = 0; i < 1800; i++) {
      pts.push([
        (u[i*3] & 0x7fffffff) / 2147483648,
        (u[i*3+1] & 0x7fffffff) / 2147483648,
        (u[i*3+2] & 0x7fffffff) / 2147483648
      ]);
    }
    CLOUDS["__browser_csprng__"] = pts;
  };
  makeLiveCloud();

  // 3D Orbit Camera aligned so pitch/yaw can snap exactly edge-on to (9, -6, 1)
  const canvas = document.getElementById("marsaglia-canvas");
  const ctx = canvas.getContext("2d");
  const acCanvas = document.getElementById("ac-canvas");
  const acCtx = acCanvas.getContext("2d");
  let yaw = 0.59; // atan2(9, 6) ≈ 0.98 or perpendicular to (9,-6,1)
  let pitch = 0.0;
  let spinning = true;
  let customSnap = false;
  let dragging = false, lx = 0, ly = 0;

  const snapMarsaglia = () => {
    customSnap = true;
    spinning = false;
    document.getElementById("btn-spin").textContent = "Resume Spin";
    // Edge-on orthonormal basis: u = normalize([6,9,0]), v = normalize([9,-6,1])
    yaw = Math.atan2(-6, 9);
    pitch = Math.atan2(1, Math.hypot(9, -6));
  };
  snapMarsaglia(); // Open directly on the jaw-dropping 15-plane proof!

  document.getElementById("btn-snap-marsaglia").onclick = () => snapMarsaglia();
  document.getElementById("btn-iso").onclick = () => { customSnap = false; yaw = 0.72; pitch = 0.45; };
  document.getElementById("btn-live-csprng").onclick = () => { makeLiveCloud(); sel.value = "__browser_csprng__"; drawAC(); };
  document.getElementById("btn-spin").onclick = (e) => {
    spinning = !spinning;
    if (spinning) customSnap = false;
    e.target.textContent = spinning ? "Pause Spin" : "Resume Spin";
  };

  canvas.addEventListener("pointerdown", e => { dragging = true; customSnap = false; lx = e.clientX; ly = e.clientY; });
  window.addEventListener("pointerup", () => { dragging = false; });
  window.addEventListener("pointermove", e => {
    if (!dragging) return;
    yaw += (e.clientX - lx) * 0.008;
    pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY;
  });

  const colorFor = k => {
    if (k === "ctrl_randu_lcg") return "#f87171";
    if (k.includes("webcam") || k.includes("audio") || k.includes("metal_gpu")) return "#34d399";
    if (k === "__browser_csprng__") return "#a78bfa";
    if (k.includes("jitter") || k.includes("race")) return "#fbbf24";
    return "#22d3ee";
  };

  function drawAC() {
    const k = sel.value;
    const W = acCanvas.width, H = acCanvas.height;
    acCtx.fillStyle = "#050811";
    acCtx.fillRect(0, 0, W, H);
    const mid = H / 2;
    const padL = 56, padR = 20, usableW = W - padL - padR;
    acCtx.strokeStyle = "#1b2a44";
    acCtx.lineWidth = 1;
    [-0.4, -0.2, 0, 0.2, 0.4].forEach(v => {
      const y = mid - (v / 0.5) * (H * 0.42);
      acCtx.beginPath(); acCtx.moveTo(padL, y); acCtx.lineTo(W - padR, y); acCtx.stroke();
      acCtx.fillStyle = "#8ea3c2"; acCtx.font = "11px ui-monospace";
      acCtx.fillText((v >= 0 ? "+" : "") + v.toFixed(1), 10, y + 4);
    });
    const row = byName[k];
    if (!row || !row.autocorr_lags_1_16) {
      acCtx.fillStyle = "#8ea3c2"; acCtx.font = "13px ui-monospace";
      acCtx.fillText("Select a harvested hardware/control stream to view lag 1..16 byte autocorrelation.", padL + 16, mid - 8);
      return;
    }
    const col = colorFor(k);
    const arr = row.autocorr_lags_1_16;
    const bw = usableW / 16;
    arr.forEach((v, i) => {
      const vc = Math.max(-0.5, Math.min(0.5, v));
      const h = (vc / 0.5) * (H * 0.42);
      const x = padL + i * bw + 6;
      acCtx.fillStyle = col;
      acCtx.fillRect(x, h >= 0 ? mid - h : mid, Math.max(bw - 12, 8), Math.max(Math.abs(h), 2));
      acCtx.fillStyle = "#8ea3c2"; acCtx.font = "10px ui-monospace";
      acCtx.fillText(String(i + 1), x + (bw - 18) / 2, H - 8);
    });
  }
  sel.onchange = () => {
    const k = sel.value;
    const r = byName[k];
    document.getElementById("cube-hint").textContent = r
      ? `${k} | Marsaglia KS p=${r.marsaglia_ks_p.toExponential(2)} | empty-bin frac=${r.marsaglia_empty_bin_frac} | H1=${r.h1}`
      : "Live browser Web Crypto CSPRNG (1,800 triples)";
    drawAC();
  };
  drawAC();

  function renderCube() {
    if (spinning) yaw += 0.004;
    const W = canvas.width, H = canvas.height;
    ctx.fillStyle = "#050811";
    ctx.fillRect(0, 0, W, H);
    const k = sel.value;
    const pts = CLOUDS[k] || [];
    const col = colorFor(k);
    const scale = 290;

    // Orthonormal camera basis
    let ex, ey, ez;
    if (customSnap) {
      // Exact Marsaglia view: horizontal = (6,9,0), vertical = (9,-6,1)
      const n1 = Math.hypot(6, 9, 0);
      ex = [6/n1, 9/n1, 0];
      const n2 = Math.hypot(9, -6, 1);
      ey = [9/n2, -6/n2, 1/n2];
      ez = [ex[1]*ey[2]-ex[2]*ey[1], ex[2]*ey[0]-ex[0]*ey[2], ex[0]*ey[1]-ex[1]*ey[0]];
    } else {
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      ex = [cy, -sy, 0];
      ey = [sy*sp, cy*sp, cp];
      ez = [sy*cp, cy*cp, -sp];
    }

    const proj = (x, y, z) => {
      const px = x*ex[0] + y*ex[1] + z*ex[2];
      const py = x*ey[0] + y*ey[1] + z*ey[2];
      const pz = x*ez[0] + y*ez[1] + z*ez[2];
      const persp = customSnap ? 1.0 : 2.5 / (2.5 + pz);
      return [W/2 + px*scale*persp, H/2 - py*scale*persp, persp];
    };

    // Draw cube wireframe
    const c = [-0.5, 0.5];
    const verts = [];
    for (const x of c) for (const y of c) for (const z of c) verts.push([x,y,z]);
    const edges = [[0,1],[0,2],[0,4],[1,3],[1,5],[2,3],[2,6],[3,7],[4,5],[4,6],[5,7],[6,7]];
    ctx.strokeStyle = "rgba(34,211,238,0.18)";
    ctx.lineWidth = 1;
    edges.forEach(([a,b]) => {
      const p1 = proj(...verts[a]), p2 = proj(...verts[b]);
      ctx.beginPath(); ctx.moveTo(p1[0], p1[1]); ctx.lineTo(p2[0], p2[1]); ctx.stroke();
    });

    ctx.fillStyle = col;
    for (let i = 0; i < pts.length; i++) {
      const p = proj(pts[i][0] - 0.5, pts[i][1] - 0.5, pts[i][2] - 0.5);
      ctx.globalAlpha = Math.min(0.95, 0.35 + p[2] * 0.45);
      ctx.fillRect(p[0], p[1], 2.2, 2.2);
    }
    ctx.globalAlpha = 1.0;

    ctx.fillStyle = col;
    ctx.font = "bold 12px ui-monospace";
    ctx.fillText(customSnap ? "VIEW: EDGE-ON TO (9, -6, 1) MARSAGLIA PLANES" : "VIEW: FREE ORBIT (DRAG TO ROTATE)", 16, 22);
    requestAnimationFrame(renderCube);
  }
  renderCube();

  // Scoreboard table with sorting
  let sortKey = "name", sortAsc = true;
  const fmt = (v, digits=4) => (typeof v === "number" && isFinite(v)) ? v.toFixed(digits) : "—";
  const fmtE = v => (typeof v === "number" && isFinite(v)) ? v.toExponential(1) : "—";

  function renderTable() {
    const tbody = document.getElementById("score-tbody");
    tbody.innerHTML = "";
    const rows = [...RES.sources].sort((a,b) => {
      const va = a[sortKey], vb = b[sortKey];
      if (va === undefined && vb === undefined) return 0;
      if (va === undefined) return 1;
      if (vb === undefined) return -1;
      if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return sortAsc ? va - vb : vb - va;
    });
    rows.forEach(r => {
      const tr = document.createElement("tr");
      const vtxt = r.verdict === "RAW_BIASED" ? "RAW WARN" : r.verdict;
      tr.innerHTML = `
        <td>${r.name}</td>
        <td><span class="pill ${r.verdict}">${vtxt}</span></td>
        <td>${fmt(r.h1)}</td>
        <td>${fmt(r.h_inf, 3)}</td>
        <td>${fmtE(r.monobit_p)}</td>
        <td>${fmtE(r.chi2_p)}</td>
        <td>${fmtE(r.runs_p)}</td>
        <td>${fmt(r.max_abs_autocorr)}</td>
        <td>${fmt(r.zlib_ratio)}</td>
        <td>${fmtE(r.marsaglia_ks_p)}</td>
        <td>${fmt(r.mc_pi_err, 4)}</td>
        <td>${r.mb_per_s ? fmt(r.mb_per_s, 2) : "—"}</td>
      `;
      tbody.appendChild(tr);
    });
  }
  document.querySelectorAll("#score-table th").forEach(th => {
    th.onclick = () => {
      const k = th.dataset.k;
      if (sortKey === k) sortAsc = !sortAsc; else { sortKey = k; sortAsc = k === "name"; }
      renderTable();
    };
  });
  renderTable();

  // Live Browser Entropy Bench (Timer Jitter + Optional Webcam QRNG)
  const bmp = document.getElementById("live-bitmap");
  const bctx = bmp.getContext("2d");
  const calcH1 = bytes => {
    const c = new Int32Array(256);
    for (let i = 0; i < bytes.length; i++) c[bytes[i]]++;
    let h = 0;
    for (let i = 0; i < 256; i++) {
      if (c[i] > 0) { const p = c[i] / bytes.length; h -= p * Math.log2(p); }
    }
    return h;
  };
  const calcBias = bytes => {
    let ones = 0;
    for (let i = 0; i < bytes.length; i++) {
      let x = bytes[i];
      while (x) { ones += x & 1; x >>= 1; }
    }
    return ones / (bytes.length * 8);
  };
  const sha256Whiten = async (raw) => {
    const out = new Uint8Array(Math.floor(raw.length / 64) * 32);
    for (let i = 0, o = 0; i + 64 <= raw.length; i += 64, o += 32) {
      const dig = await crypto.subtle.digest("SHA-256", raw.subarray(i, i + 64));
      out.set(new Uint8Array(dig), o);
    }
    return out;
  };
  const renderPair = async (label, raw) => {
    const wh = await sha256Whiten(raw);
    bctx.fillStyle = "#050811"; bctx.fillRect(0, 0, bmp.width, bmp.height);
    const drawSide = (bytes, ox, col) => {
      const w = 244, h = 196;
      for (let i = 0; i < Math.min(bytes.length, 4096); i++) {
        for (let b = 0; b < 8; b++) {
          const idx = i * 8 + b;
          const x = idx % 128, y = Math.floor(idx / 128);
          if (y >= 100) break;
          if ((bytes[i] >> b) & 1) {
            bctx.fillStyle = col;
            bctx.fillRect(ox + x * (w / 128), 12 + y * (h / 100), 2, 2);
          }
        }
      }
    };
    drawSide(raw, 10, "#fbbf24");
    drawSide(wh, 266, "#34d399");
    document.getElementById("live-src").textContent = label;
    document.getElementById("live-h1").textContent = calcH1(raw).toFixed(3);
    document.getElementById("live-bias").textContent = (calcBias(raw) * 100).toFixed(2) + "%";
    document.getElementById("live-wh1").textContent = wh.length ? calcH1(wh).toFixed(3) : "—";
    const hex = Array.from(wh.slice(0, 32)).map(x => x.toString(16).padStart(2, "0")).join(" ");
    document.getElementById("live-hex").textContent = `256-bit SHA-256 conditioned sample (${label}):\n${hex}`;
  };

  document.getElementById("btn-run-jitter").onclick = async () => {
    const raw = new Uint8Array(2048);
    let prev = performance.now();
    for (let i = 0; i < raw.length; i++) {
      let byteVal = 0;
      for (let b = 0; b < 8; b++) {
        let s = 0;
        for (let k = 0; k < 260; k++) s = (s * 1664525 + 1013904223) >>> 0;
        const cur = performance.now();
        const d = Math.floor((cur - prev) * 1e6) ^ (s & 1);
        prev = cur;
        byteVal = (byteVal << 1) | ((d ^ (d >> 1)) & 1);
      }
      raw[i] = byteVal;
    }
    await renderPair("perf.now() Jitter", raw);
  };

  let camStream = null, prevFrame = null, camTimer = null;
  document.getElementById("btn-webcam").onclick = async () => {
    try {
      camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 160, height: 120 } });
      const v = document.getElementById("webcam-video");
      v.srcObject = camStream;
      document.getElementById("btn-stop-webcam").classList.remove("hidden");
      const sc = document.getElementById("webcam-scratch").getContext("2d", { willReadFrequently: true });
      camTimer = setInterval(async () => {
        sc.drawImage(v, 0, 0, 160, 120);
        const cur = sc.getImageData(0, 0, 160, 120).data;
        if (prevFrame) {
          const bits = [];
          for (let i = 0; i < cur.length; i += 4) {
            const d = cur[i] - prevFrame[i];
            if (d !== 0) bits.push(Math.abs(d) & 1);
            if (bits.length >= 2048 * 8) break;
          }
          if (bits.length >= 512) {
            const raw = new Uint8Array(Math.floor(bits.length / 8));
            for (let i = 0; i < raw.length; i++) {
              let bv = 0;
              for (let b = 0; b < 8; b++) bv = (bv << 1) | bits[i*8 + b];
              raw[i] = bv;
            }
            await renderPair("Webcam NZ Shot-Noise", raw);
          }
        }
        prevFrame = new Uint8ClampedArray(cur);
      }, 450);
    } catch (err) {
      document.getElementById("live-hex").textContent = "Webcam unavailable/denied: " + err.message;
    }
  };
  document.getElementById("btn-stop-webcam").onclick = () => {
    if (camTimer) clearInterval(camTimer);
    if (camStream) camStream.getTracks().forEach(t => t.stop());
    camStream = null; prevFrame = null;
    document.getElementById("btn-stop-webcam").classList.add("hidden");
  };
})();
</script>
</body>
</html>
"""
    html = html.replace("__EMBEDDED_JSON__", embedded_json)
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"[html] Wrote {OUT_HTML} ({os.path.getsize(OUT_HTML):,} bytes)")


if __name__ == "__main__":
    main()
