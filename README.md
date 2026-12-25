# Glacier.ScienceLab

Computational physics, scratch-trained neural PDE and geodesic surrogates, watertight parametric CAD sculptures (**Sculta**), **Blender 5.3** cinema renders, and zero-CDN real-time **WebGL2 / Canvas2D** interactive laboratories.

All five suites combine real numerical solvers, mathematical sanity proofs, visual QA contact sheets, and interactive browser apps with zero external CDN dependencies. Heavy 4K UHD films, 1080p Blender turntables, trained PyTorch checkpoints (`.pt`), and 3D printable `.stl` meshes live in the [**`v1.0.0` GitHub Release**](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v1.0.0).

---

## Hero Showcase

| **PROJECT EINSTEIN** — Native 4K Schwarzschild Black Hole (`8.29M` RK4 Rays) | **PROJECT FEYNMAN** — Native 4K Volumetric Hydrogenic Orbitals (`8.29M` Rays) |
| :---: | :---: |
| ![Einstein Gargantua 4K](project_einstein/colab/einstein_gargantua_still_4k.png) | ![Feynman Orbitals 4K](project_feynman/colab/feynman_orbitals_still_4k.png) |
| **Flamm's Paraboloid** — Sculta 17-Part CAD → Blender 5.3 Cycles OptiX | **$3d_{z^2}$ Bloch Armillary** — Sculta 12-Part CAD → Blender 5.3 Cycles OptiX |
| ![Flamm Sculpture Cycles](project_einstein/cinema/einstein_flamm_cycles.png) | ![Bloch Armillary Cycles](project_feynman/cinema/feynman_armillary_cycles.png) |

| **Bardeen–Kerr Shadow & `EINSTEIN-SIREN` Plate** | **Double-Slit, Tunneling & `FEYNMAN-FNO1d` Plate** |
| :---: | :---: |
| ![Einstein Kerr Plate](project_einstein/colab/einstein_kerr_shadow_plate_4k.png) | ![Feynman Quantum Plate](project_feynman/colab/feynman_quantum_plate_4k.png) |
| **2D Navier–Stokes & `PROMETHEUS-FNO2d` Plate** | **Gray–Scott Turing Phase Atlas (`3.2M` PDE Steps)** |
| ![Prometheus FNO Plate](project_prometheus/colab/prometheus_fno_paper_plate_4k.png) | ![Turing Phase Atlas](project_genesis/evox1/turing_phase_atlas_4k.png) |

---

## Empirical Neural-Surrogate Benchmark Summary

Where do scratch-trained neural operators actually beat optimized CUDA numerical solvers?

| Suite | Model | Physics Problem | Accuracy | Exact Solver | Neural Surrogate | Speedup |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **PROJECT EINSTEIN** | `EINSTEIN-SIREN` (`200k` params) | 3D Schwarzschild Null Geodesic RK4 (`40k` unseen rays) | **`99.89%`** capture · `0.0131 rad` deflection MAE | `679.47 ms` | **`6.14 ms`** | **`110.7×`** |
| **PROJECT PROMETHEUS** | `PROMETHEUS-FNO2d` (`1.19M` params) | 2D Incompressible Navier–Stokes (`128×128`) | `0.0528` 1-step rel-L2 | `499.2 ms` | **`261.5 ms`** | **`1.9×`** |
| **PROJECT FEYNMAN** | `FEYNMAN-FNO1d` (`2.40M` params) | 1D Schrödinger Tunneling (`N=256`, `64` SSFM steps) | **`99.72%`** state fidelity · `0.0102` trans. MAE | **`5.37 ms`** (`cuFFT`) | `37.71 ms` | `0.14×` |

> **Takeaway:** On small 1D grids (`N=256`), raw `cuFFT` dominates. On 2D PDEs (`128×128`), Fourier Neural Operators pull ahead (`1.9×`). On sequential 3D curved-spacetime ODE raytracing (`~150` RK4 steps/ray), a compact sinusoidal neural surrogate (`EINSTEIN-SIREN`) delivers a **`110.7×` speedup** at `99.89%` accuracy.

---

## Interactive Zero-CDN Studios (Open Locally or via GitHub Pages)

Every interactive app is a standalone single-file HTML page — zero external CDNs, WebGL2 + Canvas2D fallbacks, and optional WebAudio physics synths (muted by default, press `M`).

- **[`index.html`](index.html)** — Master exhibition gallery landing page
- **[`project_einstein/einstein_blackhole_studio.html`](project_einstein/einstein_blackhole_studio.html)** — Live GLSL 300 es Schwarzschild/Kerr raytracer, Doppler beaming, geodesic guides & gravitational-redshift pipe organ
- **[`project_feynman/feynman_quantum_studio.html`](project_feynman/feynman_quantum_studio.html)** — Dual-mode 3D hydrogenic superposition raymarcher (`|1s⟩`–`|5g,+2⟩`) & click-to-launch 2D Schrödinger double-slit sandbox
- **[`project_prometheus/prometheus_master_lab.html`](project_prometheus/prometheus_master_lab.html)** — Live 4-species self-healing Growing NCA Zoo (`butterfly`, `nautilus`, `jellyfish`, `crystal`) + real-time 2D Navier–Stokes fluid sandbox
- **[`project_genesis/genesis_living_lab.html`](project_genesis/genesis_living_lab.html)** — Live single-pixel self-healing NCA regeneration lab + Lenia species & Gray–Scott explorer
- **[`resonance_suite/resonance_v2_webgl.html`](resonance_suite/resonance_v2_webgl.html)** — Live WebGL2 FDTD Chladni vibrating plate simulator
- **[`resonance_suite/resonance_exhibition.html`](resonance_suite/resonance_exhibition.html)** — Resonance & Cymatics exhibition hub
- **[`orbital_harmonics.html`](orbital_harmonics.html)** — 4th-order Yoshida symplectic 3-body choreography (`max |ΔE/E₀| = 7.6e-11`)
- **[`chladni_resonance_lab.html`](chladni_resonance_lab.html)** — Analytical Bessel-function circular & square Chladni eigenmode explorer

---

## [`v1.0.0` Release Assets](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v1.0.0) (Films, Checkpoints & STLs)

| Category | Asset | Details |
| :--- | :--- | :--- |
| **4K UHD Colab Films** | [`einstein_gargantua_4k.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/einstein_gargantua_4k.mp4) | `3840×2160 @ 30fps`, `16s`, cathedral organ |
| | [`feynman_quantum_4k.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/feynman_quantum_4k.mp4) | `3840×2160 @ 30fps`, `16s`, 3D orbitals + 512² double-slit |
| | [`prometheus_turbulence_4k.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/prometheus_turbulence_4k.mp4) | `3840×2160 @ 30fps`, `20s`, 2D Navier–Stokes turbulence |
| | [`genesis_reef_4k.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/genesis_reef_4k.mp4) | `3840×2160 @ 30fps`, `18s`, evolved Lenia reef |
| | [`resonance_colab_4k_symphony.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/resonance_colab_4k_symphony.mp4) | `3840×2160 @ 30fps`, `15s`, 1M-grain cymatics |
| **1080p Blender 5.3 Cinema** | [`einstein_flamm_turntable.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/einstein_flamm_turntable.mp4) | `1920×1080 @ 24fps`, `12s`, Flamm's paraboloid |
| | [`feynman_armillary_turntable.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/feynman_armillary_turntable.mp4) | `1920×1080 @ 24fps`, `12s`, $3d_{z^2}$ Bloch armillary |
| | [`prometheus_liquid_gold_3d.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/prometheus_liquid_gold_3d.mp4) | `1920×1080 @ 24fps`, `10s`, liquid-gold vortex relief |
| | [`genesis_fossil_turntable.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/genesis_fossil_turntable.mp4) | `1920×1080 @ 24fps`, `12s`, 4D Lenia spacetime fossil |
| | [`resonance_cymatics_cinema.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/resonance_cymatics_cinema.mp4) | `1920×1080 @ 24fps`, `15s`, Chladni rig showcase |
| **PyTorch Checkpoints** | [`einstein_siren.pt`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/einstein_siren.pt) · [`prometheus_fno2d.pt`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/prometheus_fno2d.pt) · [`feynman_fno1d.pt`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/feynman_fno1d.pt) | Trained from scratch on CUDA |
| **3D Meshes (STL)** | [`genesis_spacetime_fossil.stl`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/genesis_spacetime_fossil.stl) · [`sand_alchemy_v2_plate.stl`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v1.0.0/sand_alchemy_v2_plate.stl) | Ready for slicing & 3D printing |

Watertight **Sculta** source scripts (`.sculta`), `.glb`, `.3mf`, `.step`, and dimensioned `.svg` engineering blueprints are committed directly in each suite's `cad/` directory.

---

## License

MIT © 2026 Ian Cowley
