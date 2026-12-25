# Glacier.ScienceLab

Computational physics, scratch-trained neural PDE and geodesic surrogates, watertight parametric CAD sculptures (**Sculta**), **Blender 5.3** cinema renders, and zero-CDN real-time **WebGPU / WebNN / WebGL2 / Canvas2D** interactive laboratories.

All eight suites combine real numerical solvers, mathematical sanity proofs, visual QA contact sheets, and interactive browser apps with zero external CDN dependencies. Heavy 4K UHD films, 1080p Blender turntables, trained PyTorch checkpoints (`.pt`), and 3D printable `.stl` meshes live in the [**`v2.1.0`**](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v2.1.0) (Poincaré), [**`v2.0.0`**](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v2.0.0) (Laplace & Maxwell), and [**`v1.0.0`**](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v1.0.0) (Einstein, Feynman, Prometheus, Genesis & Resonance) GitHub Releases.

---

## Hero Showcase

| **PROJECT POINCARÉ** — Chaos Fractals & 3D Strange Attractors (`CUDA RK4`) | **Hénon–Heiles KAM Tori & `POINCARE-HNN` Plate** |
| :---: | :---: |
| ![Poincaré Chaos 4K](project_poincare/colab/poincare_chaos_still_4k.png) | ![Poincaré Chaos Plate](project_poincare/colab/poincare_chaos_plate_4k.png) |
| **Lorenz Attractor** — Sculta 12-Part Copper/Brass CAD → Blender 5.3 Cycles OptiX | **Tidal Orrery** — Sculta 11-Part CAD → Blender 5.3 Cycles OptiX |
| ![Poincaré Attractor Cycles](project_poincare/cinema/poincare_attractor_cycles.png) | ![Tidal Orrery Cycles](project_laplace/cinema/laplace_orrery_cycles.png) |

| **PROJECT LAPLACE** — Rotating-Sphere Shallow-Water Ocean Tides (`512×256` CUDA) | **PROJECT MAXWELL** — 2D TMz Yee-Grid FDTD Photonics (`512×512` CUDA) |
| :---: | :---: |
| ![Laplace Tides 4K](project_laplace/colab/laplace_tides_still_4k.png) | ![Maxwell Photonics 4K](project_maxwell/colab/maxwell_photonics_still_4k.png) |
| **Amphidromic Co-Range & `LAPLACE-FNO2d` Plate** | **Photonic Resonator** — Sculta 27-Part CAD → Blender 5.3 Cycles OptiX |
| ![Laplace Tides Plate](project_laplace/colab/laplace_tides_plate_4k.png) | ![Photonic Resonator Cycles](project_maxwell/cinema/maxwell_resonator_cycles.png) |

| **Fresnel, Cloaking & `MAXWELL-FNO2d` Plate** | **PROJECT EINSTEIN** — Native 4K Schwarzschild Black Hole (`8.29M` RK4 Rays) |
| :---: | :---: |
| ![Maxwell Photonics Plate](project_maxwell/colab/maxwell_photonics_plate_4k.png) | ![Einstein Gargantua 4K](project_einstein/colab/einstein_gargantua_still_4k.png) |

| **Flamm's Paraboloid** — Sculta 17-Part CAD → Blender 5.3 Cycles OptiX | **$3d_{z^2}$ Bloch Armillary** — Sculta 12-Part CAD → Blender 5.3 Cycles OptiX |
| :---: | :---: |
| ![Flamm Sculpture Cycles](project_einstein/cinema/einstein_flamm_cycles.png) | ![Bloch Armillary Cycles](project_feynman/cinema/feynman_armillary_cycles.png) |
| **Bardeen–Kerr Shadow & `EINSTEIN-SIREN` Plate** | **Double-Slit, Tunneling & `FEYNMAN-FNO1d` Plate** |
| ![Einstein Kerr Plate](project_einstein/colab/einstein_kerr_shadow_plate_4k.png) | ![Feynman Quantum Plate](project_feynman/colab/feynman_quantum_plate_4k.png) |

| **2D Navier–Stokes & `PROMETHEUS-FNO2d` Plate** | **Gray–Scott Turing Phase Atlas (`3.2M` PDE Steps)** |
| :---: | :---: |
| ![Prometheus FNO Plate](project_prometheus/colab/prometheus_fno_paper_plate_4k.png) | ![Turing Phase Atlas](project_genesis/evox1/turing_phase_atlas_4k.png) |

---

## Empirical Neural-Surrogate Benchmark Summary

Where do scratch-trained neural operators actually beat optimized CUDA numerical solvers?

| Suite | Model | Physics Problem | Accuracy | Exact Solver | Neural Surrogate | Speedup |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **PROJECT EINSTEIN** | `EINSTEIN-SIREN` (`200k` params) | 3D Schwarzschild Null Geodesic RK4 (`40k` unseen rays) | **`99.89%`** capture · `0.0131 rad` deflection MAE | `679.47 ms` | **`6.14 ms`** | **`110.7×`** |
| **PROJECT POINCARÉ** | `POINCARE-HNN` (`33.8k` params) | 2D Chaotic Hénon–Heiles Hamiltonian (`400`-step rollout) | **`99.97%`** R² · **`0.349%`** median \|ΔE/E₀\| | `1.643%` drift (`MLP-ODE`) | **`0.349%`** drift (`HNN`) | **`4.7×` better** conservation |
| **PROJECT LAPLACE** | `LAPLACE-FNO2d` (`7.09M` params) | Rotating-Sphere Shallow-Water Tides (`128×64`, `32` RK2 steps) | **`0.0425`** rel-L2 · `0.0060` η MAE | `264.81 ms` | **`67.50 ms`** | **`3.9×`** |
| **PROJECT MAXWELL** | `MAXWELL-FNO2d` (`9.45M` params) | 2D TMz Yee FDTD EM Scattering (`128×128`, `220` steps) | **`91.22%`** corr · `0.4054` rel-L2 | `360.45 ms` | **`174.85 ms`** | **`2.1×`** |
| **PROJECT PROMETHEUS** | `PROMETHEUS-FNO2d` (`1.19M` params) | 2D Incompressible Navier–Stokes (`128×128`) | `0.0528` 1-step rel-L2 | `499.22 ms` | **`261.50 ms`** | **`1.9×`** |
| **PROJECT FEYNMAN** | `FEYNMAN-FNO1d` (`2.40M` params) | 1D Schrödinger Tunneling (`N=256`, `64` SSFM steps) | **`99.72%`** state fidelity · `0.0102` trans. MAE | **`5.37 ms`** (`cuFFT`) | `37.71 ms` | `0.14×` |

> **Takeaway:** On small 1D grids (`N=256`), raw `cuFFT` dominates. On 2D PDEs (`128×64` to `128×128`), Fourier Neural Operators consistently outperform explicit CUDA time-stepping (`1.9×`–`3.9×`). On sequential 3D curved-spacetime ODE raytracing (`~150` RK4 steps/ray), a compact sinusoidal neural surrogate (`EINSTEIN-SIREN`) delivers a **`110.7×` speedup** at `99.89%` accuracy. On chaotic Hamiltonian dynamics (`Hénon–Heiles`), baking symplectic structure directly into the network (`POINCARE-HNN`) cuts 400-step energy drift by **`4.7×`** at matched parameter count.

---

## Interactive Zero-CDN Studios (Open Locally or via GitHub Pages)

Every interactive app is a standalone single-file HTML page — zero external CDNs, hardware-accelerated WebGPU / WebNN / WebGL2 + Canvas2D fallbacks, and optional WebAudio physics synths (muted by default, press `M`).

- **[`index.html`](index.html)** — Master exhibition gallery landing page
- **[`project_poincare/poincare_chaos_studio.html`](project_poincare/poincare_chaos_studio.html)** — Interactive Double-Pendulum RK4 Chaos Swarm (`20`–`400` twin pendulums) & orbiting 3D Strange Attractors (Lorenz, Aizawa, Halvorsen, Dadras) with WebAudio chimes & PNG export
- **[`project_laplace/laplace_tide_engine_v2.html`](project_laplace/laplace_tide_engine_v2.html)** — Refined Lunar+Solar Spring/Neap Tidal Engine (zero-leak WebNN buffers, WebGL2 raymarched globe, solar terminator, surf synth & PNG export)
- **[`project_laplace/laplace_kerr_radiance_v2.html`](project_laplace/laplace_kerr_radiance_v2.html)** — Refined Kerr Radiance Photon Engine (procedural `@builtin(vertex_index)` WGSL `1M`–`16.7M` photons, WebGL2 fallback, ISCO shrinking, relativistic polar jets & Doppler beaming)
- **[`project_maxwell/maxwell_photonics_studio.html`](project_maxwell/maxwell_photonics_studio.html)** — Interactive 2D TMz Yee-grid FDTD sandbox (cloaking, photonic crystal bend, lenses & live probes)
- **[`project_einstein/einstein_blackhole_studio.html`](project_einstein/einstein_blackhole_studio.html)** — Live GLSL 300 es Schwarzschild/Kerr raytracer, Doppler beaming, geodesic guides & gravitational-redshift pipe organ
- **[`project_feynman/feynman_quantum_studio.html`](project_feynman/feynman_quantum_studio.html)** — Dual-mode 3D hydrogenic superposition raymarcher (`|1s⟩`–`|5g,+2⟩`) & click-to-launch 2D Schrödinger double-slit sandbox
- **[`project_prometheus/prometheus_master_lab.html`](project_prometheus/prometheus_master_lab.html)** — Live 4-species self-healing Growing NCA Zoo (`butterfly`, `nautilus`, `jellyfish`, `crystal`) + real-time 2D Navier–Stokes fluid sandbox
- **[`project_genesis/genesis_living_lab.html`](project_genesis/genesis_living_lab.html)** — Live single-pixel self-healing NCA regeneration lab + Lenia species & Gray–Scott explorer
- **[`resonance_suite/resonance_v2_webgl.html`](resonance_suite/resonance_v2_webgl.html)** — Live WebGL2 FDTD Chladni vibrating plate simulator
- **[`resonance_suite/resonance_exhibition.html`](resonance_suite/resonance_exhibition.html)** — Resonance & Cymatics exhibition hub
- **[`orbital_harmonics.html`](orbital_harmonics.html)** — 4th-order Yoshida symplectic 3-body choreography (`max |ΔE/E₀| = 7.6e-11`)
- **[`chladni_resonance_lab.html`](chladni_resonance_lab.html)** — Analytical Bessel-function circular & square Chladni eigenmode explorer

---

## Release Assets (4K Films, Turntables, Checkpoints & STLs)

### [`v2.1.0`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v2.1.0) — PROJECT POINCARÉ

| Category | Asset | Details |
| :--- | :--- | :--- |
| **4K UHD Colab Film** | [`poincare_chaos_4k.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.1.0/poincare_chaos_4k.mp4) | `3840×2160 @ 30fps`, `16s`, FTLE double-pendulum fractal + orbiting 3D Lorenz, Aizawa & Halvorsen attractors |
| **1080p Blender 5.3 Cinema** | [`poincare_attractor_turntable.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.1.0/poincare_attractor_turntable.mp4) | `1920×1080 @ 24fps`, `12s`, brushed copper-gold & brass Lorenz attractor sculpture |
| **PyTorch Checkpoint** | [`poincare_hnn.pt`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.1.0/poincare_hnn.pt) | `POINCARE-HNN` + matched `MLP-ODE` baseline (`Tesla T4`, `4.7×` lower energy drift) |

### [`v2.0.0`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v2.0.0) — PROJECT LAPLACE & PROJECT MAXWELL

| Category | Asset | Details |
| :--- | :--- | :--- |
| **4K UHD Colab Films** | [`laplace_tides_4k.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.0.0/laplace_tides_4k.mp4) | `3840×2160 @ 30fps`, `16s`, rotating-sphere ocean tides & co-tidal contours |
| | [`maxwell_photonics_4k.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.0.0/maxwell_photonics_4k.mp4) | `3840×2160 @ 30fps`, `16s`, cloaking, photonic crystal bend & lens caustic |
| **1080p Blender 5.3 Cinema** | [`laplace_orrery_turntable.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.0.0/laplace_orrery_turntable.mp4) | `1920×1080 @ 24fps`, `12s`, brass & sapphire tidal orrery |
| | [`maxwell_resonator_turntable.mp4`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.0.0/maxwell_resonator_turntable.mp4) | `1920×1080 @ 24fps`, `12s`, sapphire dielectric photonic resonator |
| **PyTorch Checkpoints** | [`laplace_fno2d.pt`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.0.0/laplace_fno2d.pt) · [`maxwell_fno2d.pt`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/download/v2.0.0/maxwell_fno2d.pt) | Trained from scratch on CUDA (`Tesla T4`) |

### [`v1.0.0`](https://github.com/ian-cowley/Glacier.ScienceLab/releases/tag/v1.0.0) — EINSTEIN, FEYNMAN, PROMETHEUS, GENESIS & RESONANCE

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
