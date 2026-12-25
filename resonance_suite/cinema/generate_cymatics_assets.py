#!/usr/bin/env python3
"""RESONANCE — 360-Frame Physical Sand Solver & 48 kHz Stereo Score Generator.

Simulates 28,000 quartz sand grains across 5 choreographed harmonic acts (15.0s @ 24fps):
  Act 1 (f1-72):    Maltese Cross (1, 3)         D4  293.66 Hz
  Act 2 (f73-144):  Labyrinth (2, 5)             F#4 367.08 Hz (Just 5/4)
  Act 3 (f145-216): Starburst Mandala (3, 7)     A4  440.49 Hz (Just 3/2)
  Act 4 (f217-288): Acoustic Butterfly (4, 9)    C#5 550.62 Hz (Just 15/8)
  Act 5 (f289-360): Circular Bessel Rose J4,2    D5  587.33 Hz (Octave shimmer)

Outputs:
  textures/sand_0001.png .. sand_0360.png  (1024x1024 grayscale quartz density + sparkle)
  resonance_score.wav                      (48 kHz stereo 16-bit PCM, -1.5 dBFS)
"""

from __future__ import annotations

import math
import time
import wave
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig
import scipy.special as sp
from PIL import Image

OUT_DIR = Path(__file__).resolve().parent
TEX_DIR = OUT_DIR / "textures"
TEX_DIR.mkdir(parents=True, exist_ok=True)

N_GRAINS = 28_000
N_FRAMES = 360
FPS = 24
DURATION = N_FRAMES / FPS  # 15.0 s
SR = 48_000
TEX_SIZE = 1024

# Exact Bessel zero j_{4,2}
J42 = float(sp.jn_zeros(4, 2)[1])

ACTS = [
    {"start": 1,   "end": 72,  "shape": "square",   "m": 1, "n": 3, "gamma": -1.0,  "freq": 293.66},
    {"start": 73,  "end": 144, "shape": "square",   "m": 2, "n": 5, "gamma": -1.0,  "freq": 367.08},
    {"start": 145, "end": 216, "shape": "square",   "m": 3, "n": 7, "gamma": -1.0,  "freq": 440.49},
    {"start": 217, "end": 288, "shape": "square",   "m": 4, "n": 9, "gamma": -0.78, "freq": 550.62},
    {"start": 289, "end": 360, "shape": "circular", "m": 4, "n": 2, "gamma": 0.0,   "freq": 587.33},
]


def eval_act_psi(x: np.ndarray, y: np.ndarray, act: dict) -> np.ndarray:
    if act["shape"] == "square":
        u = 0.5 * (x + 1.0)
        v = 0.5 * (y + 1.0)
        m, n, g = act["m"], act["n"], act["gamma"]
        c1 = np.cos(m * np.pi * u) * np.cos(n * np.pi * v)
        c2 = np.cos(n * np.pi * u) * np.cos(m * np.pi * v)
        return 0.55 * (c1 + g * c2)
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    # Softly fade circular rose past r=0.92 inside square plate
    env = np.clip(1.0 - np.maximum(0.0, r - 0.88) / 0.12, 0.0, 1.0)
    return sp.jv(4, J42 * np.clip(r / 0.94, 0.0, 1.0)) * np.cos(4.0 * th) * (0.25 + 0.75 * env)


def simulate_sand_sequence():
    t0 = time.time()
    rng = np.random.default_rng(2026)

    # Start evenly scattered across square brass plate (avoiding central cap nut r < 0.085)
    px = rng.uniform(-0.96, 0.96, N_GRAINS).astype(np.float32)
    py = rng.uniform(-0.96, 0.96, N_GRAINS).astype(np.float32)
    vx = np.zeros(N_GRAINS, dtype=np.float32)
    vy = np.zeros(N_GRAINS, dtype=np.float32)

    # Subtle persistent grain sparkle bias (tiny quartz crystals catch studio light unevenly)
    sparkle_w = (0.7 + 0.6 * rng.random(N_GRAINS)).astype(np.float32)

    v_rms_curve = np.zeros(N_FRAMES, dtype=np.float32)
    eps = 0.0085

    def get_blended_psi(x: np.ndarray, y: np.ndarray, frame: int) -> tuple[np.ndarray, float]:
        act_idx = min(len(ACTS) - 1, (frame - 1) // 72)
        local_f = (frame - 1) % 72
        act = ACTS[act_idx]
        # Crossfade during first 10 frames of acts 2..5
        if act_idx > 0 and local_f < 12:
            prev = ACTS[act_idx - 1]
            alpha = 0.5 - 0.5 * math.cos(math.pi * (local_f + 1) / 12.0)
            psi = (1.0 - alpha) * eval_act_psi(x, y, prev) + alpha * eval_act_psi(x, y, act)
            burst = 1.65 * math.sin(math.pi * local_f / 12.0)
        else:
            psi = eval_act_psi(x, y, act)
            # Gentle settle as each act locks in
            burst = 0.25 if local_f > 46 else 0.72
            if act_idx == 0 and local_f < 12:
                burst = 1.45
        return psi, burst

    print(f"[cinema] Simulating {N_GRAINS:,} grains x {N_FRAMES} frames -> {TEX_DIR}...", flush=True)
    for frame in range(1, N_FRAMES + 1):
        substeps = 3
        frame_speed = 0.0
        for _ in range(substeps):
            psi, burst = get_blended_psi(px, py, frame)
            apsi = np.abs(psi)
            psi_xp, _ = get_blended_psi(px + eps, py, frame)
            psi_xm, _ = get_blended_psi(px - eps, py, frame)
            psi_yp, _ = get_blended_psi(px, py + eps, frame)
            psi_ym, _ = get_blended_psi(px, py - eps, frame)
            gx = (np.abs(psi_xp) - np.abs(psi_xm)) / (2.0 * eps)
            gy = (np.abs(psi_yp) - np.abs(psi_ym)) / (2.0 * eps)

            amp = 0.022 * burst
            kick = (0.001 + amp) * np.power(apsi + 0.015, 1.12)
            drift = 0.0038 * (0.45 + 0.7 * min(1.3, burst)) * (apsi + 0.06)

            dvx = rng.uniform(-1.0, 1.0, N_GRAINS).astype(np.float32) * kick - gx * drift
            dvy = rng.uniform(-1.0, 1.0, N_GRAINS).astype(np.float32) * kick - gy * drift
            vx = (vx + dvx) * 0.56
            vy = (vy + dvy) * 0.56
            px = np.clip(px + vx, -0.96, 0.96)
            py = np.clip(py + vy, -0.96, 0.96)

            # Push sand outside central brass hex cap nut (r < 0.095 on normalized 194mm sheet)
            rc = np.hypot(px, py)
            in_nut = rc < 0.095
            if np.any(in_nut):
                inv = 0.098 / np.maximum(rc[in_nut], 1e-5)
                px[in_nut] *= inv
                py[in_nut] *= inv
                vx[in_nut] *= 0.2
                vy[in_nut] *= 0.2

            frame_speed += float(np.sqrt(np.mean(vx * vx + vy * vy)))

        v_rms_curve[frame - 1] = frame_speed / substeps

        # Render crisp 1024x1024 grayscale density + fine sparkle micro-grains
        ix = np.clip(((px * 0.5 + 0.5) * (TEX_SIZE - 1)).astype(np.int32), 0, TEX_SIZE - 1)
        iy = np.clip(((py * 0.5 + 0.5) * (TEX_SIZE - 1)).astype(np.int32), 0, TEX_SIZE - 1)
        hist = np.zeros((TEX_SIZE, TEX_SIZE), dtype=np.float32)
        np.add.at(hist, (iy, ix), sparkle_w)
        # Blend sharp micro-grains with soft dune body so Blender bump & specular catch every ridge!
        dune = ndi.gaussian_filter(hist, sigma=1.15)
        raw = np.clip(hist * 0.42 + dune * 1.65, 0.0, 255.0)
        p99 = float(np.percentile(raw[raw > 0.05], 99.0)) if np.any(raw > 0.05) else 1.0
        img_f = np.clip(raw / max(p99 * 0.85, 1e-4), 0.0, 1.0) ** 0.58
        # Clean circular mask inside cap nut
        yy, xx = np.ogrid[0:TEX_SIZE, 0:TEX_SIZE]
        nut_r = (0.088 * (TEX_SIZE / 2.0)) ** 2
        center_mask = ((xx - TEX_SIZE / 2.0) ** 2 + (yy - TEX_SIZE / 2.0) ** 2) < nut_r
        img_f[center_mask] = 0.0

        u8 = (img_f * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="L").save(TEX_DIR / f"sand_{frame:04d}.png", compress_level=3)

        if frame % 60 == 0 or frame == 1:
            print(f"  frame {frame:3d}/{N_FRAMES} | v_rms={v_rms_curve[frame-1]:.5f} | elapsed={time.time()-t0:.1f}s", flush=True)

    return v_rms_curve


def synthesize_stereo_score(v_rms_curve: np.ndarray, out_wav: Path):
    print(f"[cinema] Synthesizing 15.0s 48 kHz stereo score -> {out_wav.name}...", flush=True)
    n_samples = int(DURATION * SR)
    t = np.arange(n_samples, dtype=np.float64) / SR

    # Smooth frequency trajectory gliding between the 5 Just-Intonation acts
    freq_env = np.empty(n_samples, dtype=np.float64)
    for i, act in enumerate(ACTS):
        i0 = int((act["start"] - 1) / FPS * SR)
        i1 = int(act["end"] / FPS * SR)
        freq_env[i0:i1] = act["freq"]
    # Smooth portamento glides at act boundaries (0.35s Gaussian)
    freq_env = ndi.gaussian_filter1d(freq_env, sigma=int(0.22 * SR))

    # Instantaneous phase for silky continuous pitch bends
    phase_l = 2.0 * np.pi * np.cumsum(freq_env * 0.9991) / SR
    phase_r = 2.0 * np.pi * np.cumsum(freq_env * 1.0009) / SR
    phase_sub = 2.0 * np.pi * np.cumsum(freq_env * 0.5) / SR

    # Bowed-brass harmonic drone (warm fundamental + gentle 2nd/3rd/5th partials + slow breath LFO)
    lfo = 0.88 + 0.12 * np.sin(2.0 * np.pi * 0.35 * t)
    drone_l = (0.50 * np.sin(phase_l) + 0.24 * np.sin(2.0 * phase_l) + 0.09 * np.sin(3.0 * phase_l) + 0.04 * np.sin(5.0 * phase_l) + 0.22 * np.sin(phase_sub)) * lfo
    drone_r = (0.50 * np.sin(phase_r) + 0.24 * np.sin(2.0 * phase_r) + 0.09 * np.sin(3.0 * phase_r) + 0.04 * np.sin(5.0 * phase_r) + 0.22 * np.sin(phase_sub + 0.15)) * lfo

    # Gentle warm low-pass filter on bowed drone
    sos_lp = sig.butter(3, 1850.0, btype="low", fs=SR, output="sos")
    drone_l = sig.sosfilt(sos_lp, drone_l)
    drone_r = sig.sosfilt(sos_lp, drone_r)

    # Bell-like resonant harmonic chimes marking the exact start of each act
    chime_l = np.zeros(n_samples, dtype=np.float64)
    chime_r = np.zeros(n_samples, dtype=np.float64)
    for idx, act in enumerate(ACTS):
        t0_s = (act["start"] - 1) / FPS
        s0 = int(t0_s * SR)
        dur_c = min(n_samples - s0, int(2.6 * SR))
        tc = np.arange(dur_c, dtype=np.float64) / SR
        f0 = act["freq"] * (2.0 if idx == 4 else 1.0)
        env = np.exp(-tc * 2.1) * np.minimum(1.0, tc / 0.012)
        bell = (0.65 * np.sin(2.0 * np.pi * f0 * tc) +
                0.28 * np.sin(2.0 * np.pi * f0 * 2.002 * tc) * np.exp(-tc * 1.4) +
                0.15 * np.sin(2.0 * np.pi * f0 * 3.01 * tc) * np.exp(-tc * 2.8)) * env * 0.28
        pan = 0.35 + 0.30 * (idx % 2)
        chime_l[s0:s0 + dur_c] += bell * (1.0 - pan * 0.4)
        chime_r[s0:s0 + dur_c] += bell * (0.6 + pan * 0.4)

    # Physics-driven quartz sand whisper layer (band-passed noise modulated by REAL grain v_rms!)
    v_norm = (v_rms_curve - v_rms_curve.min()) / (v_rms_curve.max() - v_rms_curve.min() + 1e-8)
    v_audio = np.interp(t, np.linspace(0.0, DURATION, N_FRAMES), v_norm)
    v_audio = ndi.gaussian_filter1d(v_audio, sigma=int(0.04 * SR))
    rng = np.random.default_rng(77)
    sos_bp = sig.butter(3, [1900.0, 7400.0], btype="band", fs=SR, output="sos")
    sand_l = sig.sosfilt(sos_bp, rng.normal(0.0, 1.0, n_samples)) * (0.04 + 0.30 * v_audio)
    sand_r = sig.sosfilt(sos_bp, rng.normal(0.0, 1.0, n_samples)) * (0.04 + 0.30 * v_audio)

    mix_l = drone_l * 0.55 + chime_l + sand_l * 0.28
    mix_r = drone_r * 0.55 + chime_r + sand_r * 0.28

    # Subtle multi-tap stereo shimmer reverb tail
    taps = [(0.113, 0.20), (0.217, 0.14), (0.349, 0.09)]
    wet_l = np.zeros_like(mix_l)
    wet_r = np.zeros_like(mix_r)
    for delay_s, gain in taps:
        d = int(delay_s * SR)
        wet_l[d:] += mix_r[:-d] * gain
        wet_r[d:] += mix_l[:-d] * gain
    mix_l += wet_l
    mix_r += wet_r

    # Master fade-in (0.4s) & fade-out (1.2s)
    fade_in = int(0.40 * SR)
    fade_out = int(1.20 * SR)
    env_m = np.ones(n_samples, dtype=np.float64)
    env_m[:fade_in] = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade_in) / fade_in)
    env_m[-fade_out:] = 0.5 + 0.5 * np.cos(np.pi * np.arange(fade_out) / fade_out)
    mix_l *= env_m
    mix_r *= env_m

    # Normalize cleanly to -1.5 dBFS
    peak = max(float(np.max(np.abs(mix_l))), float(np.max(np.abs(mix_r))), 1e-6)
    target = 10.0 ** (-1.5 / 20.0)
    mix_l = np.clip(mix_l / peak * target, -1.0, 1.0)
    mix_r = np.clip(mix_r / peak * target, -1.0, 1.0)

    interleaved = np.empty(n_samples * 2, dtype=np.int16)
    interleaved[0::2] = (mix_l * 32767.0).astype(np.int16)
    interleaved[1::2] = (mix_r * 32767.0).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(interleaved.tobytes())
    print(f"[cinema] Saved {out_wav} ({out_wav.stat().st_size:,} B)", flush=True)


def main():
    v_rms = simulate_sand_sequence()
    synthesize_stereo_score(v_rms, OUT_DIR / "resonance_score.wav")
    print("[cinema] ALL SAND & SCORE ASSETS READY.", flush=True)


if __name__ == "__main__":
    main()
