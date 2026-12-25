#!/usr/bin/env python3
"""Synthesizes a 12.0s 48 kHz stereo ambient glass-chime score for the 360-deg Spacetime Fossil turntable."""

from pathlib import Path
import wave
import numpy as np
import scipy.signal as sig

SR = 48_000
DUR = 12.0
OUT = Path(__file__).resolve().parent / "fossil_turntable_score.wav"

t = np.arange(int(SR * DUR), dtype=np.float64) / SR
freqs = [146.83, 220.25, 293.66, 367.08, 440.49, 550.62]
ml = np.zeros_like(t)
mr = np.zeros_like(t)
for i, f in enumerate(freqs):
    sh = 0.72 + 0.28 * np.sin(2.0 * np.pi * (0.16 + 0.05 * i) * t + i * 0.9)
    ml += (np.sin(2.0 * np.pi * f * 0.9991 * t) + 0.16 * np.sin(4.0 * np.pi * f * t)) * sh / len(freqs)
    mr += (np.sin(2.0 * np.pi * f * 1.0009 * t) + 0.16 * np.sin(4.0 * np.pi * f * t + 0.4)) * sh / len(freqs)
sos = sig.butter(3, 1750.0, btype="low", fs=SR, output="sos")
ml = sig.sosfilt(sos, ml); mr = sig.sosfilt(sos, mr)
for ds, g in ((0.18, 0.25), (0.33, 0.16)):
    d = int(ds * SR)
    ml[d:] += mr[:-d] * g; mr[d:] += ml[:-d] * g
fi, fo = int(0.6 * SR), int(1.2 * SR)
env = np.ones_like(t); env[:fi] = np.linspace(0, 1, fi); env[-fo:] = np.linspace(1, 0, fo)
ml *= env; mr *= env
pk = max(float(np.max(np.abs(ml))), float(np.max(np.abs(mr))), 1e-6)
tgt = 10.0 ** (-1.5 / 20.0)
inter = np.empty(len(t) * 2, dtype=np.int16)
inter[0::2] = (np.clip(ml / pk * tgt, -1, 1) * 32767).astype(np.int16)
inter[1::2] = (np.clip(mr / pk * tgt, -1, 1) * 32767).astype(np.int16)
with wave.open(str(OUT), "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(inter.tobytes())
print(f"[score] Saved {OUT} ({OUT.stat().st_size:,} B)")
