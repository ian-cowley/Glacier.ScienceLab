#!/usr/bin/env python3
"""Unpacks Colab Navier-Stokes vortex_relief_240.npz into 240 smooth 512x512 PNGs + stereo score."""

from pathlib import Path
import wave
import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig
from PIL import Image

CIN = Path(__file__).resolve().parent
TEX = CIN / "textures"
TEX.mkdir(parents=True, exist_ok=True)
NPZ = Path(__file__).resolve().parent.parent / "colab" / "vortex_relief_240.npz"

data = np.load(NPZ)["frames"]  # (240, 256, 256) uint8
print(f"[vortex] Unpacking {data.shape[0]} vorticity relief frames...")
for i in range(data.shape[0]):
    arr = ndi.gaussian_filter(data[i].astype(np.float32), sigma=0.8)
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").resize((512, 512), Image.BICUBIC)
    im.save(TEX / f"vortex_{i+1:04d}.png", compress_level=2)

# Synthesize 10.0s 48 kHz stereo dark-cello & molten-gold shimmer score
SR, DUR = 48_000, 10.0
t = np.arange(int(SR * DUR), dtype=np.float64) / SR
freqs = [73.42, 110.12, 146.83, 220.25, 293.66]
ml = np.zeros_like(t); mr = np.zeros_like(t)
for j, f in enumerate(freqs):
    sh = 0.78 + 0.22 * np.sin(2.0 * np.pi * (0.20 + 0.06 * j) * t + j * 0.7)
    ml += (np.sin(2.0 * np.pi * f * 0.999 * t) + 0.25 * np.sin(4.0 * np.pi * f * t)) * sh / len(freqs)
    mr += (np.sin(2.0 * np.pi * f * 1.001 * t) + 0.25 * np.sin(4.0 * np.pi * f * t + 0.35)) * sh / len(freqs)
sos = sig.butter(3, 1400.0, btype="low", fs=SR, output="sos")
ml = sig.sosfilt(sos, ml); mr = sig.sosfilt(sos, mr)
for ds, g in ((0.17, 0.22), (0.31, 0.14)):
    d = int(ds * SR)
    ml[d:] += mr[:-d] * g; mr[d:] += ml[:-d] * g
fi, fo = int(0.5 * SR), int(1.0 * SR)
env = np.ones_like(t); env[:fi] = np.linspace(0, 1, fi); env[-fo:] = np.linspace(1, 0, fo)
ml *= env; mr *= env
pk = max(float(np.max(np.abs(ml))), float(np.max(np.abs(mr))), 1e-6)
tgt = 10.0 ** (-1.5 / 20.0)
inter = np.empty(len(t) * 2, dtype=np.int16)
inter[0::2] = (np.clip(ml / pk * tgt, -1, 1) * 32767).astype(np.int16)
inter[1::2] = (np.clip(mr / pk * tgt, -1, 1) * 32767).astype(np.int16)
wav_p = CIN / "liquid_gold_score.wav"
with wave.open(str(wav_p), "wb") as wf:
    wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(SR); wf.writeframes(inter.tobytes())
print(f"[vortex] Ready: {data.shape[0]} textures + {wav_p.name} ({wav_p.stat().st_size:,} B)")
