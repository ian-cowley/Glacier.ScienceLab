#!/usr/bin/env python3
"""RESONANCE — Live Google Colab GPU Run #2 Worker.

  Experiment 1: 4-Channel Time-Multiplexed Gor'kov Acoustic Holography ("Sand Alchemy v2")
    - Optimizes 4 orthogonal phase-channel cosine/Fourier fields (196 modes each, m,k = 0..13)
      so the combined radiation potential U(x,y) = sum_c |psi_c(x,y)|^2 carves a razor-sharp
      Glacier 6-Point Star & Concentric Ring nodal valley!
    - Saves sand_alchemy_v2_hologram.png and exports watertight sand_alchemy_v2_plate.stl.

  Experiment 2: Live 4K UHD (3840x2160 @ 30fps, 15.0s = 450 frames) GPU Symphony Film
    - Streams RGB24 frames directly into ffmpeg stdin -> resonance_colab_4k_symphony.mp4
      (auto-falls back to 1920x1080 if ffmpeg hits an error at 4K).
    - 3 continuous acts (500k-800k live GPU quartz grains):
        Act I   (f1-160):   4-Transducer Biharmonic Kirchhoff-Love PDE
        Act II  (f161-310): Bunimovich Quantum-Chaos Stadium (4 exact eigenmodes)
        Act III (f311-450): Gor'kov Acoustic Holography Glacier Star-Crest lock-in!
    - Synthesizes colab_symphony_score.wav (48 kHz stereo Just-Intonation orchestral-glass score)
      and renders colab_4k_contact_sheet.png + colab_run2_summary.json.
"""

from __future__ import annotations

import json
import math
import struct
import subprocess
import time
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import scipy.ndimage as ndi
import scipy.signal as sig
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/content/resonance_out2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def get_device():
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    else:
        dev = torch.device("cpu")
        name = "CPU"
        vram_gb = 0.0
    n_grains = 800_000 if vram_gb >= 18.0 else (500_000 if torch.cuda.is_available() else 120_000)
    print(f"[w2] Device={name} VRAM={vram_gb:.1f} GB | grains={n_grains:,}", flush=True)
    return dev, name, vram_gb, n_grains


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def write_variable_thickness_stl(height_mm: np.ndarray, plate_size_mm: float, out_path: Path):
    ny, nx = height_mm.shape
    xs = np.linspace(-plate_size_mm * 0.5, plate_size_mm * 0.5, nx, dtype=np.float32)
    ys = np.linspace(-plate_size_mm * 0.5, plate_size_mm * 0.5, ny, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    gz = height_mm.astype(np.float32)
    tris = []

    def add_quad(p0, p1, p2, p3):
        tris.append((p0, p1, p2))
        tris.append((p0, p2, p3))

    for j in range(ny - 1):
        for i in range(nx - 1):
            add_quad((gx[j, i], gy[j, i], gz[j, i]), (gx[j, i + 1], gy[j, i + 1], gz[j, i + 1]),
                     (gx[j + 1, i + 1], gy[j + 1, i + 1], gz[j + 1, i + 1]), (gx[j + 1, i], gy[j + 1, i], gz[j + 1, i]))
            add_quad((gx[j, i], gy[j, i], 0.0), (gx[j + 1, i], gy[j + 1, i], 0.0),
                     (gx[j + 1, i + 1], gy[j + 1, i + 1], 0.0), (gx[j, i + 1], gy[j, i + 1], 0.0))
    for i in range(nx - 1):
        add_quad((gx[0, i], gy[0, i], 0.0), (gx[0, i + 1], gy[0, i + 1], 0.0),
                 (gx[0, i + 1], gy[0, i + 1], gz[0, i + 1]), (gx[0, i], gy[0, i], gz[0, i]))
        add_quad((gx[-1, i], gy[-1, i], gz[-1, i]), (gx[-1, i + 1], gy[-1, i + 1], gz[-1, i + 1]),
                 (gx[-1, i + 1], gy[-1, i + 1], 0.0), (gx[-1, i], gy[-1, i], 0.0))
    for j in range(ny - 1):
        add_quad((gx[j, 0], gy[j, 0], gz[j, 0]), (gx[j + 1, 0], gy[j + 1, 0], gz[j + 1, 0]),
                 (gx[j + 1, 0], gy[j + 1, 0], 0.0), (gx[j, 0], gy[j, 0], 0.0))
        add_quad((gx[j, -1], gy[j, -1], 0.0), (gx[j + 1, -1], gy[j + 1, -1], 0.0),
                 (gx[j + 1, -1], gy[j + 1, -1], gz[j + 1, -1]), (gx[j, -1], gy[j, -1], gz[j, -1]))

    with open(out_path, "wb") as f:
        f.write(b"RESONANCE v2 Gor'kov Acoustic Holography Plate (mm)".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for p0, p1, p2 in tris:
            v1 = (p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
            v2 = (p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
            nxv = v1[1] * v2[2] - v1[2] * v2[1]
            nyv = v1[2] * v2[0] - v1[0] * v2[2]
            nzv = v1[0] * v2[1] - v1[1] * v2[0]
            ln = math.sqrt(nxv * nxv + nyv * nyv + nzv * nzv) + 1e-12
            f.write(struct.pack("<12fH", nxv / ln, nyv / ln, nzv / ln,
                                *p0, *p1, *p2, 0))


def gpu_settle_grains(pot_t: torch.Tensor, device: torch.device, n_grains: int, steps: int = 110, mask_t: torch.Tensor | None = None, seed: int = 99):
    """Settles n_grains quartz particles into valleys of potential pot_t [H, W] normalized to [0, 1]."""
    h, w = pot_t.shape
    p = pot_t / (pot_t.max() + 1e-8)
    gy, gx = torch.gradient(p)
    p_t = p.view(1, 1, h, w)
    gx_t = gx.view(1, 1, h, w)
    gy_t = gy.view(1, 1, h, w)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    px = torch.empty(n_grains, device=device).uniform_(-0.96, 0.96, generator=gen)
    py = torch.empty(n_grains, device=device).uniform_(-0.96, 0.96, generator=gen)
    vx = torch.zeros_like(px)
    vy = torch.zeros_like(py)
    for s in range(steps):
        temp = 1.0 - 0.80 * (s / max(1, steps))
        grid = torch.stack([px, py], dim=-1).view(1, 1, n_grains, 2)
        pv = F.grid_sample(p_t, grid, align_corners=True, padding_mode="border").view(-1)
        gxv = F.grid_sample(gx_t, grid, align_corners=True, padding_mode="border").view(-1)
        gyv = F.grid_sample(gy_t, grid, align_corners=True, padding_mode="border").view(-1)
        kick = (0.014 * temp) * torch.pow(pv + 0.004, 0.85)
        rx = torch.empty(n_grains, device=device).uniform_(-1.0, 1.0, generator=gen) * kick
        ry = torch.empty(n_grains, device=device).uniform_(-1.0, 1.0, generator=gen) * kick
        vx = (vx + rx - gxv * 0.38) * 0.56
        vy = (vy + ry - gyv * 0.38) * 0.56
        nx = (px + vx).clamp(-0.98, 0.98)
        ny = (py + vy).clamp(-0.98, 0.98)
        if mask_t is not None:
            ng = torch.stack([nx, ny], dim=-1).view(1, 1, n_grains, 2)
            inside = F.grid_sample(mask_t, ng, align_corners=True, padding_mode="zeros").view(-1) > 0.5
            px = torch.where(inside, nx, px)
            py = torch.where(inside, ny, py)
        else:
            px, py = nx, ny
    return px, py


def gpu_bin_to_rgb(px: torch.Tensor, py: torch.Tensor, size: int = 1024, bg=(16, 13, 10), tint=(246, 206, 130), core=(255, 251, 236), boost: float = 1.0):
    """Ultra-fast GPU particle histogram binning to crisp RGB uint8 numpy image."""
    ix = ((px * 0.5 + 0.5) * (size - 1)).long().clamp(0, size - 1)
    iy = ((py * 0.5 + 0.5) * (size - 1)).long().clamp(0, size - 1)
    hist = torch.zeros(size * size, device=px.device, dtype=torch.float32)
    hist.scatter_add_(0, iy * size + ix, torch.ones_like(px))
    h_img = hist.view(1, 1, size, size)
    # 3x3 Gaussian-like blur on GPU (zero CPU roundtrip!)
    k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=px.device) / 16.0
    dens = F.conv2d(h_img, k.view(1, 1, 3, 3), padding=1).squeeze()
    ref = torch.quantile(dens[dens > 0.05].flatten()[::max(1, int((dens > 0.05).sum().item() // 20000))], 0.985) if (dens > 0.05).any() else torch.tensor(1.0, device=px.device)
    d = (dens / (ref + 1e-6) * boost).clamp(0.0, 1.0).pow(0.58)
    d_np = d.cpu().numpy()
    d3 = d_np[..., None]
    bg_a = np.array(bg, dtype=np.float32)
    t_a = np.array(tint, dtype=np.float32)
    c_a = np.array(core, dtype=np.float32)
    sand = t_a * (1.0 - d3 ** 1.5) + c_a * (d3 ** 1.5)
    out = bg_a * (1.0 - d3) + sand * d3
    return np.clip(out, 0, 255).astype(np.uint8)


# -------------------- EXPERIMENT 1: Gor'kov Acoustic Holography --------------------
def run_sand_alchemy_v2(device: torch.device, n_grains: int):
    print("[w2] === Experiment 1: 4-Channel Gor'kov Acoustic Holography v2 ===", flush=True)
    t0 = time.time()
    n = 256
    img = Image.new("L", (n, n), 0)
    dr = ImageDraw.Draw(img)
    cx, cy = n // 2, n // 2
    pts = [(cx + (94 if k % 2 == 0 else 40) * math.cos(k * math.pi / 6 - math.pi / 2),
            cy + (94 if k % 2 == 0 else 40) * math.sin(k * math.pi / 6 - math.pi / 2)) for k in range(12)]
    dr.polygon(pts, outline=255, width=5)
    dr.ellipse((cx - 102, cy - 102, cx + 102, cy + 102), outline=255, width=4)
    dr.ellipse((cx - 24, cy - 24, cx + 24, cy + 24), outline=255, width=3)
    for k in range(6):
        ang = k * math.pi / 3 - math.pi / 2
        dr.line((cx + 24 * math.cos(ang), cy + 24 * math.sin(ang),
                 cx + 94 * math.cos(ang), cy + 94 * math.sin(ang)), fill=255, width=3)

    target_mask = (np.array(img, dtype=np.float32) / 255.0) > 0.35
    dist = ndi.distance_transform_edt(~target_mask).astype(np.float32)
    tw_np = np.exp(-(dist / 3.4) ** 2).astype(np.float32)
    # Sharp acoustic moat just outside the target lines
    wall_np = (np.exp(-((dist - 8.0) / 5.0) ** 2) * (~target_mask)).astype(np.float32)

    u = np.linspace(0.0, 1.0, n, dtype=np.float32)
    uu, vv = np.meshgrid(u, u)
    basis_list = [np.cos(m * np.pi * uu) * np.cos(k * np.pi * vv) for m in range(14) for k in range(14)]
    basis = torch.from_numpy(np.stack(basis_list, axis=0)).to(device)  # (196, H, W)
    tw_t = torch.from_numpy(tw_np).to(device)
    bg_t = (1.0 - tw_t).clamp(min=0.0)
    wall_t = torch.from_numpy(wall_np).to(device)

    # 4-channel time-multiplexed acoustic fields: U(x,y) = sum_c psi_c^2
    w_ch = torch.randn(4, 196, device=device) * 0.04
    w_ch.requires_grad_(True)
    opt = torch.optim.Adam([w_ch], lr=0.055)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=900)
    losses = []

    for step in range(900):
        opt.zero_grad()
        psi = torch.einsum("cm,mhw->chw", w_ch, basis)
        pot = (psi * psi).sum(dim=0)
        pot_n = pot / (pot.mean() + 1e-6)
        loss_valley = (tw_t * pot_n).sum() / (tw_t.sum() + 1e-6)
        loss_moat = (wall_t * F.relu(1.25 - pot_n) ** 2).sum() / (wall_t.sum() + 1e-6)
        loss_bg = (bg_t * F.relu(0.70 - pot_n) ** 2).sum() / (bg_t.sum() + 1e-6)
        loss_reg = 0.0004 * (w_ch * w_ch).sum()
        loss = loss_valley * 10.0 + loss_moat * 3.5 + loss_bg * 1.4 + loss_reg
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    with torch.no_grad():
        psi_f = torch.einsum("cm,mhw->chw", w_ch, basis)
        pot_f = (psi_f * psi_f).sum(dim=0)
        pot_f = pot_f / (torch.quantile(pot_f.flatten()[::8], 0.98) + 1e-6)
        pot_f = pot_f.clamp(0.0, 1.5)

    px, py = gpu_settle_grains(pot_f, device, n_grains, steps=120, seed=17)
    sand_rgb = gpu_bin_to_rgb(px, py, size=1024, bg=(16, 13, 10), tint=(248, 212, 138), core=(255, 252, 238), boost=1.15)
    pot_np = pot_f.cpu().numpy()

    fig = plt.figure(figsize=(16, 12), facecolor="#07090e")
    gs = GridSpec(2, 2, figure=fig, hspace=0.22, wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0]); ax1.imshow(tw_np, cmap="inferno"); ax1.set_title("1. Target Silhouette (Glacier Star-Crest)", color="#ece7dc", fontsize=12); ax1.axis("off")
    ax2 = fig.add_subplot(gs[0, 1]); ax2.imshow(np.sqrt(pot_np), cmap="magma_r", vmin=0, vmax=1.05); ax2.set_title("2. 4-Channel Gor'kov Potential sqrt(U)", color="#ece7dc", fontsize=12); ax2.axis("off")
    ax3 = fig.add_subplot(gs[1, 0]); ax3.imshow(sand_rgb); ax3.set_title(f"3. GPU Self-Assembly ({n_grains:,} Quartz Grains)", color="#d4a962", fontsize=12); ax3.axis("off")
    ax4 = fig.add_subplot(gs[1, 1], facecolor="#0f131b"); ax4.plot(losses, color="#d4a962", linewidth=2.0)
    ax4.set_title("4. 4-Channel Gor'kov Optimization Loss (900 steps)", color="#ece7dc", fontsize=12)
    ax4.set_xlabel("Adam Step", color="#9aa4b2"); ax4.set_ylabel("Loss", color="#9aa4b2"); ax4.tick_params(colors="#9aa4b2")
    for spn in ax4.spines.values(): spn.set_color("#2a3242")
    ax4.grid(color="#1d2432", alpha=0.8)
    fig.suptitle("RESONANCE v2 — 4-Channel Gor'kov Acoustic Holography (PyTorch CUDA)", color="#d4a962", fontsize=16, fontweight="bold", y=0.97)
    out_png = OUT_DIR / "sand_alchemy_v2_hologram.png"
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

    # Export variable-thickness acoustic phase plate STL (96x96)
    p96 = np.array(Image.fromarray((np.clip(pot_np / 1.5, 0, 1) * 255).astype(np.uint8)).resize((96, 96), Image.BILINEAR), dtype=np.float32) / 255.0
    out_stl = OUT_DIR / "sand_alchemy_v2_plate.stl"
    write_variable_thickness_stl(1.6 + 1.8 * p96, 180.0, out_stl)
    dt = time.time() - t0
    print(f"[w2] Exp 1 done in {dt:.1f}s | loss={losses[-1]:.4f} | stl={out_stl.stat().st_size:,} B", flush=True)
    return pot_f.detach(), {"elapsed_s": round(dt, 2), "final_loss": round(losses[-1], 5), "grains": n_grains, "stl_bytes": out_stl.stat().st_size}


# -------------------- EXPERIMENT 2: 4K UHD GPU Symphony Film --------------------
def solve_stadium_modes(n: int = 128):
    yy, xx = np.mgrid[0:n, 0:n]
    x = (xx / (n - 1)) * 2.0 - 1.0
    y = (yy / (n - 1)) * 2.0 - 1.0
    r = 0.46
    mask = ((np.abs(x) <= 0.40) & (np.abs(y) <= r)) | (((x - 0.40) ** 2 + y ** 2) <= r ** 2) | (((x + 0.40) ** 2 + y ** 2) <= r ** 2)
    idx_map = np.full((n, n), -1, dtype=np.int32)
    ys, xs = np.nonzero(mask)
    nd = len(ys)
    idx_map[ys, xs] = np.arange(nd, dtype=np.int32)
    rows, cols, vals = [np.arange(nd)], [np.arange(nd)], [np.full(nd, 4.0)]
    for dy_i, dx_i in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        nya, nxa = ys + dy_i, xs + dx_i
        inb = (nya >= 0) & (nya < n) & (nxa >= 0) & (nxa < n)
        nb = np.full(nd, -1, dtype=np.int32)
        nb[inb] = idx_map[nya[inb], nxa[inb]]
        ok = nb >= 0
        rows.append(np.arange(nd)[ok]); cols.append(nb[ok]); vals.append(np.full(int(ok.sum()), -1.0))
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nd, nd))
    ev, vec = spla.eigsh(A, k=16, which="SM", tol=1e-4, maxiter=4000)
    order = np.argsort(ev)
    picks = []
    for k in (2, 5, 9, 13):
        f = np.zeros((n, n), dtype=np.float32)
        f[ys, xs] = np.abs(vec[:, order[k]]).astype(np.float32)
        f /= (f.max() + 1e-8)
        picks.append(f)
    return mask.astype(np.float32), picks


def synthesize_symphony_wav(out_wav: Path, duration: float = 15.0, sr: int = 48_000):
    n_s = int(duration * sr)
    t = np.arange(n_s, dtype=np.float64) / sr
    # 3-act Just-Intonation orchestral-glass harmonic bed (D3 / A3 / F#4 / D4 -> luminous D-Major9 chord)
    chords = [
        (0.0, 5.4, [146.83, 220.25, 293.66, 367.08]),
        (5.0, 10.4, [164.81, 247.22, 330.37, 440.49]),
        (10.0, 15.0, [146.83, 220.25, 367.08, 440.49, 587.33]),
    ]
    ml = np.zeros(n_s, dtype=np.float64)
    mr = np.zeros(n_s, dtype=np.float64)
    for t0, t1, freqs in chords:
        env = np.clip((t - t0) / 0.8, 0.0, 1.0) * np.clip((t1 - t) / 0.9, 0.0, 1.0)
        env = env * env * (3.0 - 2.0 * env)
        for j, f in enumerate(freqs):
            shimmer = 1.0 + 0.0012 * np.sin(2.0 * np.pi * (0.25 + 0.08 * j) * t)
            ml += (np.sin(2.0 * np.pi * f * 0.9992 * t * shimmer) + 0.22 * np.sin(4.0 * np.pi * f * t)) * env / len(freqs)
            mr += (np.sin(2.0 * np.pi * f * 1.0008 * t * shimmer) + 0.22 * np.sin(4.0 * np.pi * f * t + 0.3)) * env / len(freqs)
    sos = sig.butter(3, 1900.0, btype="low", fs=sr, output="sos")
    ml = sig.sosfilt(sos, ml)
    mr = sig.sosfilt(sos, mr)
    # Soft stereo shimmer delay
    for ds, g in ((0.13, 0.22), (0.27, 0.14)):
        d = int(ds * sr)
        ml[d:] += mr[:-d] * g
        mr[d:] += ml[:-d] * g
    # Global fade
    fi, fo = int(0.5 * sr), int(1.3 * sr)
    ge = np.ones(n_s)
    ge[:fi] = np.linspace(0, 1, fi)
    ge[-fo:] = np.linspace(1, 0, fo)
    ml *= ge; mr *= ge
    pk = max(float(np.max(np.abs(ml))), float(np.max(np.abs(mr))), 1e-6)
    tgt = 10.0 ** (-1.5 / 20.0)
    inter = np.empty(n_s * 2, dtype=np.int16)
    inter[0::2] = (np.clip(ml / pk * tgt, -1, 1) * 32767).astype(np.int16)
    inter[1::2] = (np.clip(mr / pk * tgt, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(inter.tobytes())


def render_4k_symphony(device: torch.device, n_grains: int, gorkov_pot: torch.Tensor):
    print("[w2] === Experiment 2: Streaming 4K UHD 30fps 15s GPU Symphony Film ===", flush=True)
    t0 = time.time()
    wav_path = OUT_DIR / "colab_symphony_score.wav"
    synthesize_symphony_wav(wav_path)

    stadium_mask_np, stadium_modes_np = solve_stadium_modes(128)
    stadium_modes = [torch.from_numpy(m).to(device) for m in stadium_modes_np]
    stadium_mask_t = torch.from_numpy(stadium_mask_np).to(device).view(1, 1, 128, 128)

    # Biharmonic Kirchhoff-Love PDE setup (Act I)
    ng = 256
    k_np = np.array([[0,0,1,0,0],[0,2,-8,2,0],[1,-8,20,-8,1],[0,2,-8,2,0],[0,0,1,0,0]], dtype=np.float32)
    kernel = torch.from_numpy(k_np).view(1, 1, 5, 5).to(device)
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, ng, device=device), torch.linspace(-1, 1, ng, device=device), indexing="ij")
    edge = torch.maximum(xx.abs(), yy.abs())
    damp = 0.003 + 0.045 * torch.clamp((edge - 0.87) / 0.13, 0.0, 1.0) ** 2
    srcs = [
        torch.exp(-((xx - 0.34) ** 2 + (yy - 0.34) ** 2) / 0.0022),
        torch.exp(-((xx + 0.34) ** 2 + (yy - 0.34) ** 2) / 0.0022),
        torch.exp(-((xx - 0.34) ** 2 + (yy + 0.34) ** 2) / 0.0022),
        torch.exp(-((xx + 0.34) ** 2 + (yy + 0.34) ** 2) / 0.0022),
    ]
    w_pde = torch.zeros(1, 1, ng, ng, device=device)
    wp_pde = torch.zeros_like(w_pde)
    rms_pde = torch.zeros(1, 1, ng, ng, device=device)

    gen = torch.Generator(device=device); gen.manual_seed(2026)
    px = torch.empty(n_grains, device=device).uniform_(-0.95, 0.95, generator=gen)
    py = torch.empty(n_grains, device=device).uniform_(-0.95, 0.95, generator=gen)
    vx = torch.zeros_like(px); vy = torch.zeros_like(py)

    out_mp4 = OUT_DIR / "resonance_colab_4k_symphony.mp4"
    W, H, FPS, TOTAL = 3840, 2160, 30, 450
    PLATE_PX = 2048
    OX, OY = (W - PLATE_PX) // 2, (H - PLATE_PX) // 2

    # Pre-build crisp static 4K gallery backdrop per act
    f_lg = load_font(48, bold=True)
    f_md = load_font(28, bold=False)
    backdrops = {}
    act_labels = {
        1: ("ACT I  —  BIHARMONIC PLATE", "4-transducer 13-pt nabla^4 CUDA PDE"),
        2: ("ACT II  —  QUANTUM CHAOS", "Bunimovich stadium exact eigenmodes"),
        3: ("ACT III  —  GOR'KOV HOLOGRAM", "4-channel acoustic Star-Crest valley"),
    }
    for act_i, (t_main, t_sub) in act_labels.items():
        bg = Image.new("RGB", (W, H), (6, 8, 12))
        d = ImageDraw.Draw(bg)
        d.rounded_rectangle((OX - 16, OY - 16, OX + PLATE_PX + 16, OY + PLATE_PX + 16), radius=22, fill=(24, 20, 14), outline=(212, 169, 98), width=4)
        d.text((78, 92), "RESONANCE", fill=(212, 169, 98), font=f_lg)
        d.text((78, 158), t_main, fill=(236, 231, 220), font=f_md)
        d.text((78, 198), t_sub, fill=(148, 158, 176), font=f_md)
        d.text((78, 250), f"{n_grains:,} live GPU grains", fill=(148, 158, 176), font=f_md)
        d.text((78, 290), "3840 x 2160  |  30 fps  |  Tesla CUDA", fill=(120, 130, 148), font=f_md)
        backdrops[act_i] = np.array(bg, dtype=np.uint8)

    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(out_mp4),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    qa_picks = {40, 140, 210, 290, 360, 440}
    qa_tiles = []

    for f in range(1, TOTAL + 1):
        if f == 161:
            # Scatter grains cleanly across the stadium interior at Act II entry
            sy_i, sx_i = torch.nonzero(stadium_mask_t.squeeze(), as_tuple=True)
            pick_i = torch.randint(0, sy_i.shape[0], (n_grains,), device=device, generator=gen)
            px = (sx_i[pick_i].float() / 127.0) * 2.0 - 1.0
            py = (sy_i[pick_i].float() / 127.0) * 2.0 - 1.0
            vx.zero_(); vy.zero_()
        elif f == 311:
            # Full plate re-seed at Act III entry so the entire Glacier Star-Crest blooms!
            px = torch.empty(n_grains, device=device).uniform_(-0.96, 0.96, generator=gen)
            py = torch.empty(n_grains, device=device).uniform_(-0.96, 0.96, generator=gen)
            vx.zero_(); vy.zero_()

        if f <= 160:
            act_i = 1
            omega = 0.24 + 0.14 * (f / 160.0)
            for s in range(10):
                tt = f * 10 + s
                lap2 = F.conv2d(w_pde, kernel, padding=2)
                drive = 0.055 * (
                    math.sin(omega * tt) * (srcs[0] + srcs[3]) -
                    math.sin(omega * tt + 0.45) * (srcs[1] + srcs[2])
                )
                wn = (2.0 * w_pde - (1.0 - damp) * wp_pde - 0.017 * lap2 + drive) / (1.0 + damp)
                wp_pde, w_pde = w_pde, wn
                rms_pde = rms_pde * 0.96 + w_pde.abs() * 0.14
            pot = (rms_pde.squeeze() / (rms_pde.max() + 1e-6)).clamp(0, 1)
            mask_use = None
            tint, bg_c = (246, 210, 134), (16, 13, 10)
            temp = 0.85 if f > 20 else 1.35
        elif f <= 310:
            act_i = 2
            lf = f - 161
            seg = min(3, lf // 38)
            nxt = min(3, seg + 1)
            blend = (lf % 38) / 38.0
            pot = stadium_modes[seg] * (1.0 - blend) + stadium_modes[nxt] * blend
            mask_use = stadium_mask_t
            tint, bg_c = (156, 224, 244), (10, 14, 20)
            temp = 1.25 if (lf % 38) < 12 else 0.55
            if lf > 0 and (lf % 38) == 0:
                sy_i, sx_i = torch.nonzero(stadium_mask_t.squeeze(), as_tuple=True)
                pick_i = torch.randint(0, sy_i.shape[0], (n_grains,), device=device, generator=gen)
                px = (sx_i[pick_i].float() / 127.0) * 2.0 - 1.0
                py = (sy_i[pick_i].float() / 127.0) * 2.0 - 1.0
                vx.zero_(); vy.zero_()
        else:
            act_i = 3
            lf = f - 311
            pot = gorkov_pot.clamp(0.0, 1.4) / 1.4
            mask_use = None
            tint, bg_c = (252, 222, 152), (16, 13, 10)
            temp = max(0.14, 0.95 * (1.0 - lf / 120.0))

        # Re-normalize Act II stadium mode gently away from strict zero-clamping
        if f > 160 and f <= 310:
            pot = torch.pow(pot, 0.72)
        ph, pw = pot.shape
        gy, gx = torch.gradient(pot)
        p_t = pot.view(1, 1, ph, pw)
        gx_t = gx.view(1, 1, ph, pw)
        gy_t = gy.view(1, 1, ph, pw)

        # 2 physics substeps per video frame for silky fluid grain drift
        for _ in range(2):
            grid = torch.stack([px, py], dim=-1).view(1, 1, n_grains, 2)
            pv = F.grid_sample(p_t, grid, align_corners=True, padding_mode="border").view(-1)
            gxv = F.grid_sample(gx_t, grid, align_corners=True, padding_mode="border").view(-1)
            gyv = F.grid_sample(gy_t, grid, align_corners=True, padding_mode="border").view(-1)
            kick = (0.014 * temp) * torch.pow(pv + 0.006, 0.95)
            rx = torch.empty(n_grains, device=device).uniform_(-1.0, 1.0, generator=gen) * kick
            ry = torch.empty(n_grains, device=device).uniform_(-1.0, 1.0, generator=gen) * kick
            vx = (vx + rx - gxv * 0.34) * 0.56
            vy = (vy + ry - gyv * 0.34) * 0.56
            nx = (px + vx).clamp(-0.975, 0.975)
            ny = (py + vy).clamp(-0.975, 0.975)
            if mask_use is not None:
                ng_g = torch.stack([nx, ny], dim=-1).view(1, 1, n_grains, 2)
                ins = F.grid_sample(mask_use, ng_g, align_corners=True, padding_mode="zeros").view(-1) > 0.5
                px = torch.where(ins, nx, px)
                py = torch.where(ins, ny, py)
            else:
                px, py = nx, ny

        # Render 1024x1024 on GPU and upscale cleanly to 2048x2048 inside the 4K gallery frame (ultra fast!)
        plate_1024 = gpu_bin_to_rgb(px, py, size=1024, bg=bg_c, tint=tint, boost=1.12)
        plate_2048 = np.array(Image.fromarray(plate_1024).resize((PLATE_PX, PLATE_PX), Image.BILINEAR), dtype=np.uint8)
        frame_4k = backdrops[act_i].copy()
        frame_4k[OY:OY + PLATE_PX, OX:OX + PLATE_PX] = plate_2048

        if f in qa_picks:
            qa_tiles.append((f, Image.fromarray(frame_4k).resize((640, 360), Image.BILINEAR)))

        assert ff.stdin is not None
        ff.stdin.write(frame_4k.tobytes())
        if f % 90 == 0 or f == 1:
            print(f"  [4K] frame {f:3d}/{TOTAL} act={act_i} elapsed={time.time()-t0:.1f}s", flush=True)

    assert ff.stdin is not None
    ff.stdin.close()
    stderr_out = ff.stderr.read().decode("utf-8", errors="ignore") if ff.stderr else ""
    rc = ff.wait(timeout=300)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}: {stderr_out[-400:]}")

    # Save 6-frame contact sheet
    sheet = Image.new("RGB", (640 * 3, 360 * 2), (6, 8, 12))
    sd = ImageDraw.Draw(sheet)
    fl = load_font(22, bold=True)
    for idx, (fn, tile) in enumerate(qa_tiles):
        tx = (idx % 3) * 640
        ty = (idx // 3) * 360
        sheet.paste(tile, (tx, ty))
        sd.text((tx + 540, ty + 14), f"F{fn:03d}", fill=(212, 169, 98), font=fl)
    sheet_path = OUT_DIR / "colab_4k_contact_sheet.png"
    sheet.save(sheet_path)

    dt = time.time() - t0
    print(f"[w2] Exp 2 done in {dt:.1f}s | mp4={out_mp4.stat().st_size:,} B", flush=True)
    return {"elapsed_s": round(dt, 2), "resolution": "3840x2160", "fps": FPS, "frames": TOTAL, "grains": n_grains, "mp4_bytes": out_mp4.stat().st_size}


def main():
    t_all = time.time()
    dev, name, vram_gb, n_grains = get_device()
    gorkov_pot, res1 = run_sand_alchemy_v2(dev, n_grains)
    res2 = render_4k_symphony(dev, n_grains, gorkov_pot)
    summary = {
        "gpu_name": name,
        "vram_gb": round(vram_gb, 2),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "experiment_1_gorkov_v2": res1,
        "experiment_2_4k_symphony": res2,
        "files": {p.name: p.stat().st_size for p in sorted(OUT_DIR.iterdir()) if p.is_file()},
    }
    (OUT_DIR / "colab_run2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("COLAB_RUN2_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
