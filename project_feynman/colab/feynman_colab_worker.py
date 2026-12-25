#!/usr/bin/env python3
"""
PROJECT FEYNMAN — Google Colab CUDA Worker
1) Exact 3D Hydrogenic Volumetric Orbital Raymarcher + 2D Split-Step Fourier Double-Slit:
   - Native 4K 2x2 orbital gallery poster (8,294,400 volumetric rays):
     feynman_orbitals_still_4k.png
   - 3-act 16s 30fps 4K UHD film (480 frames + synthesized Rydberg glass-harp & cello):
     feynman_quantum_4k.mp4
   - 6-frame contact sheet: feynman_4k_contact_sheet.png
2) FEYNMAN-FNO1d: 4-layer 1D Spectral Fourier Neural Operator trained from scratch on
   5,000 exact 64-step Split-Step Fourier Schrödinger trajectories (benchmarked on 1,000 unseen):
   - feynman_fno1d.pt, feynman_eval_data.npz, feynman_colab_summary.json
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path("/content/feynman_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_font(size: int, bold: bool = False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def normalize_vec(v: torch.Tensor) -> torch.Tensor:
    return v / torch.clamp(torch.linalg.norm(v, dim=-1, keepdim=True), min=1e-8)


def phase_to_rgb(phase: torch.Tensor) -> torch.Tensor:
    """Map quantum phase angle in [-pi, pi] smoothly to vivid saturated RGB."""
    h = (phase / (2.0 * math.pi)) % 1.0
    # Offset so 0 rad -> electric sapphire/cyan, pi -> luminous amber/gold
    h = (h + 0.54) % 1.0
    r = torch.clamp(torch.abs(h * 6.0 - 3.0) - 1.0, 0.0, 1.0)
    g = torch.clamp(2.0 - torch.abs(h * 6.0 - 2.0), 0.0, 1.0)
    b = torch.clamp(2.0 - torch.abs(h * 6.0 - 4.0), 0.0, 1.0)
    # Soften extreme primaries for optical crystal aesthetic
    rgb = torch.stack([r, g, b], dim=-1)
    return 0.16 + 0.84 * rgb


def tonemap_aces_u8(hdr: torch.Tensor, exposure: float = 0.90) -> np.ndarray:
    x = torch.clamp(hdr * exposure, min=0.0)
    mapped = torch.clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)
    srgb = torch.pow(mapped, 1.0 / 2.2)
    return (srgb * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# EXACT 3D HYDROGENIC WAVEFUNCTIONS (singularity-free Cartesian form, Z=1, a0=1)
# Returns complex tensor psi(x, y, z) normalized visually so peak |psi| ~ 1.0
# ─────────────────────────────────────────────────────────────────────────────

def eval_orbital(state_id: int, p: torch.Tensor) -> torch.Tensor:
    """
    p: (..., 3) in normalized viewer sphere coords [-1, 1] (scaled to Bohr radii per n).
    state_id:
      0 -> |2,1,0>  (2p_z)
      1 -> |3,2,0>  (3d_z^2)
      2 -> |3,2,+1> (3d_m+1)
      3 -> |4,3,0>  (4f_z^3)
      4 -> |4,3,+2> (4f_m+2)
      5 -> |5,4,+2> (5g_m+2)
      6 -> |5,4,-1> (5g_m-1)
    """
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    r2 = x * x + y * y + z * z
    r = torch.sqrt(torch.clamp(r2, min=1e-8))

    if state_id == 0:  # 2p_z
        u = 11.5
        xx, yy, zz, rr = x * u, y * u, z * u, r * u
        val = 0.68 * zz * torch.exp(-0.5 * rr)
        return torch.complex(val, torch.zeros_like(val))
    elif state_id == 1:  # 3d_z^2
        u = 22.0
        zz, rr = z * u, r * u
        val = 0.068 * (3.0 * zz * zz - rr * rr) * torch.exp(-rr / 3.0)
        return torch.complex(val, torch.zeros_like(val))
    elif state_id == 2:  # 3d, m=+1
        u = 22.0
        xx, yy, zz, rr = x * u, y * u, z * u, r * u
        env = 0.125 * zz * torch.exp(-rr / 3.0)
        return torch.complex(env * xx, env * yy)
    elif state_id == 3:  # 4f_z^3
        u = 33.0
        zz, rr = z * u, r * u
        val = 0.0085 * zz * (5.0 * zz * zz - 3.0 * rr * rr) * torch.exp(-0.25 * rr)
        return torch.complex(val, torch.zeros_like(val))
    elif state_id == 4:  # 4f, m=+2
        u = 33.0
        xx, yy, zz, rr = x * u, y * u, z * u, r * u
        env = 0.022 * zz * torch.exp(-0.25 * rr)
        re = env * (xx * xx - yy * yy)
        im = env * (2.0 * xx * yy)
        return torch.complex(re, im)
    elif state_id == 5:  # 5g, m=+2
        u = 44.0
        xx, yy, zz, rr = x * u, y * u, z * u, r * u
        env = 0.00145 * (7.0 * zz * zz - rr * rr) * torch.exp(-0.20 * rr)
        re = env * (xx * xx - yy * yy)
        im = env * (2.0 * xx * yy)
        return torch.complex(re, im)
    else:  # 5g, m=-1
        u = 44.0
        xx, yy, zz, rr = x * u, y * u, z * u, r * u
        env = 0.0022 * zz * (7.0 * zz * zz - 3.0 * rr * rr) * torch.exp(-0.20 * rr)
        return torch.complex(env * xx, -env * yy)


def bohr_energy(n: int) -> float:
    return -0.5 / float(n * n)


def eval_superposition(s1: int, s2: int, n1: int, n2: int, mix: float, p: torch.Tensor, sim_t: float) -> torch.Tensor:
    psi1 = eval_orbital(s1, p)
    if mix <= 1e-5:
        e1 = bohr_energy(n1)
        ph1 = -e1 * sim_t * 14.0
        return psi1 * complex(math.cos(ph1), math.sin(ph1))
    psi2 = eval_orbital(s2, p)
    ph1 = -bohr_energy(n1) * sim_t * 18.0
    ph2 = -bohr_energy(n2) * sim_t * 18.0
    c1 = math.sqrt(1.0 - mix) * complex(math.cos(ph1), math.sin(ph1))
    c2 = math.sqrt(mix) * complex(math.cos(ph2), math.sin(ph2))
    return c1 * psi1 + c2 * psi2


def camera_basis(cam_pos: torch.Tensor, target: torch.Tensor):
    fwd = normalize_vec(target - cam_pos)
    up_w = torch.tensor([0.0, 0.0, 1.0], dtype=cam_pos.dtype, device=cam_pos.device)
    right = normalize_vec(torch.cross(fwd, up_w, dim=-1))
    up = normalize_vec(torch.cross(right, fwd, dim=-1))
    return fwd, right, up


@torch.no_grad()
def raymarch_orbital_gpu(cam_pos: torch.Tensor, width: int, height: int,
                        s1: int, s2: int, n1: int, n2: int, mix: float, sim_t: float,
                        fov_deg: float = 38.0, steps: int = 88, chunk_rows: int = 128,
                        out_size: tuple[int, int] | None = None,
                        density_gain: float = 1.45) -> torch.Tensor:
    """Returns HDR float32 tensor [out_h, out_w, 3] on DEVICE."""
    target = torch.zeros(3, dtype=torch.float32, device=DEVICE)
    fwd, right, up = camera_basis(cam_pos, target)
    aspect = width / float(height)
    half_h = math.tan(math.radians(fov_deg) * 0.5)
    half_w = half_h * aspect
    xs = torch.linspace(-1.0, 1.0, width, device=DEVICE)
    r_bound = 1.50
    r_bound2 = r_bound * r_bound

    hdr_full = torch.empty((height * width, 3), dtype=torch.float32, device=DEVICE)

    for y0 in range(0, height, chunk_rows):
        y1 = min(y0 + chunk_rows, height)
        ys = torch.linspace(1.0, -1.0, height, device=DEVICE)[y0:y1]
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        dirs = normalize_vec(
            fwd.view(1, 1, 3)
            + (xx * half_w).unsqueeze(-1) * right.view(1, 1, 3)
            + (yy * half_h).unsqueeze(-1) * up.view(1, 1, 3)
        ).reshape(-1, 3)
        ro = cam_pos.view(1, 3).expand_as(dirs)

        # Ray-sphere intersection against bounding sphere r_bound
        b = torch.sum(ro * dirs, dim=-1)
        c = torch.sum(ro * ro, dim=-1) - r_bound2
        disc = b * b - c
        hit = disc > 0.0
        col = torch.zeros((dirs.shape[0], 3), dtype=torch.float32, device=DEVICE)

        # Deep quantum observatory backdrop with subtle radial halo
        r_bg = torch.clamp(torch.linalg.norm(dirs - fwd.view(1, 3), dim=-1), 0.0, 1.5)
        col[:, 0] = 0.012 + 0.018 * torch.exp(-r_bg * 2.4)
        col[:, 1] = 0.018 + 0.026 * torch.exp(-r_bg * 2.1)
        col[:, 2] = 0.036 + 0.052 * torch.exp(-r_bg * 1.9)

        if torch.any(hit):
            hi = torch.nonzero(hit, as_tuple=False).squeeze(-1)
            sqrt_d = torch.sqrt(torch.clamp(disc[hi], min=0.0))
            t_near = torch.clamp(-b[hi] - sqrt_d, min=0.0)
            t_far = torch.clamp(-b[hi] + sqrt_d, min=0.0)
            dt = (t_far - t_near) / float(steps)

            ro_h = ro[hi]
            rd_h = dirs[hi]
            accum = torch.zeros((hi.shape[0], 3), dtype=torch.float32, device=DEVICE)
            trans = torch.ones((hi.shape[0],), dtype=torch.float32, device=DEVICE)

            # Faint Bohr equatorial ring glow at r=0.92, z=0
            for i in range(steps):
                t_val = t_near + (i + 0.5) * dt
                pos = ro_h + t_val.unsqueeze(-1) * rd_h
                psi = eval_superposition(s1, s2, n1, n2, mix, pos, sim_t)
                prob = psi.real * psi.real + psi.imag * psi.imag
                # High-contrast probability density so lobes & nodal planes sculpt cleanly in dark space
                dens = torch.pow(torch.clamp(prob, min=0.0), 1.32) * density_gain
                ph = torch.atan2(psi.imag, psi.real)
                em_col = phase_to_rgb(ph)

                # Core golden nucleus dot at origin + crisp faint Bohr reference ring
                r2_p = torch.sum(pos * pos, dim=-1)
                nuc = 5.5 * torch.exp(-r2_p / 0.0014)
                ring_d = torch.abs(torch.sqrt(torch.clamp(pos[:, 0] ** 2 + pos[:, 1] ** 2, min=1e-8)) - 0.92)
                bohr_ring = 0.34 * torch.exp(-(ring_d ** 2) / 0.00018 - (pos[:, 2] ** 2) / 0.00014)

                step_em = (em_col * (dens * 1.18).unsqueeze(-1)
                           + nuc.unsqueeze(-1) * torch.tensor([1.0, 0.88, 0.62], device=DEVICE)
                           + bohr_ring.unsqueeze(-1) * torch.tensor([0.48, 0.72, 1.0], device=DEVICE))
                alpha = 1.0 - torch.exp(-torch.clamp(dens * 0.85 + nuc * 0.45 + bohr_ring * 0.25, max=4.5) * dt)
                accum = accum + (trans * dt * 1.8).unsqueeze(-1) * step_em
                trans = trans * (1.0 - alpha)

            col[hi] = col[hi] * trans.unsqueeze(-1) + accum

        hdr_full[y0 * width: y1 * width] = col

    assert torch.isfinite(hdr_full).all(), "Non-finite pixel in volumetric orbital raymarcher!"
    hdr_img = hdr_full.reshape(height, width, 3)
    if out_size is not None and (out_size[0] != width or out_size[1] != height):
        ow, oh = out_size
        hdr_img = F.interpolate(
            hdr_img.permute(2, 0, 1).unsqueeze(0), size=(oh, ow), mode="bicubic", align_corners=False
        ).squeeze(0).permute(1, 2, 0).clamp(min=0.0)
    return hdr_img


# ─────────────────────────────────────────────────────────────────────────────
# EXACT 2D SPLIT-STEP FOURIER DOUBLE-SLIT SCHRÖDINGER SOLVER (CUDA 512x512)
# ─────────────────────────────────────────────────────────────────────────────

def build_double_slit_sim(res: int = 512):
    L = 20.0
    xs = torch.linspace(-L * 0.5, L * 0.5, res, device=DEVICE)
    yy, xx = torch.meshgrid(xs, xs, indexing="ij")
    dx = L / float(res)
    k = 2.0 * math.pi * torch.fft.fftfreq(res, d=dx, device=DEVICE)
    ky, kx = torch.meshgrid(k, k, indexing="ij")
    k2 = kx * kx + ky * ky

    # Barrier wall at x = -1.2 with two crisp slits at y = ±1.45
    wall_x = torch.abs(xx - (-1.2)) < 0.28
    slit_1 = torch.abs(yy - 1.45) < 0.52
    slit_2 = torch.abs(yy + 1.45) < 0.52
    barrier = (wall_x & (~(slit_1 | slit_2))).float()
    V = barrier * 32.0

    # Smooth absorbing sponge near box edges to prevent wraparound artifacts
    edge_x = torch.clamp((torch.abs(xx) - 8.2) / 1.8, 0.0, 1.0) ** 2
    edge_y = torch.clamp((torch.abs(yy) - 8.2) / 1.8, 0.0, 1.0) ** 2
    sponge = torch.exp(-0.35 * (edge_x + edge_y))

    # Initial Gaussian wavepacket launching right toward the two slits
    x0, y0, sig_x, sig_y, k0 = -5.6, 0.0, 1.15, 2.35, 5.2
    env = torch.exp(-((xx - x0) ** 2) / (2.0 * sig_x ** 2) - ((yy - y0) ** 2) / (2.0 * sig_y ** 2))
    psi = torch.complex(env * torch.cos(k0 * xx), env * torch.sin(k0 * xx))
    psi = psi / torch.sqrt(torch.sum(psi.real ** 2 + psi.imag ** 2) * dx * dx + 1e-12)

    dt = 0.015
    exp_k = torch.exp(-1j * (0.5 * k2) * dt)
    exp_v_half = torch.exp(-1j * V * (0.5 * dt))
    return psi, exp_k, exp_v_half, sponge, barrier


@torch.no_grad()
def ssfm_2d_step(psi: torch.Tensor, exp_k: torch.Tensor, exp_v_half: torch.Tensor, sponge: torch.Tensor, substeps: int = 3):
    for _ in range(substeps):
        psi = psi * exp_v_half
        psi_k = torch.fft.fft2(psi)
        psi_k = psi_k * exp_k
        psi = torch.fft.ifft2(psi_k)
        psi = psi * exp_v_half * sponge
    return psi


def render_2d_psi_hdr(psi: torch.Tensor, barrier: torch.Tensor, out_size=(3840, 2160)) -> torch.Tensor:
    prob = psi.real * psi.real + psi.imag * psi.imag
    # Auto-expose to peak quantile so fringes stay vividly luminous after sponge damping
    p_ref = torch.clamp(torch.quantile(prob.flatten()[::16], 0.994), min=1e-6)
    lum = torch.pow(torch.clamp(prob / (p_ref * 1.10), 0.0, 2.0), 0.52)
    ph = torch.atan2(psi.imag, psi.real)
    rgb = phase_to_rgb(ph) * (lum * 1.55).unsqueeze(-1)
    # Deep indigo background
    bg = torch.tensor([0.010, 0.014, 0.028], device=DEVICE)
    hdr = bg + rgb
    # Crisp glowing gold-slate double-slit barrier overlay
    b_mask = barrier.unsqueeze(-1)
    b_col = torch.tensor([0.92, 0.72, 0.36], device=DEVICE)
    hdr = hdr * (1.0 - 0.85 * b_mask) + b_col * (0.95 * b_mask)
    assert torch.isfinite(hdr).all(), "Non-finite pixel in 2D SSFM render!"
    ow, oh = out_size
    # Upscale squarely fitted inside 16:9 letterbox/crop (use central 16:9 crop so slits fill cleanly!)
    h, w, _ = hdr.shape
    crop_h = int(w * 9 / 16)
    y0 = (h - crop_h) // 2
    hdr_crop = hdr[y0:y0 + crop_h, :, :]
    up = F.interpolate(hdr_crop.permute(2, 0, 1).unsqueeze(0), size=(oh, ow), mode="bicubic", align_corners=False)
    return up.squeeze(0).permute(1, 2, 0).clamp(min=0.0)


# ─────────────────────────────────────────────────────────────────────────────
# EXP 2: FEYNMAN-FNO1d Quantum Spectral Neural Propagator
# ─────────────────────────────────────────────────────────────────────────────

class SpectralConv1d(nn.Module):
    def __init__(self, in_c: int, out_c: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_c * out_c)
        self.w_re = nn.Parameter(scale * torch.randn(in_c, out_c, modes))
        self.w_im = nn.Parameter(scale * torch.randn(in_c, out_c, modes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, n = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(b, self.w_re.shape[1], x_ft.shape[-1], dtype=torch.cfloat, device=x.device)
        m = min(self.modes, x_ft.shape[-1])
        w = torch.complex(self.w_re[:, :, :m], self.w_im[:, :, :m])
        out_ft[:, :, :m] = torch.einsum("bim,iom->bom", x_ft[:, :, :m], w)
        return torch.fft.irfft(out_ft, n=n, dim=-1)


class FeynmanFNO1d(nn.Module):
    def __init__(self, modes: int = 32, width: int = 96, depth: int = 4):
        super().__init__()
        self.lift = nn.Conv1d(4, width, 1)  # [Re(psi0), Im(psi0), V(x), x_coord]
        self.convs = nn.ModuleList([SpectralConv1d(width, width, modes) for _ in range(depth)])
        self.ws = nn.ModuleList([nn.Conv1d(width, width, 1) for _ in range(depth)])
        self.proj = nn.Sequential(
            nn.Conv1d(width, 64, 1),
            nn.GELU(),
            nn.Conv1d(64, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for conv, w in zip(self.convs, self.ws):
            h = F.gelu(conv(h) + w(h))
        return self.proj(h)


@torch.no_grad()
def generate_1d_quantum_dataset(n_samples: int = 6000, grid: int = 256, substeps: int = 64, total_t: float = 1.6):
    L = 20.0
    x = torch.linspace(-L * 0.5, L * 0.5, grid, device=DEVICE)
    dx = L / float(grid)
    k = 2.0 * math.pi * torch.fft.fftfreq(grid, d=dx, device=DEVICE)
    dt = total_t / float(substeps)
    exp_k = torch.exp(-1j * (0.5 * k * k) * dt).view(1, grid)

    torch.manual_seed(2026)
    # Random Gaussian barrier + optional gentle double-well/harmonic curvature
    b_pos = torch.empty((n_samples, 1), device=DEVICE).uniform_(-0.6, 1.4)
    b_h = torch.empty((n_samples, 1), device=DEVICE).uniform_(2.0, 14.0)
    b_w = torch.empty((n_samples, 1), device=DEVICE).uniform_(0.35, 0.95)
    harm = torch.empty((n_samples, 1), device=DEVICE).uniform_(0.0, 0.08)
    xx = x.view(1, grid)
    V = b_h * torch.exp(-((xx - b_pos) ** 2) / (2.0 * b_w ** 2)) + harm * (xx ** 2)

    # Random initial Gaussian wavepacket launching from left
    x0 = torch.empty((n_samples, 1), device=DEVICE).uniform_(-5.2, -2.5)
    sig = torch.empty((n_samples, 1), device=DEVICE).uniform_(0.75, 1.35)
    k0 = torch.empty((n_samples, 1), device=DEVICE).uniform_(2.0, 5.0)
    env = torch.exp(-((xx - x0) ** 2) / (2.0 * sig ** 2))
    psi0 = torch.complex(env * torch.cos(k0 * xx), env * torch.sin(k0 * xx))
    norm0 = torch.sqrt(torch.sum(psi0.real ** 2 + psi0.imag ** 2, dim=-1, keepdim=True) * dx + 1e-12)
    psi0 = psi0 / norm0

    exp_v_half = torch.exp(-1j * V * (0.5 * dt))

    def propagate_batch(p_in: torch.Tensor, evh: torch.Tensor) -> torch.Tensor:
        p = p_in
        for _ in range(substeps):
            p = p * evh
            pk = torch.fft.fft(p, dim=-1) * exp_k
            p = torch.fft.ifft(pk, dim=-1)
            p = p * evh
        return p

    psi_t = torch.empty_like(psi0)
    bs = 1000
    for i in range(0, n_samples, bs):
        psi_t[i:i + bs] = propagate_batch(psi0[i:i + bs], exp_v_half[i:i + bs])

    assert torch.isfinite(psi_t.real).all() and torch.isfinite(psi_t.imag).all(), "Non-finite 1D SSFM!"
    return x, dx, V, psi0, psi_t, exp_v_half, propagate_batch


def run_fno1d_experiment() -> dict:
    print("[feynman] === EXP 2: FEYNMAN-FNO1d Quantum Spectral Neural Propagator ===", flush=True)
    n_total, n_train = 6000, 5000
    t0 = time.perf_counter()
    x, dx, V, psi0, psi_t, exp_v_half, propagate_batch = generate_1d_quantum_dataset(n_total)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    print(f"[feynman] Generated {n_total:,} exact 64-step SSFM trajectories in {gen_s:.2f}s", flush=True)

    # Assemble input channels [Re(psi0), Im(psi0), V/10, x/10]
    x_norm = (x / 10.0).view(1, 1, -1).expand(n_total, 1, -1)
    inp = torch.cat([
        psi0.real.unsqueeze(1),
        psi0.imag.unsqueeze(1),
        (V / 10.0).unsqueeze(1),
        x_norm,
    ], dim=1)
    tgt = torch.stack([psi_t.real, psi_t.imag], dim=1)

    x_tr, x_te = inp[:n_train], inp[n_train:]
    y_tr, y_te = tgt[:n_train], tgt[n_train:]

    model = FeynmanFNO1d(modes=32, width=96, depth=4).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-5)
    n_steps = 900
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=8e-5)
    batch = 128
    losses = []

    t_tr0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n_train, (batch,), device=DEVICE)
        pred = model(x_tr[idx])
        target = y_tr[idx]
        mse = F.mse_loss(pred, target)

        # Quantum inner product <pred|target> * dx
        pr, pi = pred[:, 0], pred[:, 1]
        tr, ti = target[:, 0], target[:, 1]
        ov_re = torch.sum(pr * tr + pi * ti, dim=-1) * dx
        ov_im = torch.sum(pr * ti - pi * tr, dim=-1) * dx
        n_pred = torch.sum(pr * pr + pi * pi, dim=-1) * dx
        fid = (ov_re * ov_re + ov_im * ov_im) / torch.clamp(n_pred, min=1e-6)
        unitarity = (n_pred - 1.0) ** 2

        loss = mse + 0.35 * torch.mean(1.0 - torch.clamp(fid, 0.0, 1.0)) + 0.12 * torch.mean(unitarity)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 225 == 0 or step == 1:
            print(f"[feynman]   FNO1d step {step:4d}/{n_steps} | loss={loss.item():.5f} | fid={fid.mean().item()*100:.2f}%", flush=True)
    train_s = time.perf_counter() - t_tr0

    # Benchmark 64-step exact SSFM vs 1-shot FEYNMAN-FNO1d on 1,000 held-out unseen potentials
    model.eval()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_ss0 = time.perf_counter()
    _ = propagate_batch(psi0[n_train:], exp_v_half[n_train:])
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ssfm_ms = (time.perf_counter() - t_ss0) * 1000.0

    with torch.no_grad():
        _ = model(x_te)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_f0 = time.perf_counter()
        pred_te = model(x_te)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        fno_ms = (time.perf_counter() - t_f0) * 1000.0

    pr, pi = pred_te[:, 0], pred_te[:, 1]
    tr, ti = y_te[:, 0], y_te[:, 1]
    n_pred = torch.sum(pr * pr + pi * pi, dim=-1) * dx
    unit_err = torch.abs(n_pred - 1.0).mean().item()
    ov_re = torch.sum(pr * tr + pi * ti, dim=-1) * dx
    ov_im = torch.sum(pr * ti - pi * tr, dim=-1) * dx
    fidelities = (ov_re * ov_re + ov_im * ov_im) / torch.clamp(n_pred, min=1e-6)
    mean_fid = fidelities.mean().item() * 100.0
    rel_l2 = (torch.linalg.norm(pred_te - y_te, dim=(1, 2)) / torch.clamp(torch.linalg.norm(y_te, dim=(1, 2)), min=1e-6)).mean().item()

    right_mask = (x > 0.0).float()
    t_true = torch.sum((tr * tr + ti * ti) * right_mask, dim=-1) * dx
    t_pred = torch.sum((pr * pr + pi * pi) * right_mask, dim=-1) * dx
    trans_mae = torch.abs(t_pred - t_true).mean().item()
    speedup = ssfm_ms / max(fno_ms, 1e-4)

    torch.save({"state_dict": model.state_dict(), "modes": 32, "width": 96, "depth": 4}, OUT_DIR / "feynman_fno1d.pt")
    np.savez_compressed(
        OUT_DIR / "feynman_eval_data.npz",
        train_losses=np.array(losses, dtype=np.float32),
        x_grid=x.cpu().numpy().astype(np.float32),
        fidelities=fidelities.cpu().numpy().astype(np.float32),
        V_ex=V[n_train:n_train + 3].cpu().numpy().astype(np.float32),
        psi0_prob_ex=(psi0[n_train:n_train + 3].real ** 2 + psi0[n_train:n_train + 3].imag ** 2).cpu().numpy().astype(np.float32),
        prob_true_ex=(tr[:3] ** 2 + ti[:3] ** 2).cpu().numpy().astype(np.float32),
        prob_pred_ex=(pr[:3] ** 2 + pi[:3] ** 2).cpu().numpy().astype(np.float32),
    )

    info = {
        "params": int(n_params),
        "train_samples": int(n_train),
        "test_samples": int(n_total - n_train),
        "steps": int(n_steps),
        "dataset_gen_s": round(gen_s, 2),
        "train_s": round(train_s, 2),
        "final_loss": round(losses[-1], 6),
        "fidelity_pct": round(mean_fid, 3),
        "unitarity_err": round(unit_err, 5),
        "rel_l2": round(rel_l2, 5),
        "transmission_mae": round(trans_mae, 5),
        "ssfm_ms": round(ssfm_ms, 2),
        "fno_ms": round(fno_ms, 3),
        "speedup_x": round(speedup, 1),
    }
    print(f"[feynman] FNO1d done! fid={mean_fid:.2f}% relL2={rel_l2:.4f} unit_err={unit_err:.4f} trans_mae={trans_mae:.4f} | SSFM={ssfm_ms:.1f}ms vs FNO={fno_ms:.2f}ms ({speedup:.1f}x)", flush=True)
    return info


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO & OVERLAY HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_rydberg_score_wav(path: Path, duration_s: float = 16.0, sr: int = 48000):
    """48kHz stereo glass-harp & deep cello tuned to hydrogen Balmer/Rydberg ratios."""
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    # Hydrogen Balmer ratios scaled to concert A=220 Hz base: 1 - 4/n^2
    # Cello pedal drone + shimmering glass-harp overtones
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    phases = [
        (0.0, 5.6, [55.0, 110.0, 165.0, 220.0 * (1.0 - 4.0 / 9.0) * 1.5]),
        (5.2, 10.8, [65.41, 130.81, 196.0, 261.63, 392.0]),
        (10.4, 16.0, [49.0, 98.0, 146.83, 220.0, 329.63]),
    ]
    for t0, t1, fs in phases:
        env = (np.clip((t - t0) / 0.8, 0.0, 1.0) * np.clip((t1 - t) / 1.1, 0.0, 1.0)) ** 1.3
        for idx, f in enumerate(fs):
            amp = 0.14 / (1.0 + 0.35 * idx)
            det = 0.0018 * (idx % 3 - 1)
            left += amp * env * (np.sin(2 * np.pi * f * (1 - det) * t) + 0.25 * np.sin(4 * np.pi * f * t))
            right += amp * env * (np.sin(2 * np.pi * f * (1 + det) * t + 0.25) + 0.25 * np.sin(4 * np.pi * f * t + 0.15))

    # Crystalline Rydberg bell notes (1/4 - 1/n^2)
    bell_f0 = 1320.0
    for k, n_lvl in enumerate([3, 4, 5, 6, 4, 3, 5, 7, 4, 6, 5, 8]):
        freq = bell_f0 * (0.25 - 1.0 / (n_lvl * n_lvl)) * 3.0
        tb = k * 1.25 + 0.3
        dt_b = np.maximum(t - tb, 0.0)
        eb = np.where(t >= tb, np.exp(-dt_b * 2.1) * (1.0 - np.exp(-dt_b * 60.0)), 0.0)
        tone = 0.08 * eb * (np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 2.002 * freq * t))
        pan = 0.3 + 0.4 * ((k % 2) * 1.0)
        left += tone * (1.0 - pan * 0.5)
        right += tone * (0.5 + pan * 0.5)

    for delay_ms, decay in [(181, 0.32), (317, 0.22), (509, 0.15)]:
        d = int(sr * delay_ms / 1000.0)
        left[d:] += decay * right[:-d]
        right[d:] += decay * left[:-d]

    me = np.clip(t / 1.0, 0.0, 1.0) * np.clip((duration_s - t) / 1.5, 0.0, 1.0)
    left = np.tanh(left * me * 0.85)
    right = np.tanh(right * me * 0.85)
    pcm = np.stack([np.clip(left * 30000, -32767, 32767), np.clip(right * 30000, -32767, 32767)], axis=1).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def stamp_4k_overlay_fast(frame_u8: np.ndarray, act_text: str, title_text: str, sub_text: str, frame_idx: int) -> None:
    f_kicker = load_font(26, bold=True)
    f_title = load_font(42, bold=True)
    f_sub = load_font(23, bold=False)

    bx0, by0, bx1, by1 = 42, 38, 1340, 210
    patch = Image.fromarray(frame_u8[by0:by1, bx0:bx1].copy(), mode="RGB")
    draw = ImageDraw.Draw(patch, "RGBA")
    draw.rounded_rectangle([10, 8, 1278, 160], radius=16, fill=(6, 10, 20, 158), outline=(104, 212, 255, 145), width=2)
    draw.text((38, 24), f"PROJECT FEYNMAN  ·  {act_text}", fill=(124, 224, 255, 245), font=f_kicker)
    draw.text((38, 62), title_text, fill=(246, 248, 255, 248), font=f_title)
    draw.text((38, 114), sub_text, fill=(184, 202, 228, 232), font=f_sub)
    frame_u8[by0:by1, bx0:bx1] = np.asarray(patch, dtype=np.uint8)

    tx0, ty0, tx1, ty1 = 3240, 2080, 3824, 2146
    tp = Image.fromarray(frame_u8[ty0:ty1, tx0:tx1].copy(), mode="RGB")
    td = ImageDraw.Draw(tp, "RGBA")
    td.text((16, 18), f"CUDA Ψ(r,t)  ·  t = {frame_idx/30.0:05.2f} s  ·  ħ=m=1", fill=(208, 224, 246, 208), font=f_sub)
    frame_u8[ty0:ty1, tx0:tx1] = np.asarray(tp, dtype=np.uint8)


def main():
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[feynman] Starting PROJECT FEYNMAN on {gpu_name} ({DEVICE})", flush=True)
    is_fast = any(k in gpu_name.upper() for k in ("A100", "L4", "H100", "V100"))
    anim_w, anim_h = (1280, 720) if is_fast else (960, 540)

    # Pre-flight 5-ray & 5-sample sanity check
    p_san = torch.tensor([[0.1, 0.2, 0.3], [-0.4, 0.1, 0.2], [0.0, 0.0, 0.0], [0.3, -0.3, -0.2], [0.2, 0.5, -0.1]], device=DEVICE)
    for sid in range(7):
        v = eval_orbital(sid, p_san)
        assert torch.isfinite(v.real).all() and torch.isfinite(v.imag).all(), f"Non-finite orbital {sid}"
    psi_s, ek_s, evh_s, sp_s, bar_s = build_double_slit_sim(128)
    psi_s = ssfm_2d_step(psi_s, ek_s, evh_s, sp_s, substeps=2)
    assert torch.isfinite(psi_s.real).all(), "Non-finite 2D SSFM sanity!"
    print("[feynman] Pre-flight sanity checks PASSED.", flush=True)

    # ── EXP 1A: NATIVE 4K 2×2 VOLUMETRIC POSTER STILL (8,294,400 exact rays!) ──
    print("[feynman] Rendering native 3840x2160 2x2 orbital gallery poster (8.29M rays)...", flush=True)
    t_still = time.perf_counter()
    cam_p = torch.tensor([2.95, 1.75, 0.95], dtype=torch.float32, device=DEVICE)
    quad_specs = [
        (0, 0, "|3d_z²>  (n=3, l=2, m=0)", "E3 = -1.51 eV  ·  Conical nodal surfaces", 1, 1, 3, 3, 0.0, 0.2),
        (1, 0, "|4f_z³>  (n=4, l=3, m=0)", "E4 = -0.85 eV  ·  Triple nodal rings", 3, 3, 4, 4, 0.0, 0.3),
        (0, 1, "|4f, m=+2>  Complex Vortex", "L_z = +2h  ·  Azimuthal phase winding", 4, 4, 4, 4, 0.0, 0.5),
        (1, 1, "|3d_z²> + |4f, m=+2>  Superposition", "Quantum beat interference · ΔE = 0.66 eV", 1, 4, 3, 4, 0.5, 0.9),
    ]
    poster = Image.new("RGB", (3840, 2160), (6, 9, 18))
    f_qt = load_font(36, bold=True)
    f_qs = load_font(22, bold=False)
    for qx, qy, title, sub, s1, s2, n1, n2, mix, st in quad_specs:
        hdr = raymarch_orbital_gpu(cam_p, 1920, 1080, s1, s2, n1, n2, mix, st, fov_deg=38.0, steps=96, chunk_rows=128)
        tile = Image.fromarray(tonemap_aces_u8(hdr), mode="RGB")
        td = ImageDraw.Draw(tile, "RGBA")
        td.rounded_rectangle([28, 24, 790, 118], radius=14, fill=(6, 10, 20, 165), outline=(112, 214, 255, 130), width=2)
        td.text((52, 36), title, fill=(246, 248, 255, 250), font=f_qt)
        td.text((52, 82), sub, fill=(142, 212, 252, 232), font=f_qs)
        poster.paste(tile, (qx * 1920, qy * 1080))
    pd = ImageDraw.Draw(poster)
    pd.line([(1920, 0), (1920, 2160)], fill=(120, 180, 240), width=3)
    pd.line([(0, 1080), (3840, 1080)], fill=(120, 180, 240), width=3)
    still_path = OUT_DIR / "feynman_orbitals_still_4k.png"
    poster.save(still_path, "PNG")
    still_s = time.perf_counter() - t_still
    print(f"[feynman] Saved {still_path.name} ({still_path.stat().st_size:,} B) in {still_s:.1f}s", flush=True)

    # ── EXP 2: FEYNMAN-FNO1d ──
    fno_info = run_fno1d_experiment()

    # ── EXP 1B: 3-ACT 4K UHD QUANTUM SYMPHONY (480 frames @ 30fps = 16.0s) ──
    wav_path = OUT_DIR / "feynman_rydberg_score.wav"
    synthesize_rydberg_score_wav(wav_path, duration_s=16.0, sr=48000)
    print(f"[feynman] Saved {wav_path.name} ({wav_path.stat().st_size:,} B)", flush=True)

    mp4_path = OUT_DIR / "feynman_quantum_4k.mp4"
    ff_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "3840x2160", "-r", "30",
        "-i", "pipe:0",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert ff_proc.stdin is not None

    # Initialize 512x512 2D SSFM Double-Slit for Act III
    psi2d, exp_k2d, exp_v2d, sponge2d, bar2d = build_double_slit_sim(512)

    total_frames = 480
    contact_indices = [0, 90, 185, 275, 365, 475]
    contact_tiles = []
    t_anim = time.perf_counter()
    print(f"[feynman] Rendering {total_frames} frames @ {anim_w}x{anim_h} -> GPU bicubic 3840x2160 -> ffmpeg pipe...", flush=True)

    try:
        for f in range(total_frames):
            if f < 160:
                u = f / 160.0
                ang = u * 2.1 - 0.5
                cam = torch.tensor([3.10 * math.cos(ang), 3.10 * math.sin(ang), 0.92 + 0.38 * math.sin(u * math.pi)], device=DEVICE)
                hdr = raymarch_orbital_gpu(cam, anim_w, anim_h, 1, 3, 3, 4, 0.45, f * 0.14, steps=80, chunk_rows=135, out_size=(3840, 2160))
                act_lbl = "ACT I  ·  COHERENT DIPOLE BREATHING"
                ttl_lbl = "|3d_z²> + |4f_z³>  SUPERPOSITION"
                sub_lbl = "Exact hydrogenic eigenstates · Bohr phase beat ΔE = 0.661 eV"
            elif f < 320:
                u = (f - 160) / 160.0
                ang = 1.6 + u * 2.3
                cam = torch.tensor([3.05 * math.cos(ang), 3.05 * math.sin(ang), 1.05 + 0.42 * math.cos(u * math.pi)], device=DEVICE)
                hdr = raymarch_orbital_gpu(cam, anim_w, anim_h, 4, 6, 4, 5, 0.42, (f - 160) * 0.16, steps=80, chunk_rows=135, out_size=(3840, 2160))
                act_lbl = "ACT II  ·  3D ANGULAR MOMENTUM VORTEX"
                ttl_lbl = "|4f, m=+2> + |5g, m=-1>  PHASE WINDING"
                sub_lbl = "Complex probability amplitude · HSV arg(Ψ) phase wheel · L_z currents"
            else:
                # Step 2D Double-Slit wavepacket forward on CUDA
                psi2d = ssfm_2d_step(psi2d, exp_k2d, exp_v2d, sponge2d, substeps=3)
                hdr = render_2d_psi_hdr(psi2d, bar2d, out_size=(3840, 2160))
                act_lbl = "ACT III  ·  2D SPLIT-STEP FOURIER"
                ttl_lbl = "DOUBLE-SLIT QUANTUM INTERFERENCE"
                sub_lbl = "512×512 CUDA SSFM · Tunneling & Young fringes · Phase-coded |Ψ|²"

            frame_u8 = tonemap_aces_u8(hdr)
            stamp_4k_overlay_fast(frame_u8, act_lbl, ttl_lbl, sub_lbl, f)
            ff_proc.stdin.write(frame_u8.tobytes())

            if f in contact_indices:
                tile = Image.fromarray(frame_u8, mode="RGB").resize((960, 540), resample=Image.Resampling.LANCZOS)
                td = ImageDraw.Draw(tile, "RGBA")
                td.rectangle([0, 0, 240, 38], fill=(8, 12, 22, 215))
                td.text((12, 8), f"F{f:03d}  t={f/30.0:.2f}s", fill=(124, 224, 255), font=load_font(20, bold=True))
                contact_tiles.append(tile)
            if (f + 1) % 30 == 0 or f == 0:
                el = time.perf_counter() - t_anim
                eta = (el / (f + 1)) * (total_frames - f - 1)
                print(f"[feynman]   frame {f+1:3d}/{total_frames} | elapsed={el:.1f}s | ETA={eta:.1f}s", flush=True)

        ff_proc.stdin.close()
        stderr_data = ff_proc.stderr.read().decode("utf-8", errors="replace") if ff_proc.stderr else ""
        rc = ff_proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rc={rc}: {stderr_data[-1000:]}")
    except Exception:
        if ff_proc.poll() is None:
            ff_proc.kill()
        raise

    print(f"[feynman] Saved {mp4_path.name} ({mp4_path.stat().st_size:,} B)", flush=True)

    sheet = Image.new("RGB", (960 * 3, 540 * 2), (6, 8, 16))
    for idx, tile in enumerate(contact_tiles):
        ri, ci = divmod(idx, 3)
        sheet.paste(tile, (ci * 960, ri * 540))
    sheet_path = OUT_DIR / "feynman_4k_contact_sheet.png"
    sheet.save(sheet_path, "PNG")
    print(f"[feynman] Saved {sheet_path.name} ({sheet_path.stat().st_size:,} B)", flush=True)

    total_s = time.perf_counter() - t_start
    summary = {
        "project": "PROJECT FEYNMAN",
        "gpu_name": gpu_name,
        "native_anim_resolution": f"{anim_w}x{anim_h}",
        "film_resolution": "3840x2160 @ 30fps (16.0s, 480 frames)",
        "still_resolution": "3840x2160 (2x2 gallery, 8,294,400 rays)",
        "still_render_s": round(still_s, 2),
        "anim_render_s": round(time.perf_counter() - t_anim, 2),
        "total_wall_s": round(total_s, 2),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "still_bytes": int(still_path.stat().st_size),
        "fno1d": fno_info,
    }
    (OUT_DIR / "feynman_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[feynman] ALL DONE in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
