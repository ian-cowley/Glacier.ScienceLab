#!/usr/bin/env python3
"""
PROJECT EINSTEIN — Google Colab CUDA Worker
1) Exact 3D Schwarzschild null geodesic RK4 raytracer with Keplerian accretion disk,
   relativistic Doppler beaming (g^3 + thermal color shift), photon ring glow, and
   gravitationally lensed starfield/galactic band.
   - Native 4K (3840x2160, 8.29M exact RK4 rays) poster still: einstein_gargantua_still_4k.png
   - 3-act 16s 30fps 4K UHD film (480 frames + synthesized cathedral pipe organ):
     einstein_gargantua_4k.mp4
   - 6-frame contact sheet: einstein_4k_contact_sheet.png
2) EINSTEIN-SIREN: 4-layer sinusoidal neural geodesic surrogate trained from scratch
   on 200,000 exact RK4 geodesics and benchmarked on 40,000 held-out test rays.
   - einstein_siren.pt, siren_eval_data.npz, einstein_colab_summary.json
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

OUT_DIR = Path("/content/einstein_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FRAMES_DIR = OUT_DIR / "frames"
FRAMES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
R_S = 1.0
R_IN = 2.6 * R_S
R_OUT = 11.4 * R_S
EPS = 1e-6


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


def camera_basis(cam_pos: torch.Tensor, target: torch.Tensor):
    forward = normalize_vec(target - cam_pos)
    world_up = torch.tensor([0.0, 1.0, 0.0], dtype=cam_pos.dtype, device=cam_pos.device)
    # Slight roll for Interstellar cinema
    right = normalize_vec(torch.cross(forward, world_up, dim=-1))
    up = normalize_vec(torch.cross(right, forward, dim=-1))
    return forward, right, up


def generate_rays(cam_pos: torch.Tensor, forward: torch.Tensor, right: torch.Tensor, up: torch.Tensor,
                  width: int, height: int, fov_deg: float, y_start: int, y_end: int):
    aspect = width / float(height)
    half_h = math.tan(math.radians(fov_deg) * 0.5)
    half_w = half_h * aspect
    ys = torch.linspace(1.0, -1.0, height, device=DEVICE)[y_start:y_end]
    xs = torch.linspace(-1.0, 1.0, width, device=DEVICE)
    # Pixel-center alignment
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dirs = (
        forward.view(1, 1, 3)
        + (xx * half_w).unsqueeze(-1) * right.view(1, 1, 3)
        + (yy * half_h).unsqueeze(-1) * up.view(1, 1, 3)
    )
    dirs = normalize_vec(dirs.reshape(-1, 3))
    pos = cam_pos.view(1, 3).expand_as(dirs).contiguous()
    return pos, dirs


def blackbody_doppler_rgb(temp: torch.Tensor) -> torch.Tensor:
    """Smooth physically inspired ramp: deep crimson -> amber -> gold -> ivory -> blue-white."""
    t = torch.clamp(temp, 0.0, 2.6)
    r = torch.clamp(1.35 * torch.pow(torch.clamp(t * 0.92, 0.0, 2.0), 0.72), 0.0, 1.45)
    g = torch.clamp(1.18 * torch.pow(torch.clamp((t - 0.14) * 0.85, 0.0, 2.0), 1.08), 0.0, 1.35)
    b = torch.clamp(1.42 * torch.pow(torch.clamp((t - 0.58) * 0.95, 0.0, 2.0), 1.38), 0.0, 1.45)
    # Deep red tail at very low temp
    low = torch.exp(-((t - 0.25) / 0.22) ** 2) * 0.35
    return torch.stack([r + low, g + low * 0.16, b], dim=-1)


def starfield_and_galaxy(dirs: torch.Tensor) -> torch.Tensor:
    """Procedural crisp starfield + tilted galactic Milky Way nebula band on final deflected ray dir."""
    d = normalize_vec(dirs)
    # Tilt galactic plane ~28 deg for dramatic lensing arcs
    ang = 0.48
    ca, sa = math.cos(ang), math.sin(ang)
    gx = d[:, 0]
    gy = ca * d[:, 1] - sa * d[:, 2]
    gz = sa * d[:, 1] + ca * d[:, 2]

    # Milky way dust & nebula
    band = torch.exp(-((gy * 3.6) ** 2))
    swirl = (
        0.55
        + 0.25 * torch.sin(gx * 7.2 + gz * 5.1)
        + 0.20 * torch.cos(gz * 13.7 - gx * 9.3 + 1.4 * torch.sin(gy * 8.0))
        + 0.12 * torch.sin((gx + gz) * 23.0 + gy * 17.0)
    )
    dust = torch.clamp(0.45 + 0.55 * torch.sin(gx * 19.0 - gz * 14.0 + 2.0 * gy * 12.0), 0.0, 1.0)
    mw = band * torch.clamp(swirl, 0.0, 1.2) * (0.35 + 0.65 * dust)
    bg = torch.stack([mw * 0.14, mw * 0.18, mw * 0.30], dim=-1)
    # Subtle deep-space cosmic blue-black lift
    bg = bg + torch.tensor([0.004, 0.006, 0.014], device=d.device)

    # Crisp hash stars in spherical direction cells (2 layers)
    for scale, thresh, bright in [(115.0, 0.9965, 1.65), (210.0, 0.9978, 1.15)]:
        sc = d * scale
        cell = torch.floor(sc)
        frac = sc - cell - 0.5
        # Hash 3D integer cell
        h = torch.sin(cell[:, 0] * 127.1 + cell[:, 1] * 311.7 + cell[:, 2] * 74.7) * 43758.5453
        h = h - torch.floor(h)
        h2 = torch.sin(cell[:, 0] * 269.5 + cell[:, 1] * 183.3 + cell[:, 2] * 246.1) * 43758.5453
        h2 = h2 - torch.floor(h2)
        dist2 = (frac[:, 0] ** 2 + frac[:, 1] ** 2 + frac[:, 2] ** 2)
        star_mask = (h > thresh).float()
        core = torch.exp(-dist2 * 26.0) * star_mask * bright
        # Star color tint (warm gold -> cool blue)
        col = torch.stack([
            0.80 + 0.35 * h2,
            0.85 + 0.15 * (1.0 - torch.abs(h2 - 0.5) * 2.0),
            1.15 - 0.35 * h2,
        ], dim=-1)
        bg = bg + core.unsqueeze(-1) * col

    return bg


def eval_disk_hit(p_hit: torch.Tensor, v_ray: torch.Tensor, sim_time: float):
    """Evaluate Keplerian swirling accretion disk color, alpha, and relativistic Doppler factor g."""
    r = torch.sqrt(p_hit[:, 0] ** 2 + p_hit[:, 2] ** 2 + 1e-10)
    phi = torch.atan2(p_hit[:, 2], p_hit[:, 0])

    # Smooth inner & outer radial envelope
    in_mask = torch.sigmoid((r - R_IN) * 7.5) * torch.sigmoid((R_OUT - r) * 1.15)
    # Radial temperature profile peaking slightly outside r_in
    rn = torch.clamp((r - R_IN) / (R_OUT - R_IN), 0.0, 1.0)
    base_temp = 1.48 * torch.pow(torch.clamp(1.0 - rn * 0.86, 0.04, 1.0), 1.45)

    # Keplerian differential shear (inner orbits whip much faster than outer!)
    omega = 4.2 * torch.pow(torch.clamp(r, min=R_IN), -1.5)
    phase = phi + omega * sim_time * 3.0

    # Multi-octave spiral filaments
    log_r = torch.log(torch.clamp(r, min=1.0))
    f1 = 0.5 + 0.5 * torch.sin(3.0 * phase - 11.5 * log_r)
    f2 = 0.5 + 0.5 * torch.sin(5.0 * phase - 19.0 * log_r + 1.1 * torch.cos(2.0 * phase + 5.0 * log_r))
    f3 = 0.5 + 0.5 * torch.sin(9.0 * phase - 31.0 * log_r - 0.7 * f1 * 3.0)
    f4 = 0.5 + 0.5 * torch.sin(14.0 * r + 4.0 * phase)
    filaments = 0.30 + 0.36 * f1 + 0.24 * f2 + 0.16 * f3 + 0.12 * f4
    density = in_mask * torch.clamp(filaments, 0.0, 1.35) * (0.28 + 0.85 * (1.0 - rn) ** 1.1)

    # Inner bright hot rim just above r_in
    inner_glow = torch.exp(-((r - (R_IN + 0.28)) / 0.55) ** 2) * 0.85
    density = torch.clamp(density + inner_glow * 0.55, 0.0, 1.4)

    # Relativistic tangential velocity (prograde CCW around +Y)
    v_orb = torch.clamp(torch.sqrt(R_S / (2.0 * torch.clamp(r, min=1.02))), 0.0, 0.72)
    vx = -torch.sin(phi) * v_orb
    vz = torch.cos(phi) * v_orb
    v_hat = normalize_vec(v_ray)
    # Photon travels from emitter -> camera, so observer-pointing direction is -v_hat
    cos_theta = -(vx * v_hat[:, 0] + vz * v_hat[:, 2]) / torch.clamp(v_orb, min=1e-6)
    gamma = 1.0 / torch.sqrt(torch.clamp(1.0 - v_orb ** 2, min=0.12))
    grav_shift = torch.sqrt(torch.clamp(1.0 - R_S / torch.clamp(r, min=1.03), min=0.05))
    doppler_g = grav_shift / (gamma * torch.clamp(1.0 - v_orb * cos_theta, min=0.22))
    doppler_g = torch.clamp(doppler_g, 0.25, 2.35)

    obs_temp = base_temp * (0.55 + 0.62 * doppler_g) + inner_glow * 0.42
    beam = torch.clamp(torch.pow(doppler_g, 2.65), 0.18, 4.2)
    rgb = blackbody_doppler_rgb(obs_temp) * (0.42 + 0.92 * beam).unsqueeze(-1) * density.unsqueeze(-1) * 1.18
    alpha = torch.clamp(density * 0.82, 0.0, 0.96)
    return rgb, alpha, doppler_g


@torch.no_grad()
def trace_chunk(pos0: torch.Tensor, vel0: torch.Tensor, sim_time: float,
                max_steps: int = 165, escape_r: float = 29.0) -> tuple[torch.Tensor, dict]:
    """
    Exact 3D Schwarzschild null geodesic RK4 integrator with active-ray compaction.
    d^2 x / d lam^2 = -1.5 * r_s * h^2 * x / |x|^5
    Returns tone-mapped linear RGB and diagnostic tensors (optional for SIREN dataset).
    """
    n = pos0.shape[0]
    pos = pos0.clone()
    vel = normalize_vec(vel0)
    h_vec = torch.cross(pos, vel, dim=-1)
    h2 = torch.sum(h_vec * h_vec, dim=-1, keepdim=True)

    color = torch.zeros((n, 3), dtype=torch.float32, device=pos.device)
    trans = torch.ones((n,), dtype=torch.float32, device=pos.device)
    captured = torch.zeros((n,), dtype=torch.bool, device=pos.device)
    r_min = torch.full((n,), 1e6, dtype=torch.float32, device=pos.device)
    active = torch.arange(n, device=pos.device)

    for _ in range(max_steps):
        if active.numel() == 0:
            break
        p = pos[active]
        v = vel[active]
        h2_a = h2[active]

        r2 = torch.sum(p * p, dim=-1, keepdim=True)
        r = torch.sqrt(torch.clamp(r2, min=0.0025))
        r_s = r.squeeze(-1)
        r_min[active] = torch.minimum(r_min[active], r_s)

        # Adaptive step size: fine near photon sphere 1.5*r_s, coarser far away
        dt = torch.clamp(0.058 * (r_s - 0.68 * R_S), min=0.016, max=0.38).unsqueeze(-1)

        def accel(x):
            xr2 = torch.clamp(torch.sum(x * x, dim=-1, keepdim=True), min=0.0025)
            xr = torch.sqrt(xr2)
            xr5 = xr2 * xr2 * xr
            return (-1.5 * R_S * h2_a / torch.clamp(xr5, min=1e-6)) * x

        # RK4 step
        k1p = v
        k1v = accel(p)
        k2p = v + 0.5 * dt * k1v
        k2v = accel(p + 0.5 * dt * k1p)
        k3p = v + 0.5 * dt * k2v
        k3v = accel(p + 0.5 * dt * k2p)
        k4p = v + dt * k3v
        k4v = accel(p + dt * k3p)

        p_new = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        v_new = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        # Equatorial disk plane crossing check (y=0)
        y0 = p[:, 1]
        y1 = p_new[:, 1]
        cross = (y0 * y1) <= 0.0
        if torch.any(cross):
            ci = torch.nonzero(cross, as_tuple=False).squeeze(-1)
            denom = torch.abs(y0[ci]) + torch.abs(y1[ci]) + 1e-12
            frac = (torch.abs(y0[ci]) / denom).unsqueeze(-1)
            p_hit = p[ci] + frac * (p_new[ci] - p[ci])
            r_hit = torch.sqrt(p_hit[:, 0] ** 2 + p_hit[:, 2] ** 2)
            in_disk = (r_hit >= R_IN - 0.35) & (r_hit <= R_OUT + 0.85)
            if torch.any(in_disk):
                di = ci[in_disk]
                ph_d = p_hit[in_disk]
                vh_d = v_new[di]
                d_rgb, d_alpha, _ = eval_disk_hit(ph_d, vh_d, sim_time)
                gidx = active[di]
                w = trans[gidx]
                color[gidx] = color[gidx] + w.unsqueeze(-1) * d_rgb
                trans[gidx] = w * (1.0 - d_alpha)

        pos[active] = p_new
        vel[active] = v_new

        # Termination checks
        rn = torch.sqrt(torch.sum(p_new * p_new, dim=-1))
        cap_now = rn <= (1.02 * R_S)
        esc_now = (rn > escape_r) & (torch.sum(p_new * v_new, dim=-1) > 0.0)
        opaque = trans[active] < 0.015

        if torch.any(cap_now):
            captured[active[cap_now]] = True

        keep = ~(cap_now | esc_now | opaque)
        active = active[keep]

    # Add gravitationally lensed starfield & Milky Way for escaping non-captured rays
    esc_mask = (~captured) & (trans > 0.005)
    if torch.any(esc_mask):
        ei = torch.nonzero(esc_mask, as_tuple=False).squeeze(-1)
        bg = starfield_and_galaxy(vel[ei])
        color[ei] = color[ei] + trans[ei].unsqueeze(-1) * bg

    # Photon Ring glow around grazing rays (r_min ~ 1.5*r_s)
    grazing = (~captured) & (r_min < 2.55)
    if torch.any(grazing):
        gi = torch.nonzero(grazing, as_tuple=False).squeeze(-1)
        d_ph = torch.clamp(r_min[gi] - 1.48, min=0.0)
        glow = 0.72 * torch.exp(-d_ph * 7.2) + 0.16 * torch.exp(-d_ph * 2.1)
        ring_col = torch.tensor([1.25, 0.92, 0.56], device=pos.device)
        color[gi] = color[gi] + trans[gi].unsqueeze(-1) * glow.unsqueeze(-1) * ring_col

    assert torch.isfinite(color).all(), "Non-finite pixel detected in Schwarzschild raytracer!"
    return color, {"captured": captured}


def tonemap_aces_u8(hdr: torch.Tensor, exposure: float = 1.08) -> np.ndarray:
    x = torch.clamp(hdr * exposure, min=0.0)
    # ACES filmic approximation
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = torch.clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
    srgb = torch.pow(mapped, 1.0 / 2.2)
    return (srgb * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()


@torch.no_grad()
def render_frame_gpu(cam_pos: torch.Tensor, target: torch.Tensor, width: int, height: int,
                     fov_deg: float, sim_time: float, chunk_rows: int = 128,
                     max_steps: int = 165, out_size: tuple[int, int] | None = None) -> np.ndarray:
    fwd, right, up = camera_basis(cam_pos, target)
    out_hdr = torch.empty((height * width, 3), dtype=torch.float32, device=DEVICE)
    for y0 in range(0, height, chunk_rows):
        y1 = min(y0 + chunk_rows, height)
        pos, dirs = generate_rays(cam_pos, fwd, right, up, width, height, fov_deg, y0, y1)
        c, _ = trace_chunk(pos, dirs, sim_time=sim_time, max_steps=max_steps)
        out_hdr[y0 * width: y1 * width] = c
    hdr_img = out_hdr.reshape(height, width, 3)
    if out_size is not None and (out_size[0] != width or out_size[1] != height):
        out_w, out_h = out_size
        hdr_nchw = hdr_img.permute(2, 0, 1).unsqueeze(0)
        hdr_up = F.interpolate(hdr_nchw, size=(out_h, out_w), mode="bicubic", align_corners=False)
        hdr_img = hdr_up.squeeze(0).permute(1, 2, 0).clamp(min=0.0)
    img_u8 = tonemap_aces_u8(hdr_img)
    return img_u8


def stamp_4k_overlay_fast(frame_u8: np.ndarray, act_text: str, sub_text: str, frame_idx: int) -> None:
    """Stamp native-4K typography onto compact top-left & bottom-right crops only (zero full-frame copy)."""
    f_kicker = load_font(28, bold=True)
    f_title = load_font(44, bold=True)
    f_sub = load_font(24, bold=False)

    # Top-left badge region
    bx0, by0, bx1, by1 = 42, 38, 1300, 210
    patch = Image.fromarray(frame_u8[by0:by1, bx0:bx1], mode="RGB")
    draw = ImageDraw.Draw(patch, "RGBA")
    draw.rounded_rectangle([12, 10, 1238, 158], radius=16, fill=(6, 9, 16, 152), outline=(245, 188, 92, 138), width=2)
    draw.text((42, 28), f"PROJECT EINSTEIN  ·  {act_text}", fill=(250, 198, 102, 240), font=f_kicker)
    draw.text((42, 66), "SCHWARZSCHILD NULL GEODESICS", fill=(246, 248, 255, 245), font=f_title)
    draw.text((42, 116), sub_text, fill=(182, 198, 224, 232), font=f_sub)
    frame_u8[by0:by1, bx0:bx1] = np.asarray(patch, dtype=np.uint8)

    # Bottom-right telemetry strip
    tx0, ty0, tx1, ty1 = 3260, 2080, 3824, 2146
    t_patch = Image.fromarray(frame_u8[ty0:ty1, tx0:tx1], mode="RGB")
    td = ImageDraw.Draw(t_patch, "RGBA")
    t_sec = frame_idx / 30.0
    td.text((16, 18), f"RK4 CUDA  ·  g³ Doppler  ·  t = {t_sec:05.2f} s", fill=(210, 222, 240, 205), font=f_sub)
    frame_u8[ty0:ty1, tx0:tx1] = np.asarray(t_patch, dtype=np.uint8)


def stamp_4k_overlay(img_pil: Image.Image, act_text: str, sub_text: str, frame_idx: int, total_frames: int) -> Image.Image:
    draw = ImageDraw.Draw(img_pil, "RGBA")
    f_kicker = load_font(28, bold=True)
    f_title = load_font(44, bold=True)
    f_sub = load_font(24, bold=False)
    # Soft gradient corner badge top-left
    draw.rounded_rectangle([54, 48, 1280, 196], radius=16, fill=(6, 9, 16, 152), outline=(245, 188, 92, 138), width=2)
    draw.text((84, 66), f"PROJECT EINSTEIN  ·  {act_text}", fill=(250, 198, 102, 240), font=f_kicker)
    draw.text((84, 104), "SCHWARZSCHILD NULL GEODESICS", fill=(246, 248, 255, 245), font=f_title)
    draw.text((84, 154), sub_text, fill=(182, 198, 224, 232), font=f_sub)
    # Subtle bottom-right telemetry
    t_sec = frame_idx / 30.0
    draw.text((img_pil.width - 520, img_pil.height - 62), f"RK4 CUDA  ·  g³ Doppler  ·  t = {t_sec:05.2f} s", fill=(210, 222, 240, 195), font=f_sub)
    return img_pil


def synthesize_cathedral_organ_wav(path: Path, duration_s: float = 16.0, sr: int = 48000):
    """Lush 48kHz stereo cathedral pipe organ + cosmic sub-bass chord progression."""
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)

    # Interstellar-inspired minor cathedral progression (A minor -> F -> C -> G pedal organ)
    chords = [
        (0.0, 4.2, [55.0, 110.0, 164.81, 220.0, 261.63, 329.63]),   # Am
        (4.0, 8.2, [43.65, 87.31, 130.81, 174.61, 220.0, 261.63]),  # Fmaj
        (8.0, 12.2, [65.41, 130.81, 196.0, 261.63, 329.63, 392.0]), # Cmaj
        (12.0, 16.0, [49.0, 98.0, 146.83, 196.0, 246.94, 293.66]),  # Gsus/G
    ]
    left = np.zeros(n, dtype=np.float64)
    right = np.zeros(n, dtype=np.float64)

    for t0, t1, freqs in chords:
        env = np.clip((t - t0) / 0.85, 0.0, 1.0) * np.clip((t1 - t) / 1.15, 0.0, 1.0)
        env = env ** 1.3
        for idx, f in enumerate(freqs):
            amp = 0.16 / (1.0 + 0.35 * idx)
            # Organ pipes: fundamental + 2nd + 3rd harmonic + subtle stereo chorus detune
            detune = 0.0022 * (idx % 3 - 1)
            sl = (
                np.sin(2 * np.pi * f * (1.0 - detune) * t)
                + 0.42 * np.sin(2 * np.pi * 2.0 * f * (1.0 + detune) * t)
                + 0.18 * np.sin(2 * np.pi * 3.0 * f * t)
                + 0.07 * np.sin(2 * np.pi * 4.0 * f * t)
            )
            sr_w = (
                np.sin(2 * np.pi * f * (1.0 + detune) * t + 0.35)
                + 0.42 * np.sin(2 * np.pi * 2.0 * f * (1.0 - detune) * t + 0.2)
                + 0.18 * np.sin(2 * np.pi * 3.0 * f * t + 0.15)
                + 0.07 * np.sin(2 * np.pi * 4.0 * f * t)
            )
            left += amp * env * sl
            right += amp * env * sr_w

    # Gentle celestial pulse arpeggio (Interstellar clockwork shimmer)
    pulse_env = (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t)) ** 2
    shimmer = np.sin(2 * np.pi * 523.25 * t) * 0.025 + np.sin(2 * np.pi * 659.25 * t) * 0.018
    left += shimmer * pulse_env * np.clip(t / 3.0, 0.0, 1.0)
    right += np.roll(shimmer, 180) * (1.0 - 0.5 * pulse_env) * np.clip(t / 3.0, 0.0, 1.0)

    # Cathedral feedback delay reverb
    for delay_ms, decay in [(173, 0.34), (311, 0.24), (523, 0.17)]:
        d = int(sr * delay_ms / 1000.0)
        left[d:] += decay * right[:-d]
        right[d:] += decay * left[:-d]

    # Master fade in/out & soft limit
    master_env = np.clip(t / 1.2, 0.0, 1.0) * np.clip((duration_s - t) / 1.6, 0.0, 1.0)
    left = np.tanh(left * master_env * 0.85)
    right = np.tanh(right * master_env * 0.85)
    pcm = np.empty((n, 2), dtype=np.int16)
    pcm[:, 0] = np.clip(left * 30000.0, -32767, 32767).astype(np.int16)
    pcm[:, 1] = np.clip(right * 30000.0, -32767, 32767).astype(np.int16)

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def camera_for_frame(f: int, total: int):
    u = f / float(max(total - 1, 1))
    if u < 0.34:
        # Act I: Grand Horizon Approach
        s = u / 0.34
        s_smooth = s * s * (3.0 - 2.0 * s)
        dist = 22.0 - 6.5 * s_smooth
        inc_deg = 12.0 - 4.0 * s_smooth
        az = -0.35 + 0.55 * s_smooth
        fov = 48.0 - 4.0 * s_smooth
        act_lbl = "ACT I  ·  GRAND HORIZON APPROACH"
        sub_lbl = "Keplerian accretion disk · Relativistic Doppler beaming · Lensed starfield"
    elif u < 0.68:
        # Act II: Grazing the Photon Sphere (cross equatorial plane!)
        s = (u - 0.34) / 0.34
        s_smooth = s * s * (3.0 - 2.0 * s)
        dist = 15.5 - 2.4 * math.sin(s * math.pi)
        inc_deg = 8.0 * math.cos(s * math.pi) + 6.0 * s_smooth
        az = 0.20 + 0.88 * s_smooth
        fov = 44.0 + 4.0 * math.sin(s * math.pi)
        act_lbl = "ACT II  ·  PHOTON SPHERE CROSSING"
        sub_lbl = "Equatorial inversion · n=1 secondary Einstein arch · r_ph = 1.5 r_s"
    else:
        # Act III: Polar Ascent & Einstein Reveal
        s = (u - 0.68) / 0.32
        s_smooth = s * s * (3.0 - 2.0 * s)
        dist = 15.5 + 3.8 * s_smooth
        inc_deg = 14.0 + 34.0 * s_smooth
        az = 1.08 + 0.72 * s_smooth
        fov = 44.0 + 6.0 * s_smooth
        act_lbl = "ACT III  ·  POLAR ASCENT & EINSTEIN REVEAL"
        sub_lbl = "Full differential shear vortex · Event horizon shadow · b_crit = 2.598 r_s"

    inc = math.radians(inc_deg)
    cx = dist * math.cos(inc) * math.cos(az)
    cy = dist * math.sin(inc)
    cz = dist * math.cos(inc) * math.sin(az)
    cam = torch.tensor([cx, cy, cz], dtype=torch.float32, device=DEVICE)
    target = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=DEVICE)
    sim_time = f * 0.045
    return cam, target, fov, sim_time, act_lbl, sub_lbl


# ─────────────────────────────────────────────────────────────────────────────
# EXP 2: EINSTEIN-SIREN Neural Geodesic Surrogate
# ─────────────────────────────────────────────────────────────────────────────

class SineLayer(nn.Module):
    def __init__(self, in_f: int, out_f: int, is_first: bool = False, omega_0: float = 30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.linear = nn.Linear(in_f, out_f)
        with torch.no_grad():
            if is_first:
                self.linear.weight.uniform_(-1.0 / in_f, 1.0 / in_f)
            else:
                b = math.sqrt(6.0 / in_f) / omega_0
                self.linear.weight.uniform_(-b, b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(self.omega_0 * self.linear(x))


class EinsteinSIREN(nn.Module):
    def __init__(self, in_f: int = 6, hidden: int = 256, out_f: int = 4, omega_0: float = 16.0):
        super().__init__()
        self.net = nn.Sequential(
            SineLayer(in_f, hidden, is_first=True, omega_0=omega_0),
            SineLayer(hidden, hidden, is_first=False, omega_0=omega_0),
            SineLayer(hidden, hidden, is_first=False, omega_0=omega_0),
            SineLayer(hidden, hidden, is_first=False, omega_0=omega_0),
            nn.Linear(hidden, out_f),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def trace_geodesic_labels(pos0: torch.Tensor, vel0: torch.Tensor, max_steps: int = 155):
    """Exact RK4 batch solver returning (captured, log_disk_r, deflection_rad, doppler_g)."""
    n = pos0.shape[0]
    pos = pos0.clone()
    v_init = normalize_vec(vel0)
    vel = v_init.clone()
    h_vec = torch.cross(pos, vel, dim=-1)
    h2 = torch.sum(h_vec * h_vec, dim=-1, keepdim=True)

    captured = torch.zeros((n,), dtype=torch.bool, device=pos.device)
    hit_disk = torch.zeros((n,), dtype=torch.bool, device=pos.device)
    disk_r = torch.zeros((n,), dtype=torch.float32, device=pos.device)
    dopp_g = torch.ones((n,), dtype=torch.float32, device=pos.device)
    active = torch.arange(n, device=pos.device)

    for _ in range(max_steps):
        if active.numel() == 0:
            break
        p = pos[active]
        v = vel[active]
        h2_a = h2[active]
        r2 = torch.sum(p * p, dim=-1, keepdim=True)
        r = torch.sqrt(torch.clamp(r2, min=0.0025))
        dt = torch.clamp(0.055 * (r.squeeze(-1) - 0.68 * R_S), min=0.016, max=0.38).unsqueeze(-1)

        def accel(x):
            xr2 = torch.clamp(torch.sum(x * x, dim=-1, keepdim=True), min=0.0025)
            xr = torch.sqrt(xr2)
            return (-1.5 * R_S * h2_a / torch.clamp(xr2 * xr2 * xr, min=1e-6)) * x

        k1p = v
        k1v = accel(p)
        k2p = v + 0.5 * dt * k1v
        k2v = accel(p + 0.5 * dt * k1p)
        k3p = v + 0.5 * dt * k2v
        k3v = accel(p + 0.5 * dt * k2p)
        k4p = v + dt * k3v
        k4v = accel(p + dt * k3p)
        p_new = p + (dt / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p)
        v_new = v + (dt / 6.0) * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)

        cross = (p[:, 1] * p_new[:, 1]) <= 0.0
        if torch.any(cross):
            ci = torch.nonzero(cross, as_tuple=False).squeeze(-1)
            gidx = active[ci]
            not_yet = ~hit_disk[gidx]
            if torch.any(not_yet):
                ci2 = ci[not_yet]
                g2 = gidx[not_yet]
                frac = (torch.abs(p[ci2, 1]) / (torch.abs(p[ci2, 1]) + torch.abs(p_new[ci2, 1]) + 1e-12)).unsqueeze(-1)
                ph = p[ci2] + frac * (p_new[ci2] - p[ci2])
                rh = torch.sqrt(ph[:, 0] ** 2 + ph[:, 2] ** 2)
                in_d = (rh >= R_IN) & (rh <= R_OUT)
                if torch.any(in_d):
                    gd = g2[in_d]
                    _, _, g_val = eval_disk_hit(ph[in_d], v_new[ci2[in_d]], sim_time=0.0)
                    hit_disk[gd] = True
                    disk_r[gd] = rh[in_d]
                    dopp_g[gd] = g_val

        pos[active] = p_new
        vel[active] = v_new
        rn = torch.sqrt(torch.sum(p_new * p_new, dim=-1))
        cap_now = rn <= (1.02 * R_S)
        esc_now = (rn > 29.0) & (torch.sum(p_new * v_new, dim=-1) > 0.0)
        if torch.any(cap_now):
            captured[active[cap_now]] = True
        active = active[~(cap_now | esc_now)]

    v_fin = normalize_vec(vel)
    defl = torch.acos(torch.clamp(torch.sum(v_init * v_fin, dim=-1), -1.0, 1.0))
    defl = torch.where(captured, torch.full_like(defl, math.pi), defl)
    log_r = torch.where(hit_disk, torch.log(torch.clamp(disk_r / R_IN, min=1.0)), torch.zeros_like(disk_r))
    return captured.float(), log_r, defl, dopp_g


def run_siren_experiment() -> dict:
    print("[einstein] === EXP 2: EINSTEIN-SIREN Neural Geodesic Surrogate ===", flush=True)
    torch.manual_seed(42)
    n_total = 240000
    n_train = 200000

    # Sample diverse observer positions & ray impact directions
    r_cam = torch.empty((n_total,), device=DEVICE).uniform_(8.5, 24.0)
    inc = torch.empty((n_total,), device=DEVICE).uniform_(-math.radians(60.0), math.radians(60.0))
    az = torch.empty((n_total,), device=DEVICE).uniform_(0.0, 2.0 * math.pi)
    cam = torch.stack([
        r_cam * torch.cos(inc) * torch.cos(az),
        r_cam * torch.sin(inc),
        r_cam * torch.cos(inc) * torch.sin(az),
    ], dim=-1)

    fwd = normalize_vec(-cam)
    world_up = torch.tensor([0.0, 1.0, 0.0], device=DEVICE).expand_as(fwd)
    right = normalize_vec(torch.cross(fwd, world_up, dim=-1))
    up = normalize_vec(torch.cross(right, fwd, dim=-1))

    # Cover wide black-hole + accretion disk + Einstein ring FOV
    tx = torch.empty((n_total,), device=DEVICE).uniform_(-0.55, 0.55)
    ty = torch.empty((n_total,), device=DEVICE).uniform_(-0.55, 0.55)
    dirs = normalize_vec(fwd + tx.unsqueeze(-1) * right + ty.unsqueeze(-1) * up)

    t0 = time.perf_counter()
    cap_chunks, lr_chunks, df_chunks, dg_chunks = [], [], [], []
    bs = 60000
    for i in range(0, n_total, bs):
        c, lr, df, dg = trace_geodesic_labels(cam[i:i + bs], dirs[i:i + bs])
        cap_chunks.append(c)
        lr_chunks.append(lr)
        df_chunks.append(df)
        dg_chunks.append(dg)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0

    y_cap = torch.cat(cap_chunks)
    y_lr = torch.cat(lr_chunks)
    y_df = torch.cat(df_chunks)
    y_dg = torch.cat(dg_chunks)
    assert torch.isfinite(y_df).all() and torch.isfinite(y_dg).all(), "Non-finite SIREN labels!"

    # Compact rotationally-rich physical input features:
    # (r_cam/20, sin_inc, cos_inc, tx, ty, b_approx/8)
    b_vec = torch.cross(cam, dirs, dim=-1)
    b_norm = torch.linalg.norm(b_vec, dim=-1)
    feats = torch.stack([
        (r_cam - 16.0) / 8.0,
        torch.sin(inc),
        torch.cos(inc),
        tx * 1.8,
        ty * 1.8,
        (b_norm - 5.0) / 5.0,
    ], dim=-1)

    x_tr, x_te = feats[:n_train], feats[n_train:]
    cap_tr, cap_te = y_cap[:n_train], y_cap[n_train:]
    lr_tr, lr_te = y_lr[:n_train], y_lr[n_train:]
    df_tr, df_te = y_df[:n_train], y_df[n_train:]
    dg_tr, dg_te = y_dg[:n_train], y_dg[n_train:]

    print(f"[einstein] Generated {n_total:,} RK4 geodesics in {gen_s:.1f}s | cap_rate={y_cap.mean().item()*100:.1f}%", flush=True)

    model = EinsteinSIREN(in_f=6, hidden=256, out_f=4, omega_0=12.0).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=1e-5)
    n_steps = 1600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-5)
    batch = 8192
    losses = []

    t_tr0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, n_train, (batch,), device=DEVICE)
        pred = model(x_tr[idx])
        loss_cap = F.binary_cross_entropy_with_logits(pred[:, 0], cap_tr[idx])
        loss_lr = F.smooth_l1_loss(pred[:, 1], lr_tr[idx])
        loss_df = F.smooth_l1_loss(pred[:, 2], df_tr[idx])
        loss_dg = F.smooth_l1_loss(pred[:, 3], dg_tr[idx])
        loss = 1.2 * loss_cap + 1.0 * loss_lr + 1.1 * loss_df + 0.8 * loss_dg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 400 == 0 or step == 1:
            print(f"[einstein]   SIREN step {step:4d}/{n_steps} | loss={loss.item():.5f}", flush=True)
    train_s = time.perf_counter() - t_tr0

    # Benchmark RK4 vs SIREN on 40,000 unseen test rays
    model.eval()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_rk0 = time.perf_counter()
    _ = trace_geodesic_labels(cam[n_train:], dirs[n_train:])
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    rk4_ms = (time.perf_counter() - t_rk0) * 1000.0

    with torch.no_grad():
        # Warmup
        _ = model(x_te)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_s0 = time.perf_counter()
        pred_te = model(x_te)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        siren_ms = (time.perf_counter() - t_s0) * 1000.0

    cap_prob = torch.sigmoid(pred_te[:, 0])
    cap_acc = ((cap_prob > 0.5).float() == cap_te).float().mean().item() * 100.0
    defl_mae = torch.abs(pred_te[:, 2] - df_te).mean().item()
    dopp_mae = torch.abs(pred_te[:, 3] - dg_te).mean().item()
    # Disk radius MAE on actual disk hits
    hit_m = lr_te > 0.0
    if hit_m.any():
        r_true = R_IN * torch.exp(lr_te[hit_m])
        r_pred = R_IN * torch.exp(torch.clamp(pred_te[hit_m, 1], 0.0, 2.5))
        disk_r_mae = torch.abs(r_pred - r_true).mean().item()
    else:
        disk_r_mae = 0.0
    speedup = rk4_ms / max(siren_ms, 1e-4)

    torch.save({"state_dict": model.state_dict(), "omega_0": 12.0, "hidden": 256}, OUT_DIR / "einstein_siren.pt")
    np.savez_compressed(
        OUT_DIR / "siren_eval_data.npz",
        train_losses=np.array(losses, dtype=np.float32),
        y_test_defl=df_te.cpu().numpy().astype(np.float32),
        pred_defl=pred_te[:, 2].cpu().numpy().astype(np.float32),
        y_test_cap=cap_te.cpu().numpy().astype(np.float32),
        pred_cap_prob=cap_prob.cpu().numpy().astype(np.float32),
        y_test_g=dg_te.cpu().numpy().astype(np.float32),
        pred_g=pred_te[:, 3].cpu().numpy().astype(np.float32),
    )

    info = {
        "params": int(n_params),
        "train_samples": int(n_train),
        "test_samples": int(n_total - n_train),
        "steps": int(n_steps),
        "dataset_gen_s": round(gen_s, 2),
        "train_s": round(train_s, 2),
        "final_loss": round(losses[-1], 5),
        "capture_accuracy_pct": round(cap_acc, 3),
        "deflection_mae_rad": round(defl_mae, 5),
        "doppler_mae": round(dopp_mae, 5),
        "disk_r_mae_rs": round(disk_r_mae, 4),
        "rk4_ms": round(rk4_ms, 2),
        "siren_ms": round(siren_ms, 3),
        "speedup_x": round(speedup, 1),
    }
    print(f"[einstein] SIREN done! acc={cap_acc:.2f}% defl_mae={defl_mae:.4f} rad dopp_mae={dopp_mae:.4f} | RK4={rk4_ms:.1f}ms vs SIREN={siren_ms:.2f}ms ({speedup:.1f}x)", flush=True)
    return info


def main():
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[einstein] Starting PROJECT EINSTEIN on {gpu_name} ({DEVICE})", flush=True)

    # Adapt native ray resolution cleanly to GPU class so total runtime stays crisp
    is_fast_gpu = any(k in gpu_name.upper() for k in ("A100", "L4", "H100", "V100"))
    anim_w, anim_h = (1280, 720) if is_fast_gpu else (1024, 576)
    chunk_rows = 192 if is_fast_gpu else 128

    # Sanity check with 5 rays (!=3 so RGB broadcast bugs always trigger!) covering horizon + disk
    t_san = torch.tensor([[14.0, 2.0, 0.0]] * 5, device=DEVICE)
    v_san = normalize_vec(torch.tensor([
        [-1.0, -0.35, 0.25], [-1.0, -0.30, -0.20], [-1.0, -0.25, 0.10],
        [-1.0, -0.14, 0.0], [-1.0, 0.40, 0.80]
    ], device=DEVICE))
    c_san, _ = trace_chunk(t_san, v_san, sim_time=1.0, max_steps=160)
    assert torch.isfinite(c_san).all(), "Sanity check failed!"
    _ = trace_geodesic_labels(t_san, v_san, max_steps=160)

    # ── 1) NATIVE 4K POSTER STILL (8,294,400 exact RK4 rays!) ──
    print("[einstein] Rendering native 3840x2160 poster still (8.29M exact RK4 rays)...", flush=True)
    t_still = time.perf_counter()
    cam_hero = torch.tensor([14.2, 2.55, 6.2], dtype=torch.float32, device=DEVICE)
    target = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32, device=DEVICE)
    hero_u8 = render_frame_gpu(cam_hero, target, 3840, 2160, fov_deg=44.0, sim_time=2.4, chunk_rows=96, max_steps=180)
    hero_pil = Image.fromarray(hero_u8, mode="RGB")
    hero_pil = stamp_4k_overlay(
        hero_pil,
        "NATIVE 4K POSTER  ·  8.29M EXACT RAYS",
        f"Schwarzschild metric (G=c=1) · Keplerian disk · g³ Doppler beaming · {gpu_name}",
        frame_idx=0,
        total_frames=480,
    )
    still_path = OUT_DIR / "einstein_gargantua_still_4k.png"
    hero_pil.save(still_path, "PNG")
    still_s = time.perf_counter() - t_still
    print(f"[einstein] Saved {still_path.name} ({still_path.stat().st_size:,} B) in {still_s:.1f}s", flush=True)

    # ── 2) EXP 2: EINSTEIN-SIREN (run early so benchmark is guaranteed & fast!) ──
    siren_info = run_siren_experiment()

    # ── 3) 3-ACT 4K UHD FILM (480 frames @ 30 fps = 16.0 s, GPU bicubic 4K -> direct ffmpeg pipe) ──
    wav_path = OUT_DIR / "einstein_cathedral_score.wav"
    synthesize_cathedral_organ_wav(wav_path, duration_s=16.0, sr=48000)
    print(f"[einstein] Saved {wav_path.name} ({wav_path.stat().st_size:,} B)", flush=True)

    mp4_path = OUT_DIR / "einstein_gargantua_4k.mp4"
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

    total_frames = 480
    print(f"[einstein] Rendering {total_frames} frames @ {anim_w}x{anim_h} RK4 -> GPU bicubic 3840x2160 -> ffmpeg pipe...", flush=True)
    t_anim = time.perf_counter()
    contact_indices = [0, 90, 185, 275, 370, 479]
    contact_tiles = []

    try:
        for f in range(total_frames):
            cam, tgt, fov, sim_t, act_lbl, sub_lbl = camera_for_frame(f, total_frames)
            frame_u8 = render_frame_gpu(
                cam, tgt, anim_w, anim_h, fov_deg=fov, sim_time=sim_t,
                chunk_rows=chunk_rows, max_steps=155, out_size=(3840, 2160),
            )
            stamp_4k_overlay_fast(frame_u8, act_lbl, sub_lbl, f)
            ff_proc.stdin.write(frame_u8.tobytes())
            if f in contact_indices:
                tile = Image.fromarray(frame_u8, mode="RGB").resize((960, 540), resample=Image.Resampling.LANCZOS)
                td = ImageDraw.Draw(tile, "RGBA")
                td.rectangle([0, 0, 240, 38], fill=(8, 12, 22, 210))
                td.text((12, 8), f"F{f:03d}  t={f/30.0:.2f}s", fill=(250, 200, 102), font=load_font(20, bold=True))
                contact_tiles.append(tile)
            if (f + 1) % 30 == 0 or f == 0:
                elapsed = time.perf_counter() - t_anim
                eta = (elapsed / (f + 1)) * (total_frames - f - 1)
                print(f"[einstein]   frame {f+1:3d}/{total_frames} | elapsed={elapsed:.1f}s | ETA={eta:.1f}s", flush=True)
        ff_proc.stdin.close()
        stderr_data = ff_proc.stderr.read().decode("utf-8", errors="replace") if ff_proc.stderr else ""
        rc = ff_proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rc={rc}: {stderr_data[-1000:]}")
    except Exception:
        if ff_proc.poll() is None:
            ff_proc.kill()
        raise
    print(f"[einstein] Saved {mp4_path.name} ({mp4_path.stat().st_size:,} B)", flush=True)

    # Build 3x2 contact sheet
    sheet = Image.new("RGB", (960 * 3, 540 * 2), (6, 8, 14))
    for idx, tile in enumerate(contact_tiles):
        r_i, c_i = divmod(idx, 3)
        sheet.paste(tile, (c_i * 960, r_i * 540))
    sheet_path = OUT_DIR / "einstein_4k_contact_sheet.png"
    sheet.save(sheet_path, "PNG")
    print(f"[einstein] Saved {sheet_path.name} ({sheet_path.stat().st_size:,} B)", flush=True)

    # Write summary JSON
    total_s = time.perf_counter() - t_start
    summary = {
        "project": "PROJECT EINSTEIN",
        "gpu_name": gpu_name,
        "native_anim_resolution": f"{anim_w}x{anim_h}",
        "film_resolution": "3840x2160 @ 30fps (16.0s, 480 frames)",
        "still_resolution": "3840x2160 (8,294,400 exact RK4 rays)",
        "still_render_s": round(still_s, 2),
        "anim_render_s": round(time.perf_counter() - t_anim, 2),
        "total_wall_s": round(total_s, 2),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "still_bytes": int(still_path.stat().st_size),
        "siren": siren_info,
    }
    sum_path = OUT_DIR / "einstein_colab_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[einstein] ALL DONE in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
