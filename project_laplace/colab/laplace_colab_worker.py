#!/usr/bin/env python3
"""
PROJECT LAPLACE — Google Colab CUDA Worker
1) Rotating-Sphere Shallow-Water Lunar/Solar Tidal PDE (M2 + S2 forcing, Coriolis, bathymetry):
   - Native 4K Poster: laplace_tides_still_4k.png (3840x2160)
   - 3-act 16s 30fps 4K UHD film: laplace_tides_4k.mp4 (480 frames + ocean score WAV)
   - 6-frame contact sheet: laplace_4k_contact_sheet.png
2) LAPLACE-FNO2d: 4-layer 2D Spectral Fourier Neural Operator predicting global tidal
   elevation & velocity fields from unseen states and lunar/solar forcing.
   - laplace_fno2d.pt, laplace_eval_data.npz, laplace_colab_summary.json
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

OUT_DIR = Path("/content/laplace_out")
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


def tonemap_u8(img_t: torch.Tensor) -> np.ndarray:
    return (torch.clamp(img_t, 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# SYNTHETIC EARTH-LIKE BATHYMETRY & ROTATING SHALLOW-WATER TIDAL PDE
# ─────────────────────────────────────────────────────────────────────────────

def build_ocean_grid(nlon: int, nlat: int):
    lon = torch.linspace(-math.pi, math.pi, nlon + 1, device=DEVICE)[:-1]
    lat = torch.linspace(-math.pi * 0.48, math.pi * 0.48, nlat, device=DEVICE)
    lat_g, lon_g = torch.meshgrid(lat, lon, indexing="ij")  # [nlat, nlon]

    # Unit sphere coords
    rx = torch.cos(lat_g) * torch.cos(lon_g)
    ry = torch.sin(lat_g)
    rz = torch.cos(lat_g) * torch.sin(lon_g)

    # Rich multi-continent harmonic field (Americas, Eurasia/Africa, Antarctica, Australia-like blobs)
    cont = (
        0.58 * torch.exp(-((lon_g + 1.55) / 0.48) ** 2 - ((lat_g - 0.55) / 0.52) ** 2)  # N America
        + 0.56 * torch.exp(-((lon_g + 1.05) / 0.34) ** 2 - ((lat_g + 0.38) / 0.50) ** 2)  # S America
        + 0.66 * torch.exp(-((lon_g - 0.45) / 0.45) ** 2 - ((lat_g - 0.05) / 0.55) ** 2)  # Africa
        + 0.64 * torch.exp(-((lon_g - 1.35) / 0.92) ** 2 - ((lat_g - 0.72) / 0.42) ** 2)  # Eurasia
        + 0.52 * torch.exp(-((lon_g - 2.35) / 0.32) ** 2 - ((lat_g + 0.46) / 0.25) ** 2)  # Australia
        + 0.60 * torch.sigmoid((-lat_g - 1.15) * 8.0)  # Antarctica
        + 0.14 * torch.sin(3.0 * lon_g + 0.6) * torch.cos(2.0 * lat_g)
        + 0.10 * torch.cos(7.0 * lon_g - 2.1 * lat_g)
        + 0.07 * torch.sin(13.0 * lon_g + 5.0 * lat_g)
        + 0.05 * torch.cos(19.0 * lon_g - 9.0 * lat_g)
    )
    land = (cont > 0.44).float()
    ocean = 1.0 - land
    # Smooth bathymetry depth in [0.35, 1.0] (shallower near coasts!)
    depth = torch.clamp(0.96 - 0.85 * torch.clamp(cont, 0.0, 0.65), 0.28, 1.0) * ocean
    # Mid-ocean ridge texture
    ridge = 0.08 * torch.sin(8.0 * lon_g + 3.0 * torch.cos(4.0 * lat_g))
    depth = torch.clamp(depth + ridge * ocean, 0.25, 1.05) * ocean

    # Coriolis parameter f = 2 * Omega * sin(lat)
    coriolis = 1.45 * torch.sin(lat_g)
    cos_lat = torch.clamp(torch.cos(lat_g), min=0.45)
    # Gentle polar zonal Shapiro weight (> |58 deg|) to suppress lat-lon grid convergence noise
    polar_w = torch.clamp((torch.abs(lat_g) - 1.01) / 0.42, 0.0, 1.0)
    dlon = 2.0 * math.pi / float(nlon)
    dlat = (lat[-1] - lat[0]).item() / float(nlat - 1)
    return {
        "lon": lon_g, "lat": lat_g,
        "rx": rx, "ry": ry, "rz": rz,
        "land": land, "ocean": ocean, "depth": depth,
        "cont": cont, "coriolis": coriolis, "cos_lat": cos_lat, "polar_w": polar_w,
        "dlon": dlon, "dlat": dlat, "nlat": nlat, "nlon": nlon,
    }


def eq_tide(grid: dict, t: float, moon_ang: float | torch.Tensor, sun_ang: float | torch.Tensor,
            a_moon: float = 0.22, a_sun: float = 0.10):
    """M2 Lunar + S2 Solar P2(r . d) equilibrium tidal potential height."""
    # Support scalar or batched moon/sun angles
    if isinstance(moon_ang, torch.Tensor):
        mx = torch.cos(moon_ang).view(-1, 1, 1)
        mz = torch.sin(moon_ang).view(-1, 1, 1)
        sx = torch.cos(sun_ang).view(-1, 1, 1)
        sz = torch.sin(sun_ang).view(-1, 1, 1)
        rx = grid["rx"].unsqueeze(0)
        rz = grid["rz"].unsqueeze(0)
    else:
        mx, mz = math.cos(moon_ang), math.sin(moon_ang)
        sx, sz = math.cos(sun_ang), math.sin(sun_ang)
        rx, rz = grid["rx"], grid["rz"]
    dot_m = rx * mx + rz * mz
    dot_s = rx * sx + rz * sz
    return a_moon * (3.0 * dot_m * dot_m - 1.0) + a_sun * (3.0 * dot_s * dot_s - 1.0)


def grad_lon_lat(f: torch.Tensor, dlon: float, dlat: float, cos_lat: torch.Tensor):
    df_dlon = (torch.roll(f, shifts=-1, dims=-1) - torch.roll(f, shifts=1, dims=-1)) / (2.0 * dlon)
    df_dlat = torch.zeros_like(f)
    df_dlat[..., 1:-1, :] = (f[..., 2:, :] - f[..., :-2, :]) / (2.0 * dlat)
    df_dlat[..., 0, :] = (f[..., 1, :] - f[..., 0, :]) / dlat
    df_dlat[..., -1, :] = (f[..., -1, :] - f[..., -2, :]) / dlat
    return df_dlon / cos_lat, df_dlat


def laplacian_sphere(f: torch.Tensor, dlon: float, dlat: float, cos_lat: torch.Tensor):
    cl2 = cos_lat * cos_lat
    l_lon = (torch.roll(f, -1, dims=-1) - 2.0 * f + torch.roll(f, 1, dims=-1)) / (dlon * dlon * cl2)
    l_lat = torch.zeros_like(f)
    l_lat[..., 1:-1, :] = (f[..., 2:, :] - 2.0 * f[..., 1:-1, :] + f[..., :-2, :]) / (dlat * dlat)
    return l_lon + l_lat


def ocean_masked_smooth(f: torch.Tensor, ocean: torch.Tensor, alpha: float = 0.025) -> torch.Tensor:
    """Light ocean-masked 5-point smoother suppressing A-grid 2dx coastal/polar checkerboard modes."""
    oc = ocean
    f_e = torch.roll(f, -1, dims=-1)
    f_w = torch.roll(f, 1, dims=-1)
    o_e = torch.roll(oc, -1, dims=-1)
    o_w = torch.roll(oc, 1, dims=-1)
    f_n = torch.zeros_like(f)
    f_s = torch.zeros_like(f)
    o_n = torch.zeros_like(oc)
    o_s = torch.zeros_like(oc)
    f_n[..., :-1, :] = f[..., 1:, :]
    o_n[..., :-1, :] = oc[..., 1:, :]
    f_s[..., 1:, :] = f[..., :-1, :]
    o_s[..., 1:, :] = oc[..., :-1, :]
    w_sum = torch.clamp(o_e + o_w + o_n + o_s, min=1.0)
    nbr_avg = (f_e * o_e + f_w * o_w + f_n * o_n + f_s * o_s) / w_sum
    has_nbr = (o_e + o_w + o_n + o_s) > 0.5
    return torch.where(has_nbr, (1.0 - alpha) * f + alpha * nbr_avg, f) * oc


def polar_shapiro_filter(f: torch.Tensor, ocean: torch.Tensor, polar_w: torch.Tensor) -> torch.Tensor:
    """Gentle 1-2-1 zonal Shapiro filter applied progressively above |lat| > 58 deg (classic lat-lon GCM)."""
    f_filt = 0.25 * (torch.roll(f, -1, dims=-1) + 2.0 * f + torch.roll(f, 1, dims=-1))
    return ocean_masked_smooth((f * (1.0 - polar_w) + f_filt * polar_w) * ocean, ocean, alpha=0.025)


@torch.no_grad()
def shallow_water_rk2_step(eta: torch.Tensor, u: torch.Tensor, v: torch.Tensor,
                           eta_eq: torch.Tensor, grid: dict, dt: float,
                           g: float = 0.65, drag: float = 0.22, visc: float = 0.00008):
    """CFL-stable linearized rotating-sphere shallow-water step (RK2 Heun + polar Shapiro filter)."""
    oc = grid["ocean"]
    H = grid["depth"]
    f = grid["coriolis"]
    cl = grid["cos_lat"]
    pw = grid["polar_w"]
    dlon, dlat = grid["dlon"], grid["dlat"]
    # Scale Laplacian diffusion with local cell area so high-res grids never hit parabolic CFL
    v_eff = visc * (dlon / 0.049) ** 2 * 4.0

    def rhs(e_s, u_s, v_s):
        # Continuity: -div(H u)
        du_dx, _ = grad_lon_lat(H * u_s, dlon, dlat, cl)
        _, dv_dy = grad_lon_lat(H * v_s * cl, dlon, dlat, cl)
        de = -(du_dx + dv_dy / cl) * oc + v_eff * laplacian_sphere(e_s, dlon, dlat, cl) * oc
        # Momentum: -g grad(eta - eta_eq) + Coriolis - drag
        ge_x, ge_y = grad_lon_lat(e_s - eta_eq, dlon, dlat, cl)
        du = (-g * ge_x + f * v_s - drag * u_s) * oc + v_eff * laplacian_sphere(u_s, dlon, dlat, cl) * oc
        dv = (-g * ge_y - f * u_s - drag * v_s) * oc + v_eff * laplacian_sphere(v_s, dlon, dlat, cl) * oc
        return de, du, dv

    de1, du1, dv1 = rhs(eta, u, v)
    e_m = torch.clamp(eta + 0.5 * dt * de1, -1.8, 1.8) * oc
    u_m = torch.clamp(u + 0.5 * dt * du1, -3.5, 3.5) * oc
    v_m = torch.clamp(v + 0.5 * dt * dv1, -3.5, 3.5) * oc
    de2, du2, dv2 = rhs(e_m, u_m, v_m)
    e_n = polar_shapiro_filter(torch.clamp(eta + dt * de2, -1.8, 1.8), oc, pw)
    u_n = polar_shapiro_filter(torch.clamp(u + dt * du2, -3.5, 3.5), oc, pw)
    v_n = polar_shapiro_filter(torch.clamp(v + dt * dv2, -3.5, 3.5), oc, pw)
    return e_n, u_n, v_n


# ─────────────────────────────────────────────────────────────────────────────
# COLOR PALETTES & 3D SUNLIT OCEAN GLOBE RENDERER (CUDA)
# ─────────────────────────────────────────────────────────────────────────────

def tidal_palette(eta: torch.Tensor, land: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
    """Rich bathymetric navy -> teal -> glowing cyan/amber tidal crests + natural continents."""
    # Map eta in [-0.45, +0.45] to vivid ocean elevation ramp
    s = torch.clamp((eta + 0.42) / 0.84, 0.0, 1.0)
    # Deep trough indigo-blue -> neutral teal -> crest bright aqua/gold
    r = torch.clamp(0.03 + 0.25 * (s ** 2.2) + 0.72 * torch.clamp((s - 0.68) / 0.32, 0.0, 1.0) ** 1.3, 0.0, 1.0)
    g = torch.clamp(0.08 + 0.66 * (s ** 1.15) + 0.24 * torch.clamp((s - 0.72) / 0.28, 0.0, 1.0), 0.0, 1.0)
    b = torch.clamp(0.24 + 0.68 * torch.sin(s * math.pi * 0.85) + 0.14 * (1.0 - s), 0.0, 1.0)
    ocean_rgb = torch.stack([r, g, b], dim=-1)

    # Continents: emerald lowlands -> ochre highlands -> snow peaks
    lh = torch.clamp((cont - 0.44) / 0.48, 0.0, 1.0)
    lr = 0.14 + 0.34 * lh + 0.38 * (lh ** 3)
    lg = 0.26 + 0.18 * (1.0 - torch.abs(lh - 0.35) * 1.5) + 0.40 * (lh ** 3)
    lb = 0.14 + 0.12 * lh + 0.56 * (lh ** 3)
    land_rgb = torch.stack([lr, lg, lb], dim=-1)

    m = land.unsqueeze(-1)
    return ocean_rgb * (1.0 - m) + land_rgb * m


@torch.no_grad()
def render_3d_globe_cuda(eta: torch.Tensor, grid: dict, width: int, height: int,
                         cam_yaw: float, moon_ang: float, sun_ang: float) -> torch.Tensor:
    aspect = width / float(height)
    ys = torch.linspace(1.0, -1.0, height, device=DEVICE)
    xs = torch.linspace(-aspect, aspect, width, device=DEVICE)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    r_earth = 0.74
    r2 = xx * xx + yy * yy
    hit = r2 <= (r_earth * r_earth)

    # Cosmic starfield background
    h_star = torch.sin(xx * 213.7 + yy * 347.1) * 43758.5453
    h_star = h_star - torch.floor(h_star)
    stars = (h_star > 0.9975).float() * 0.85
    img = torch.stack([
        0.012 + stars * 0.9,
        0.018 + stars * 0.95,
        0.040 + stars * 1.1,
    ], dim=-1)

    # Atmospheric Rayleigh halo just outside Earth limb
    r_dist = torch.sqrt(torch.clamp(r2, min=1e-6))
    halo = torch.exp(-((r_dist - r_earth) / 0.085) ** 2) * (~hit).float()
    img = img + halo.unsqueeze(-1) * torch.tensor([0.14, 0.42, 0.92], device=DEVICE) * 0.95

    if torch.any(hit):
        nx = xx[hit] / r_earth
        ny = yy[hit] / r_earth
        nz = torch.sqrt(torch.clamp(1.0 - nx * nx - ny * ny, min=0.0))
        # Rotate sphere by cam_yaw around Y axis
        cy, sy = math.cos(cam_yaw), math.sin(cam_yaw)
        wx = cy * nx + sy * nz
        wy = ny
        wz = -sy * nx + cy * nz

        lon = torch.atan2(wz, wx)
        lat = torch.asin(torch.clamp(wy, -0.999, 0.999))
        # Map to equirectangular UV
        u = ((lon + math.pi) / (2.0 * math.pi)) * 2.0 - 1.0
        v = (-lat / (math.pi * 0.48)).clamp(-1.0, 1.0)
        sample_grid = torch.stack([u, v], dim=-1).view(1, 1, -1, 2)

        eta_s = F.grid_sample(eta.unsqueeze(0).unsqueeze(0), sample_grid, mode="bilinear", align_corners=False, padding_mode="border").reshape(-1)
        land_s = F.grid_sample(grid["land"].unsqueeze(0).unsqueeze(0), sample_grid, mode="nearest", align_corners=False, padding_mode="border").reshape(-1)
        cont_s = F.grid_sample(grid["cont"].unsqueeze(0).unsqueeze(0), sample_grid, mode="bilinear", align_corners=False, padding_mode="border").reshape(-1)

        base_col = tidal_palette(eta_s, land_s, cont_s)

        # Sun lighting in world space
        lx, ly, lz = math.cos(sun_ang), 0.28, math.sin(sun_ang)
        l_norm = math.sqrt(lx * lx + ly * ly + lz * lz)
        lx, ly, lz = lx / l_norm, ly / l_norm, lz / l_norm
        ndotl = torch.clamp(wx * lx + wy * ly + wz * lz, min=0.0)
        # Half-vector specular sheen over oceans
        vx, vy, vz = sy, 0.0, cy
        hx, hy, hz = lx + vx, ly + vy, lz + vz
        hn = math.sqrt(max(hx * hx + hy * hy + hz * hz, 1e-6))
        spec = torch.pow(torch.clamp((wx * hx + wy * hy + wz * hz) / hn, 0.0, 1.0), 42.0) * (1.0 - land_s) * 0.55

        # Subtle Fresnel limb glow + nocturnal cyan tidal luminescence
        fresnel = torch.pow(1.0 - nz, 3.0)
        night_glow = torch.clamp(eta_s * 2.2, 0.0, 1.0) * (1.0 - land_s) * (1.0 - ndotl) * 0.45
        shaded = (
            base_col * (0.20 + 0.92 * ndotl).unsqueeze(-1)
            + spec.unsqueeze(-1) * torch.tensor([0.95, 0.96, 1.0], device=DEVICE)
            + fresnel.unsqueeze(-1) * torch.tensor([0.22, 0.58, 1.0], device=DEVICE) * 0.65
            + night_glow.unsqueeze(-1) * torch.tensor([0.16, 0.82, 1.0], device=DEVICE)
        )
        img[hit] = shaded

    # Orbiting Moon sphere in screen space (radius 0.095 at orbit 1.18)
    m_orb = 1.16
    mx_w, mz_w = m_orb * math.cos(moon_ang), m_orb * math.sin(moon_ang)
    # Transform moon into camera space
    cy, sy = math.cos(cam_yaw), math.sin(cam_yaw)
    mx_c = cy * mx_w - sy * mz_w
    mz_c = sy * mx_w + cy * mz_w
    my_c = 0.14 * math.sin(moon_ang)
    if mz_c > -0.1 or (mx_c * mx_c + my_c * my_c) > r_earth * r_earth:
        d_m = torch.sqrt((xx - mx_c) ** 2 + (yy - my_c) ** 2)
        m_hit = d_m < 0.088
        if torch.any(m_hit):
            mnx = (xx[m_hit] - mx_c) / 0.088
            mny = (yy[m_hit] - my_c) / 0.088
            mnz = torch.sqrt(torch.clamp(1.0 - mnx * mnx - mny * mny, min=0.0))
            shade = 0.35 + 0.65 * torch.clamp(mnx * 0.6 + mny * 0.3 + mnz * 0.7, 0.0, 1.0)
            img[m_hit] = shade.unsqueeze(-1) * torch.tensor([0.84, 0.86, 0.90], device=DEVICE)

    return torch.clamp(img, 0.0, 1.0)


def render_equirect_cuda(eta: torch.Tensor, grid: dict, show_contours: bool = False) -> torch.Tensor:
    rgb = tidal_palette(eta, grid["land"], grid["cont"])
    if show_contours:
        # Subtle glowing co-tidal elevation contour lines
        c_val = torch.abs(torch.sin(eta * 26.0))
        c_line = ((c_val < 0.09) & (grid["ocean"] > 0.5)).float().unsqueeze(-1)
        rgb = rgb * (1.0 - 0.45 * c_line) + c_line * torch.tensor([1.0, 0.94, 0.76], device=DEVICE) * 0.55
    return torch.clamp(rgb, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# EXP 2: LAPLACE-FNO2d Neural Ocean Tide Surrogate
# ─────────────────────────────────────────────────────────────────────────────

class SpectralConv2d(nn.Module):
    def __init__(self, in_c: int, out_c: int, m1: int, m2: int):
        super().__init__()
        self.m1, self.m2 = m1, m2
        sc = 1.0 / (in_c * out_c)
        self.w1_r = nn.Parameter(sc * torch.randn(in_c, out_c, m1, m2))
        self.w1_i = nn.Parameter(sc * torch.randn(in_c, out_c, m1, m2))
        self.w2_r = nn.Parameter(sc * torch.randn(in_c, out_c, m1, m2))
        self.w2_i = nn.Parameter(sc * torch.randn(in_c, out_c, m1, m2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, self.w1_r.shape[1], h, w // 2 + 1, dtype=torch.cfloat, device=x.device)
        m1 = min(self.m1, h // 2)
        m2 = min(self.m2, w // 2 + 1)
        w1 = torch.complex(self.w1_r[:, :, :m1, :m2], self.w1_i[:, :, :m1, :m2])
        w2 = torch.complex(self.w2_r[:, :, :m1, :m2], self.w2_i[:, :, :m1, :m2])
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], w1)
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], w2)
        return torch.fft.irfft2(out_ft, s=(h, w))


class LaplaceFNO2d(nn.Module):
    def __init__(self, in_c: int = 5, out_c: int = 3, width: int = 48, m1: int = 12, m2: int = 16, depth: int = 4):
        super().__init__()
        self.lift = nn.Conv2d(in_c, width, 1)
        self.convs = nn.ModuleList([SpectralConv2d(width, width, m1, m2) for _ in range(depth)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, out_c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for conv, w in zip(self.convs, self.ws):
            h = F.gelu(conv(h) + w(h))
        return self.proj(h)


def run_fno2d_experiment() -> dict:
    print("[laplace] === EXP 2: LAPLACE-FNO2d Global Ocean Tide Surrogate ===", flush=True)
    g128 = build_ocean_grid(nlon=128, nlat=64)
    n_total, n_train = 540, 450
    substeps = 32
    dt = 0.005
    oc = g128["ocean"]
    land = g128["land"]

    t0 = time.perf_counter()
    # Warm up realistic dynamic tidal states along a continuous lunar-solar orbit
    eta = torch.zeros((64, 128), device=DEVICE)
    u = torch.zeros((64, 128), device=DEVICE)
    v = torch.zeros((64, 128), device=DEVICE)
    for step in range(240):
        ma = step * 0.06
        sa = step * 0.008
        eta, u, v = shallow_water_rk2_step(eta, u, v, eq_tide(g128, 0.0, ma, sa), g128, dt)

    inp_list, tgt_list = [], []
    moon_angs, sun_angs = [], []
    amp_accum = torch.zeros((64, 128), device=DEVICE)
    max_eta = torch.full((64, 128), -1e6, device=DEVICE)
    min_eta = torch.full((64, 128), 1e6, device=DEVICE)
    coastal_true = []
    # Pick a vivid Atlantic-like coastal pixel
    cy_idx, cx_idx = 38, 44

    for idx in range(n_total):
        ma = 240 * 0.06 + idx * 0.14
        sa = 240 * 0.008 + idx * 0.019
        e_eq = eq_tide(g128, 0.0, ma, sa)
        inp_list.append(torch.stack([eta, u, v, e_eq, land], dim=0))
        moon_angs.append(ma)
        sun_angs.append(sa)
        for s in range(substeps):
            frac = (s + 1) / float(substeps)
            e_eq_s = eq_tide(g128, 0.0, ma + 0.14 * frac, sa + 0.019 * frac)
            eta, u, v = shallow_water_rk2_step(eta, u, v, e_eq_s, g128, dt)
        tgt_list.append(torch.stack([eta, u, v], dim=0))
        max_eta = torch.maximum(max_eta, eta)
        min_eta = torch.minimum(min_eta, eta)
        amp_accum = amp_accum + torch.abs(eta)
        if idx >= n_train:
            coastal_true.append(float(eta[cy_idx, cx_idx].item()))

    X = torch.stack(inp_list, dim=0)
    Y = torch.stack(tgt_list, dim=0)
    assert torch.isfinite(X).all() and torch.isfinite(Y).all(), "Non-finite shallow water dataset!"
    gen_s = time.perf_counter() - t0
    print(f"[laplace] Generated {n_total} 32-step SW tidal pairs in {gen_s:.2f}s | eta_std={Y[:,0].std().item():.4f}", flush=True)

    x_tr, x_te = X[:n_train], X[n_train:]
    y_tr, y_te = Y[:n_train], Y[n_train:]
    oc_m = oc.view(1, 1, 64, 128)

    model = LaplaceFNO2d(in_c=5, out_c=3, width=48, m1=12, m2=16, depth=4).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    n_steps = 450
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    losses = []

    t_tr0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        bi = torch.randint(0, n_train, (32,), device=DEVICE)
        pred = model(x_tr[bi]) * oc_m
        tgt = y_tr[bi] * oc_m
        loss = F.mse_loss(pred, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 150 == 0 or step == 1:
            print(f"[laplace]   FNO2d step {step:3d}/{n_steps} | loss={loss.item():.6f}", flush=True)
    train_s = time.perf_counter() - t_tr0

    # Benchmark 32-step exact RK2 PDE vs 1-shot LAPLACE-FNO2d on 90 test states
    model.eval()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_p0 = time.perf_counter()
    eb, ub, vb = x_te[:, 0], x_te[:, 1], x_te[:, 2]
    eq_b = x_te[:, 3]
    for _ in range(substeps):
        eb, ub, vb = shallow_water_rk2_step(eb, ub, vb, eq_b, g128, dt)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    pde_ms = (time.perf_counter() - t_p0) * 1000.0

    with torch.no_grad():
        _ = model(x_te)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t_f0 = time.perf_counter()
        pred_te = model(x_te) * oc_m
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        fno_ms = (time.perf_counter() - t_f0) * 1000.0

    diff = pred_te - y_te
    rel_l2 = (torch.linalg.norm(diff.reshape(y_te.shape[0], -1), dim=-1) /
              torch.clamp(torch.linalg.norm(y_te.reshape(y_te.shape[0], -1), dim=-1), min=1e-6)).mean().item()
    eta_mae = (torch.abs(diff[:, 0]) * oc).sum().item() / max(oc.sum().item() * y_te.shape[0], 1.0)
    vel_mae = (torch.abs(diff[:, 1:]) * oc).sum().item() / max(oc.sum().item() * 2 * y_te.shape[0], 1.0)
    speedup = pde_ms / max(fno_ms, 1e-4)

    amph_amp = ((max_eta - min_eta) * 0.5 * oc).cpu().numpy().astype(np.float32)
    coastal_pred = pred_te[:, 0, cy_idx, cx_idx].cpu().numpy().astype(np.float32)

    torch.save({"state_dict": model.state_dict(), "width": 48, "m1": 12, "m2": 16}, OUT_DIR / "laplace_fno2d.pt")
    np.savez_compressed(
        OUT_DIR / "laplace_eval_data.npz",
        train_losses=np.array(losses, dtype=np.float32),
        amph_amp=amph_amp,
        land_mask=land.cpu().numpy().astype(np.float32),
        eta_true_ex=y_te[0, 0].cpu().numpy().astype(np.float32),
        eta_pred_ex=pred_te[0, 0].cpu().numpy().astype(np.float32),
        coastal_true=np.array(coastal_true, dtype=np.float32),
        coastal_pred=coastal_pred,
    )

    info = {
        "params": int(n_params),
        "train_samples": int(n_train),
        "test_samples": int(n_total - n_train),
        "steps": int(n_steps),
        "dataset_gen_s": round(gen_s, 2),
        "train_s": round(train_s, 2),
        "final_loss": round(losses[-1], 6),
        "rel_l2": round(rel_l2, 5),
        "eta_mae": round(eta_mae, 5),
        "vel_mae": round(vel_mae, 5),
        "pde_ms": round(pde_ms, 2),
        "fno_ms": round(fno_ms, 2),
        "speedup_x": round(speedup, 1),
    }
    print(f"[laplace] FNO2d done! relL2={rel_l2:.4f} eta_mae={eta_mae:.4f} | PDE={pde_ms:.1f}ms vs FNO={fno_ms:.2f}ms ({speedup:.1f}x)", flush=True)
    return info


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO & 4K OVERLAY
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_ocean_score_wav(path: Path, duration_s: float = 16.0, sr: int = 48000):
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(7)
    noise = rng.standard_normal(n)
    # Slow rolling low-pass ocean surf using cumulative moving average smoothing
    kernel = np.ones(48) / 48.0
    surf = np.convolve(noise, kernel, mode="same")
    swell = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * t / 4.2)) ** 1.6
    left = surf * swell * 0.42
    right = np.roll(surf, 600) * (0.25 + 0.75 * (0.5 + 0.5 * np.sin(2.0 * np.pi * (t + 0.5) / 4.2)) ** 1.6) * 0.42

    # Warm deep pelagic drone (D minor9 harmonic bed)
    for idx, f in enumerate([36.71, 73.42, 110.0, 146.83, 174.61, 220.0]):
        amp = 0.11 / (1.0 + 0.35 * idx)
        left += amp * np.sin(2.0 * np.pi * f * t)
        right += amp * np.sin(2.0 * np.pi * f * 1.0015 * t + 0.3)

    env = np.clip(t / 1.0, 0.0, 1.0) * np.clip((duration_s - t) / 1.5, 0.0, 1.0)
    left = np.tanh(left * env * 0.90)
    right = np.tanh(right * env * 0.90)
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
    patch = Image.fromarray(frame_u8[by0:by1, bx0:bx1].copy(), mode="RGB").convert("RGBA")
    overlay = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle([10, 8, 1278, 160], radius=16, fill=(5, 10, 22, 180), outline=(92, 214, 240, 175), width=2)
    draw.text((38, 24), f"PROJECT LAPLACE  ·  {act_text}", fill=(104, 228, 250, 255), font=f_kicker)
    draw.text((38, 62), title_text, fill=(248, 252, 255, 255), font=f_title)
    draw.text((38, 114), sub_text, fill=(196, 216, 238, 245), font=f_sub)
    frame_u8[by0:by1, bx0:bx1] = np.asarray(Image.alpha_composite(patch, overlay).convert("RGB"), dtype=np.uint8)

    tx0, ty0, tx1, ty1 = 3240, 2080, 3824, 2146
    tp = Image.fromarray(frame_u8[ty0:ty1, tx0:tx1].copy(), mode="RGB").convert("RGBA")
    to = Image.new("RGBA", tp.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(to)
    td.text((16, 18), f"CUDA SWE  ·  M2+S2  ·  t = {frame_idx/30.0:05.2f} s", fill=(224, 238, 252, 235), font=f_sub)
    frame_u8[ty0:ty1, tx0:tx1] = np.asarray(Image.alpha_composite(tp, to).convert("RGB"), dtype=np.uint8)


def main():
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[laplace] Starting PROJECT LAPLACE on {gpu_name} ({DEVICE})", flush=True)

    # High-res global grid for 4K poster & film
    grid = build_ocean_grid(nlon=512, nlat=256)
    eta = torch.zeros((256, 512), device=DEVICE)
    u = torch.zeros((256, 512), device=DEVICE)
    v = torch.zeros((256, 512), device=DEVICE)

    # Pre-flight 5-step sanity check (strictly CFL-safe: dt=0.0018 gives Courant ~0.27 at 512x256)
    for s in range(5):
        eta, u, v = shallow_water_rk2_step(eta, u, v, eq_tide(grid, 0.0, s * 0.02, 0.0), grid, 0.0018)
    assert torch.isfinite(eta).all() and torch.isfinite(u).all(), "SW pre-flight failed!"

    # Spin up ocean tides cleanly
    for s in range(360):
        eta, u, v = shallow_water_rk2_step(eta, u, v, eq_tide(grid, 0.0, s * 0.015, s * 0.002), grid, 0.0018)
    eta_max_abs = float(eta.abs().max().item())
    print(f"[laplace] Pre-flight & spin-up PASSED | eta range=[{eta.min().item():.3f}, {eta.max().item():.3f}] (max_abs={eta_max_abs:.3f})", flush=True)
    assert eta_max_abs < 1.5, f"Polar CFL clamp hit! eta_max_abs={eta_max_abs:.3f}"

    # ── EXP 1A: NATIVE 4K POSTER STILL ──
    t_still = time.perf_counter()
    eq_img = render_equirect_cuda(eta, grid, show_contours=True)
    eq_4k = F.interpolate(eq_img.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
    poster = Image.fromarray(tonemap_u8(eq_4k), mode="RGB")

    # Inset 3D sunlit rotating ocean globe bottom-right (lifted cleanly above timestamp)
    globe_t = render_3d_globe_cuda(eta, grid, 1080, 1080, cam_yaw=0.65, moon_ang=0.45, sun_ang=0.35)
    globe_pil = Image.fromarray(tonemap_u8(globe_t), mode="RGB")
    pd = ImageDraw.Draw(poster, "RGBA")
    pd.rounded_rectangle([2670, 960, 3780, 2070], radius=24, fill=(4, 8, 18, 225), outline=(104, 220, 248, 200), width=3)
    poster.paste(globe_pil, (2685, 975))

    p_u8 = np.asarray(poster).copy()
    stamp_4k_overlay_fast(
        p_u8,
        "NATIVE 4K GLOBAL TIDE PLATE",
        "LAPLACE SHALLOW-WATER OCEAN PDE",
        f"512x256 rotating sphere · Coriolis · M2+S2 forcing · {gpu_name}",
        frame_idx=0,
    )
    still_path = OUT_DIR / "laplace_tides_still_4k.png"
    Image.fromarray(p_u8, mode="RGB").save(still_path, "PNG")
    still_s = time.perf_counter() - t_still
    print(f"[laplace] Saved {still_path.name} ({still_path.stat().st_size:,} B) in {still_s:.1f}s", flush=True)

    # ── EXP 2: LAPLACE-FNO2d ──
    fno_info = run_fno2d_experiment()

    # ── EXP 1B: 3-ACT 4K UHD FILM (480 frames @ 30 fps = 16.0 s) ──
    wav_path = OUT_DIR / "laplace_ocean_score.wav"
    synthesize_ocean_score_wav(wav_path, duration_s=16.0, sr=48000)
    mp4_path = OUT_DIR / "laplace_tides_4k.mp4"
    ff_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "3840x2160", "-r", "30",
        "-i", "pipe:0", "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest", "-movflags", "+faststart",
        str(mp4_path),
    ]
    ff_proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert ff_proc.stdin is not None

    total_frames = 480
    contact_indices = [0, 90, 185, 275, 365, 475]
    contact_tiles = []
    t_anim = time.perf_counter()
    print("[laplace] Rendering 480 frames -> GPU bicubic 3840x2160 -> ffmpeg pipe...", flush=True)

    try:
        for f in range(total_frames):
            ma = 180 * 0.025 + f * 0.055
            sa = 180 * 0.003 + f * 0.009
            for _ in range(8):
                eta, u, v = shallow_water_rk2_step(eta, u, v, eq_tide(grid, 0.0, ma, sa), grid, 0.0018)

            if f < 160:
                u_t = f / 160.0
                g_rgb = render_3d_globe_cuda(eta, grid, 1280, 720, cam_yaw=0.4 + u_t * 2.2, moon_ang=ma, sun_ang=sa + 0.5)
                up = F.interpolate(g_rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT I  ·  3D LUNAR TIDAL GLOBE", "DYNAMIC M2 + S2 OCEAN BULGES", "Rotating sphere · Rayleigh glow · Orbiting Moon gravity vector"
            elif f < 320:
                e_rgb = render_equirect_cuda(eta, grid, show_contours=False)
                up = F.interpolate(e_rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT II  ·  AMPHIDROMIC WAVES", "CORIOLIS BASIN PROPAGATION", "512x256 shallow-water RK2 solver · Bathymetric drag & coastal surge"
            else:
                # Spring-tide syzygy amplification zoom on central ocean basin with contours
                e_rgb = render_equirect_cuda(eta * 1.45, grid, show_contours=True)
                u_z = (f - 320) / 160.0
                s_z = 0.72 - 0.16 * math.sin(u_z * math.pi)
                h, w, _ = e_rgb.shape
                ch, cw = int(h * s_z), int(w * s_z)
                y0 = (h - ch) // 2
                x0 = int((w - cw) * (0.35 + 0.25 * u_z))
                crop = e_rgb[y0:y0 + ch, x0:x0 + cw]
                up = F.interpolate(crop.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT III  ·  SPRING-TIDE SYZYGY", "CO-TIDAL CONTOUR AMPLIFICATION", "Lunar & solar phase alignment · Resonant coastal crests"

            frame_u8 = tonemap_u8(up)
            stamp_4k_overlay_fast(frame_u8, act_lbl, ttl_lbl, sub_lbl, f)
            ff_proc.stdin.write(frame_u8.tobytes())

            if f in contact_indices:
                tile = Image.fromarray(frame_u8, mode="RGB").resize((960, 540), resample=Image.Resampling.LANCZOS)
                td = ImageDraw.Draw(tile, "RGBA")
                td.rectangle([720, 0, 960, 38], fill=(6, 12, 24, 215))
                td.text((732, 8), f"F{f:03d}  t={f/30.0:.2f}s", fill=(104, 228, 250), font=load_font(20, bold=True))
                contact_tiles.append(tile)
            if (f + 1) % 30 == 0 or f == 0:
                el = time.perf_counter() - t_anim
                eta_s = (el / (f + 1)) * (total_frames - f - 1)
                print(f"[laplace]   frame {f+1:3d}/{total_frames} | elapsed={el:.1f}s | ETA={eta_s:.1f}s", flush=True)

        ff_proc.stdin.close()
        stderr_data = ff_proc.stderr.read().decode("utf-8", errors="replace") if ff_proc.stderr else ""
        rc = ff_proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rc={rc}: {stderr_data[-1000:]}")
    except Exception:
        if ff_proc.poll() is None:
            ff_proc.kill()
        raise

    sheet = Image.new("RGB", (960 * 3, 540 * 2), (5, 9, 18))
    for idx, tile in enumerate(contact_tiles):
        ri, ci = divmod(idx, 3)
        sheet.paste(tile, (ci * 960, ri * 540))
    sheet_path = OUT_DIR / "laplace_4k_contact_sheet.png"
    sheet.save(sheet_path, "PNG")

    total_s = time.perf_counter() - t_start
    summary = {
        "project": "PROJECT LAPLACE",
        "gpu_name": gpu_name,
        "film_resolution": "3840x2160 @ 30fps (16.0s, 480 frames)",
        "still_resolution": "3840x2160 (512x256 SWE + 3D globe inset)",
        "still_render_s": round(still_s, 2),
        "anim_render_s": round(time.perf_counter() - t_anim, 2),
        "total_wall_s": round(total_s, 2),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "still_bytes": int(still_path.stat().st_size),
        "fno2d": fno_info,
    }
    (OUT_DIR / "laplace_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[laplace] ALL DONE in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
