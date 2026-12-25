#!/usr/bin/env python3
"""
PROJECT POINCARÉ — Google Colab CUDA Worker
1) Chaos Theory & Strange Attractors (CUDA):
   - Native 4K 2x2 Chaos Gallery Poster: poincare_chaos_still_4k.png
     (Double-Pendulum FTLE Fractal, 3D Lorenz, 3D Aizawa, 3D Halvorsen)
   - 3-act 16s 30fps 4K UHD film: poincare_chaos_4k.mp4 (480 frames + harmonic cello/bell score)
   - 6-frame contact sheet: poincare_4k_contact_sheet.png
2) POINCARE-HNN vs Baseline MLP-ODE on 2D Chaotic Hénon–Heiles Hamiltonian:
   - Symplectic Hamiltonian Neural Network conserving energy over 400 RK4 steps
   - poincare_hnn.pt, poincare_eval_data.npz, poincare_colab_summary.json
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

OUT_DIR = Path("/content/poincare_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_font(size: int, bold: bool = False):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def tonemap_u8(img_t: torch.Tensor) -> np.ndarray:
    return (torch.clamp(img_t, 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# DOUBLE-PENDULUM RK4 & FTLE LYAPUNOV FRACTAL (CUDA)
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def dp_deriv(t1, w1, t2, w2, g: float = 9.81):
    dt = t1 - t2
    sin_d = torch.sin(dt)
    cos_d = torch.cos(dt)
    denom = 2.0 - cos_d * cos_d  # m1 = m2 = 1, l1 = l2 = 1
    dw1 = (-g * (3.0 * torch.sin(t1)) - g * torch.sin(t1 - 2.0 * t2)
           - 2.0 * sin_d * (w2 * w2 + w1 * w1 * cos_d)) / (2.0 * denom)
    dw2 = (2.0 * sin_d * (2.0 * w1 * w1 + 2.0 * g * torch.cos(t1) + w2 * w2 * cos_d)) / (2.0 * denom)
    return w1, dw1, w2, dw2


@torch.no_grad()
def dp_rk4_step(t1, w1, t2, w2, dt: float):
    k1_t1, k1_w1, k1_t2, k1_w2 = dp_deriv(t1, w1, t2, w2)
    k2_t1, k2_w1, k2_t2, k2_w2 = dp_deriv(t1 + 0.5 * dt * k1_t1, w1 + 0.5 * dt * k1_w1, t2 + 0.5 * dt * k1_t2, w2 + 0.5 * dt * k1_w2)
    k3_t1, k3_w1, k3_t2, k3_w2 = dp_deriv(t1 + 0.5 * dt * k2_t1, w1 + 0.5 * dt * k2_w1, t2 + 0.5 * dt * k2_t2, w2 + 0.5 * dt * k2_w2)
    k4_t1, k4_w1, k4_t2, k4_w2 = dp_deriv(t1 + dt * k3_t1, w1 + dt * k3_w1, t2 + dt * k3_t2, w2 + dt * k3_w2)
    c = dt / 6.0
    t1n = t1 + c * (k1_t1 + 2.0 * k2_t1 + 2.0 * k3_t1 + k4_t1)
    w1n = w1 + c * (k1_w1 + 2.0 * k2_w1 + 2.0 * k3_w1 + k4_w1)
    t2n = t2 + c * (k1_t2 + 2.0 * k2_t2 + 2.0 * k3_t2 + k4_t2)
    w2n = w2 + c * (k1_w2 + 2.0 * k2_w2 + 2.0 * k3_w2 + k4_w2)
    return t1n, w1n, t2n, w2n


def ftle_palette(ftle: torch.Tensor) -> torch.Tensor:
    """Obsidian -> deep sapphire KAM islands -> violet -> crimson -> blazing gold chaos."""
    s = torch.clamp(ftle, 0.0, 1.0)
    # Piecewise smooth plasma/chaos ramp
    r = torch.clamp(0.02 + 0.35 * torch.clamp(s * 2.2 - 0.15, 0.0, 1.0) ** 1.3
                    + 0.72 * torch.clamp((s - 0.42) / 0.58, 0.0, 1.0) ** 0.95, 0.0, 1.0)
    g = torch.clamp(0.03 + 0.34 * torch.sin(torch.clamp(s / 0.55, 0.0, 1.0) * math.pi) ** 1.1 * 0.65
                    + 0.88 * torch.clamp((s - 0.56) / 0.44, 0.0, 1.0) ** 1.4, 0.0, 1.0)
    b = torch.clamp(0.08 + 0.66 * torch.sin(torch.clamp(s / 0.72, 0.0, 1.0) * math.pi) ** 0.85
                    + 0.12 * torch.clamp((s - 0.82) / 0.18, 0.0, 1.0), 0.0, 1.0)
    return torch.stack([r, g, b], dim=-1)


@torch.no_grad()
def compute_dp_ftle_still(h: int = 540, w: int = 960, steps: int = 480, dt: float = 0.025) -> torch.Tensor:
    ys = torch.linspace(-math.pi, math.pi, h, device=DEVICE)
    xs = torch.linspace(-math.pi, math.pi, w, device=DEVICE)
    t2_0, t1_0 = torch.meshgrid(ys, xs, indexing="ij")
    eps = 1e-5
    t1a, w1a, t2a, w2a = t1_0.clone(), torch.zeros_like(t1_0), t2_0.clone(), torch.zeros_like(t2_0)
    t1b, w1b, t2b, w2b = t1_0 + eps, torch.zeros_like(t1_0), t2_0 + eps, torch.zeros_like(t2_0)
    d0 = eps * math.sqrt(2.0)

    # Accumulate finite-time Lyapunov exponent with gentle periodic renormalization
    log_sum = torch.zeros_like(t1_0)
    renorm_every = 16
    for s in range(1, steps + 1):
        t1a, w1a, t2a, w2a = dp_rk4_step(t1a, w1a, t2a, w2a, dt)
        t1b, w1b, t2b, w2b = dp_rk4_step(t1b, w1b, t2b, w2b, dt)
        if s % renorm_every == 0:
            dt1 = t1b - t1a
            dt2 = t2b - t2a
            dw1 = w1b - w1a
            dw2 = w2b - w2a
            dist = torch.sqrt(dt1 * dt1 + dt2 * dt2 + dw1 * dw1 + dw2 * dw2 + 1e-18)
            ratio = torch.clamp(dist / d0, min=1e-6)
            log_sum = log_sum + torch.log(ratio)
            inv = d0 / torch.clamp(dist, min=1e-12)
            t1b = t1a + dt1 * inv
            t2b = t2a + dt2 * inv
            w1b = w1a + dw1 * inv
            w2b = w2a + dw2 * inv

    ftle = log_sum / (steps * dt)
    lo = torch.quantile(ftle.reshape(-1), 0.04)
    hi = torch.quantile(ftle.reshape(-1), 0.985)
    norm_f = torch.clamp((ftle - lo) / torch.clamp(hi - lo, min=1e-4), 0.0, 1.0)
    return ftle_palette(norm_f)


# ─────────────────────────────────────────────────────────────────────────────
# 3D STRANGE ATTRACTORS (LORENZ, AIZAWA, HALVORSEN) — HDR DENSITY SPLATTER
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def rk4_attractor_step(p: torch.Tensor, kind: str, dt: float) -> tuple[torch.Tensor, torch.Tensor]:
    def f(x):
        u, v, w = x[:, 0], x[:, 1], x[:, 2]
        if kind == "lorenz":
            du = 10.0 * (v - u)
            dv = u * (28.0 - w) - v
            dw = u * v - (8.0 / 3.0) * w
        elif kind == "aizawa":
            a, b, c, d, e, ff = 0.95, 0.7, 0.6, 3.5, 0.25, 0.1
            du = (w - b) * u - d * v
            dv = d * u + (w - b) * v
            dw = c + a * w - (w ** 3) / 3.0 - (u * u + v * v) * (1.0 + e * w) + ff * w * (u ** 3)
        else:  # halvorsen
            a = 1.89
            du = -a * u - 4.0 * v - 4.0 * w - v * v
            dv = -a * v - 4.0 * w - 4.0 * u - w * w
            dw = -a * w - 4.0 * u - 4.0 * v - u * u
        return torch.stack([du, dv, dw], dim=-1)

    k1 = f(p)
    k2 = f(p + 0.5 * dt * k1)
    k3 = f(p + 0.5 * dt * k2)
    k4 = f(p + dt * k3)
    return p + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), torch.linalg.norm(k1, dim=-1)


@torch.no_grad()
def generate_attractor_cloud(kind: str, n_traj: int = 80000, n_steps: int = 600, stride: int = 4) -> tuple[np.ndarray | torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(42 if kind == "lorenz" else (99 if kind == "aizawa" else 137))
    if kind == "lorenz":
        p = torch.randn((n_traj, 3), device=DEVICE, generator=g) * torch.tensor([6.0, 6.0, 6.0], device=DEVICE) + torch.tensor([0.0, 0.0, 25.0], device=DEVICE)
        dt = 0.008
        warm = 180
    elif kind == "aizawa":
        p = torch.randn((n_traj, 3), device=DEVICE, generator=g) * 0.25 + torch.tensor([0.1, 0.0, 0.0], device=DEVICE)
        dt = 0.014
        warm = 200
    else:
        p = torch.randn((n_traj, 3), device=DEVICE, generator=g) * 1.4 + torch.tensor([-1.48, -1.51, 2.04], device=DEVICE)
        dt = 0.0055
        warm = 200

    for _ in range(warm):
        p, _ = rk4_attractor_step(p, kind, dt)
        p = torch.clamp(p, -80.0, 80.0)

    pts_list = []
    spd_list = []
    for s in range(n_steps):
        p, sp = rk4_attractor_step(p, kind, dt)
        if s % stride == 0:
            # Keep finite bounded points only
            ok = torch.isfinite(p).all(dim=-1) & (p.abs().max(dim=-1).values < 60.0)
            pts_list.append(p[ok])
            spd_list.append(sp[ok])
    pts = torch.cat(pts_list, dim=0)
    spd = torch.cat(spd_list, dim=0)
    # Center & normalize radius to ~1.0
    center = pts.mean(dim=0, keepdim=True)
    pts = pts - center
    scale = torch.quantile(torch.linalg.norm(pts, dim=-1), 0.96).clamp(min=1e-4)
    pts = pts / scale
    spd_n = torch.clamp(spd / torch.quantile(spd, 0.96).clamp(min=1e-4), 0.0, 1.0)
    return pts, spd_n


@torch.no_grad()
def splat_cloud_hdr(pts: torch.Tensor, spd: torch.Tensor, h: int, w: int, yaw: float, pitch: float, zoom: float,
                    col_lo: tuple, col_hi: tuple, exposure: float = 0.85) -> torch.Tensor:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    x1 = cy * x + sy * z
    z1 = -sy * x + cy * z
    y2 = cp * y - sp * z1
    z2 = sp * y + cp * z1

    persp = 3.2 / torch.clamp(3.2 + z2, min=0.6)
    aspect = w / float(h)
    sx = ((x1 * persp * zoom / aspect) * 0.48 + 0.5) * w
    sy_p = (0.5 - (y2 * persp * zoom) * 0.48) * h
    ix = sx.to(torch.int64)
    iy = sy_p.to(torch.int64)
    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
    idx = iy[ok] * w + ix[ok]
    wt = (0.5 + 0.5 * persp[ok])

    dens = torch.zeros(h * w, device=DEVICE, dtype=torch.float32)
    s_acc = torch.zeros(h * w, device=DEVICE, dtype=torch.float32)
    dens.scatter_add_(0, idx, wt)
    s_acc.scatter_add_(0, idx, wt * spd[ok])

    dens = dens.view(h, w)
    s_avg = (s_acc.view(h, w)) / torch.clamp(dens, min=1e-4)

    # Subtle 3-tap bloom glow on GPU
    d_in = dens.unsqueeze(0).unsqueeze(0)
    glow = F.avg_pool2d(d_in, kernel_size=5, stride=1, padding=2)
    glow2 = F.avg_pool2d(glow, kernel_size=9, stride=1, padding=4)
    d_mix = torch.log1p((dens + 0.55 * glow.squeeze() + 0.45 * glow2.squeeze()) * exposure)
    d_norm = d_mix / torch.quantile(d_mix[d_mix > 0.01], 0.996).clamp(min=0.5) if (d_mix > 0.01).any() else d_mix
    d_norm = torch.clamp(d_norm, 0.0, 1.35)

    c0 = torch.tensor(col_lo, device=DEVICE, dtype=torch.float32).view(1, 1, 3)
    c1 = torch.tensor(col_hi, device=DEVICE, dtype=torch.float32).view(1, 1, 3)
    mix_c = c0 * (1.0 - s_avg.unsqueeze(-1)) + c1 * s_avg.unsqueeze(-1)
    bg = torch.tensor([0.015, 0.022, 0.045], device=DEVICE).view(1, 1, 3)
    # Soft white-hot core tint on brightest ridges
    core = torch.clamp((d_norm - 0.72) / 0.63, 0.0, 1.0).unsqueeze(-1)
    rgb = bg + mix_c * (d_norm.unsqueeze(-1) ** 1.08) + core * torch.tensor([0.85, 0.88, 0.95], device=DEVICE) * 0.55
    return torch.clamp(rgb, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# EXP 2: POINCARE-HNN vs MLP-ODE ON 2D CHAOTIC HÉNON–HEILES HAMILTONIAN
# ─────────────────────────────────────────────────────────────────────────────

def henon_heiles_energy(z: torch.Tensor) -> torch.Tensor:
    x, y, px, py = z[..., 0], z[..., 1], z[..., 2], z[..., 3]
    return 0.5 * (px * px + py * py + x * x + y * y) + x * x * y - (1.0 / 3.0) * y * y * y


def henon_heiles_deriv(z: torch.Tensor) -> torch.Tensor:
    x, y, px, py = z[..., 0], z[..., 1], z[..., 2], z[..., 3]
    dx = px
    dy = py
    dpx = -x - 2.0 * x * y
    dpy = -y - x * x + y * y
    return torch.stack([dx, dy, dpx, dpy], dim=-1)


def rk4_step_fn(z: torch.Tensor, dt: float, fn) -> torch.Tensor:
    k1 = fn(z)
    k2 = fn(z + 0.5 * dt * k1)
    k3 = fn(z + 0.5 * dt * k2)
    k4 = fn(z + dt * k3)
    return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def sample_hh_states(n: int, seed: int = 123, e_lo: float = 0.02, e_hi: float = 0.145) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n:
        batch = rng.uniform(-0.55, 0.55, size=(n, 4)).astype(np.float32)
        x, y, px, py = batch[:, 0], batch[:, 1], batch[:, 2], batch[:, 3]
        v = 0.5 * (x * x + y * y) + x * x * y - (1.0 / 3.0) * y * y * y
        e = 0.5 * (px * px + py * py) + v
        # Keep strictly inside the bounded triangle well (y > -0.5, inside escape contour)
        ok = (e >= e_lo) & (e <= e_hi) & (y > -0.45) & (y < 0.72) & ((x * x + y * y) < 0.52)
        if np.any(ok):
            pts.extend(batch[ok])
    return torch.tensor(np.array(pts[:n], dtype=np.float32), device=DEVICE)


class HNNNet(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1),
        )

    def hamiltonian(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)

    def deriv(self, z: torch.Tensor, create_graph: bool = True) -> torch.Tensor:
        with torch.enable_grad():
            zr = z if z.requires_grad else z.detach().requires_grad_(True)
            h_val = self.hamiltonian(zr)
            grad = torch.autograd.grad(h_val.sum(), zr, create_graph=create_graph, retain_graph=create_graph)[0]
            # Symplectic J * grad(H): dq/dt = +dH/dp, dp/dt = -dH/dq
            return torch.stack([grad[..., 2], grad[..., 3], -grad[..., 0], -grad[..., 1]], dim=-1)


class BaselineMLPODE(nn.Module):
    def __init__(self, width: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 4),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def run_hnn_experiment() -> dict:
    print("[poincare] === EXP 2: POINCARE-HNN vs MLP-ODE (Hénon–Heiles Chaos) ===", flush=True)
    torch.manual_seed(42)
    z_tr = sample_hh_states(16000, seed=42)
    dz_tr = henon_heiles_deriv(z_tr)
    z_val = sample_hh_states(2000, seed=777)
    dz_val = henon_heiles_deriv(z_val)

    hnn = HNNNet(width=128).to(DEVICE)
    mlp = BaselineMLPODE(width=128).to(DEVICE)
    p_hnn = sum(p.numel() for p in hnn.parameters())
    p_mlp = sum(p.numel() for p in mlp.parameters())

    n_steps = 1200
    bs = 512
    opt_h = torch.optim.AdamW(hnn.parameters(), lr=3e-3, weight_decay=1e-6)
    opt_m = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-6)
    sch_h = torch.optim.lr_scheduler.CosineAnnealingLR(opt_h, T_max=n_steps, eta_min=1e-4)
    sch_m = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=n_steps, eta_min=1e-4)

    losses_h, losses_m = [], []
    t0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        bi = torch.randint(0, z_tr.shape[0], (bs,), device=DEVICE)
        zb = z_tr[bi].detach().requires_grad_(True)
        yb = dz_tr[bi]

        ph = hnn.deriv(zb, create_graph=True)
        lh = F.mse_loss(ph, yb)
        opt_h.zero_grad(set_to_none=True)
        lh.backward()
        opt_h.step()
        sch_h.step()
        losses_h.append(float(lh.item()))

        pm = mlp(z_tr[bi])
        lm = F.mse_loss(pm, yb)
        opt_m.zero_grad(set_to_none=True)
        lm.backward()
        opt_m.step()
        sch_m.step()
        losses_m.append(float(lm.item()))

        if step % 300 == 0 or step == 1:
            print(f"[poincare]   step {step:4d}/{n_steps} | HNN loss={lh.item():.3e} | MLP loss={lm.item():.3e}", flush=True)
    train_s = time.perf_counter() - t0

    # Vector-field validation R^2 & MSE
    hnn.eval(); mlp.eval()
    with torch.enable_grad():
        pred_h_val = hnn.deriv(z_val.detach().requires_grad_(True), create_graph=False).detach()
    with torch.no_grad():
        pred_m_val = mlp(z_val)
    var_val = float(dz_val.var().item())
    mse_h = float(F.mse_loss(pred_h_val, dz_val).item())
    mse_m = float(F.mse_loss(pred_m_val, dz_val).item())
    r2_h = 1.0 - mse_h / max(var_val, 1e-12)
    r2_m = 1.0 - mse_m / max(var_val, 1e-12)

    # 400-step long-horizon rollout (T = 20.0) on 200 unseen chaotic-regime initial states
    n_test = 200
    n_roll = 400
    dt = 0.05
    z0_test = sample_hh_states(n_test, seed=2026, e_lo=0.06, e_hi=0.125)
    e0 = henon_heiles_energy(z0_test)

    drift_exact = np.zeros(n_roll + 1, dtype=np.float32)
    drift_hnn = np.zeros(n_roll + 1, dtype=np.float32)
    drift_mlp = np.zeros(n_roll + 1, dtype=np.float32)

    ze, zh, zm = z0_test.clone(), z0_test.clone(), z0_test.clone()
    traj_true = [ze[0].detach().cpu().numpy()]
    traj_hnn = [zh[0].detach().cpu().numpy()]
    traj_mlp = [zm[0].detach().cpu().numpy()]

    def hnn_eval_fn(zt: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            return hnn.deriv(zt.detach().requires_grad_(True), create_graph=False).detach()

    for s in range(1, n_roll + 1):
        with torch.no_grad():
            ze = rk4_step_fn(ze, dt, henon_heiles_deriv)
            zm = rk4_step_fn(zm, dt, mlp)
        zh = rk4_step_fn(zh, dt, hnn_eval_fn)

        de = (torch.abs(henon_heiles_energy(ze) - e0) / torch.clamp(e0, min=1e-4)).median().item()
        dh = (torch.abs(henon_heiles_energy(zh) - e0) / torch.clamp(e0, min=1e-4)).median().item()
        dm = (torch.abs(henon_heiles_energy(zm) - e0) / torch.clamp(e0, min=1e-4)).median().item()
        drift_exact[s] = de
        drift_hnn[s] = dh
        drift_mlp[s] = dm
        traj_true.append(ze[0].detach().cpu().numpy())
        traj_hnn.append(zh[0].detach().cpu().numpy())
        traj_mlp.append(zm[0].detach().cpu().numpy())

    final_drift_e = float(drift_exact[-1])
    final_drift_h = float(drift_hnn[-1])
    final_drift_m = float(drift_mlp[-1])
    gain_x = final_drift_m / max(final_drift_h, 1e-9)

    torch.save({
        "hnn_state_dict": hnn.state_dict(),
        "mlp_state_dict": mlp.state_dict(),
        "width": 128,
    }, OUT_DIR / "poincare_hnn.pt")
    np.savez_compressed(
        OUT_DIR / "poincare_eval_data.npz",
        train_losses_hnn=np.array(losses_h, dtype=np.float32),
        train_losses_mlp=np.array(losses_m, dtype=np.float32),
        drift_exact=drift_exact,
        drift_hnn=drift_hnn,
        drift_mlp=drift_mlp,
        traj_true=np.array(traj_true, dtype=np.float32),
        traj_hnn=np.array(traj_hnn, dtype=np.float32),
        traj_mlp=np.array(traj_mlp, dtype=np.float32),
    )

    info = {
        "hnn_params": int(p_hnn),
        "mlp_params": int(p_mlp),
        "train_samples": 16000,
        "test_rollouts": int(n_test),
        "rollout_steps": int(n_roll),
        "steps": int(n_steps),
        "train_s": round(train_s, 2),
        "hnn_val_mse": round(mse_h, 7),
        "mlp_val_mse": round(mse_m, 7),
        "hnn_r2_pct": round(r2_h * 100.0, 4),
        "mlp_r2_pct": round(r2_m * 100.0, 4),
        "exact_drift_pct": round(final_drift_e * 100.0, 6),
        "hnn_drift_pct": round(final_drift_h * 100.0, 4),
        "mlp_drift_pct": round(final_drift_m * 100.0, 4),
        "energy_gain_x": round(gain_x, 1),
    }
    print(f"[poincare] HNN done! R2={info['hnn_r2_pct']:.3f}% vs {info['mlp_r2_pct']:.3f}% | "
          f"400-step drift: HNN={info['hnn_drift_pct']:.3f}% vs MLP={info['mlp_drift_pct']:.3f}% ({gain_x:.1f}x better!)", flush=True)
    return info


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO & CRISP RGBA 4K OVERLAYS
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_chaos_score_wav(path: Path, duration_s: float = 16.0, sr: int = 48000):
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    chords = [
        (0.0, 5.6, [55.0, 110.0, 164.81, 220.0, 261.63]),    # A minor
        (5.3, 10.9, [65.41, 130.81, 196.0, 246.94, 329.63]), # C maj7
        (10.5, 16.0, [73.42, 146.83, 220.0, 261.63, 349.23]) # D min7
    ]
    L = np.zeros(n); R = np.zeros(n)
    for t0, t1, fs in chords:
        env = (np.clip((t - t0) / 0.8, 0, 1) * np.clip((t1 - t) / 1.1, 0, 1)) ** 1.35
        for i, f in enumerate(fs):
            a = 0.12 / (1.0 + 0.32 * i)
            L += a * env * (np.sin(2 * np.pi * f * t) + 0.22 * np.sin(4 * np.pi * f * 1.0012 * t))
            R += a * env * (np.sin(2 * np.pi * f * 1.0018 * t + 0.3) + 0.22 * np.sin(4 * np.pi * f * t + 0.2))
    # Subtle golden crystalline bell arpeggio triggered at chaotic phase intervals
    bell_freqs = [440.0, 523.25, 659.25, 783.99, 880.0, 659.25]
    for k in range(20):
        tk = k * 0.78 + 0.2
        dt = np.maximum(t - tk, 0.0)
        mask = (t >= tk) & (t < tk + 2.2)
        bf = bell_freqs[k % len(bell_freqs)]
        b_env = np.exp(-dt * 2.6) * mask
        pan = 0.35 + 0.65 * ((k % 3) / 2.0)
        bell = 0.065 * b_env * (np.sin(2 * np.pi * bf * dt) + 0.3 * np.sin(2 * np.pi * bf * 2.002 * dt))
        L += bell * (1.0 - 0.5 * pan)
        R += bell * (0.5 + 0.5 * pan)
    me = np.clip(t / 0.9, 0, 1) * np.clip((duration_s - t) / 1.5, 0, 1)
    L = np.tanh(L * me * 0.88); R = np.tanh(R * me * 0.88)
    pcm = np.stack([np.clip(L * 30000, -32767, 32767), np.clip(R * 30000, -32767, 32767)], axis=1).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())


def stamp_4k_overlay_fast(frame_u8: np.ndarray, act_text: str, title_text: str, sub_text: str, frame_idx: int) -> None:
    fk, ft, fs = load_font(26, True), load_font(42, True), load_font(23)
    bx0, by0, bx1, by1 = 42, 38, 1360, 210
    patch = Image.fromarray(frame_u8[by0:by1, bx0:bx1].copy(), "RGB").convert("RGBA")
    ov = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([10, 8, 1298, 160], radius=16, fill=(6, 10, 22, 185), outline=(244, 186, 92, 180), width=2)
    d.text((38, 24), f"PROJECT POINCARÉ  ·  {act_text}", fill=(252, 198, 108, 255), font=fk)
    d.text((38, 62), title_text, fill=(248, 250, 255, 255), font=ft)
    d.text((38, 114), sub_text, fill=(198, 214, 238, 245), font=fs)
    frame_u8[by0:by1, bx0:bx1] = np.asarray(Image.alpha_composite(patch, ov).convert("RGB"), dtype=np.uint8)

    tx0, ty0, tx1, ty1 = 3240, 2080, 3824, 2146
    tp = Image.fromarray(frame_u8[ty0:ty1, tx0:tx1].copy(), "RGB").convert("RGBA")
    to = Image.new("RGBA", tp.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(to)
    td.text((16, 18), f"CUDA RK4  ·  Chaos Lab  ·  t = {frame_idx/30.0:05.2f} s", fill=(224, 236, 252, 235), font=fs)
    frame_u8[ty0:ty1, tx0:tx1] = np.asarray(Image.alpha_composite(tp, to).convert("RGB"), dtype=np.uint8)


def main():
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[poincare] Starting PROJECT POINCARÉ on {gpu_name} ({DEVICE})", flush=True)

    # ── EXP 1A: NATIVE 4K 2x2 CHAOS GALLERY POSTER ──
    t_still = time.perf_counter()
    dp_img = compute_dp_ftle_still(h=540, w=960, steps=480, dt=0.025)
    print("[poincare]   FTLE fractal done!", flush=True)
    pts_lor, spd_lor = generate_attractor_cloud("lorenz", n_traj=65000, n_steps=560, stride=4)
    lor_img = splat_cloud_hdr(pts_lor, spd_lor, 540, 960, yaw=0.52, pitch=0.38, zoom=0.92,
                              col_lo=(0.14, 0.72, 1.0), col_hi=(1.0, 0.68, 0.18), exposure=0.55)
    pts_aiz, spd_aiz = generate_attractor_cloud("aizawa", n_traj=55000, n_steps=560, stride=4)
    aiz_img = splat_cloud_hdr(pts_aiz, spd_aiz, 540, 960, yaw=0.45, pitch=0.52, zoom=0.95,
                              col_lo=(0.35, 0.42, 1.0), col_hi=(1.0, 0.45, 0.25), exposure=0.55)
    pts_hal, spd_hal = generate_attractor_cloud("halvorsen", n_traj=55000, n_steps=520, stride=4)
    hal_img = splat_cloud_hdr(pts_hal, spd_hal, 540, 960, yaw=0.78, pitch=0.58, zoom=0.92,
                              col_lo=(0.10, 0.88, 0.68), col_hi=(1.0, 0.36, 0.64), exposure=0.55)

    quads = [
        (0, 0, dp_img, "DOUBLE-PENDULUM FTLE FRACTAL", "518,400 RK4 pendulums · KAM islands vs. golden chaos"),
        (1, 0, lor_img, "3D LORENZ STRANGE ATTRACTOR", "σ=10, ρ=28, β=8/3 · HDR density-speed projection"),
        (0, 1, aiz_img, "3D AIZAWA TORUS-CHAOS ATTRACTOR", "Torus-breaking nonlinear manifold · 55k trajectories"),
        (1, 1, hal_img, "3D HALVORSEN SYMMETRIC ATTRACTOR", "Cyclic 3-wing strange attractor · a=1.89"),
    ]
    poster = Image.new("RGB", (3840, 2160), (5, 9, 18))
    fqt, fqs = load_font(36, True), load_font(22)
    for qx, qy, img_t, title, sub in quads:
        tile_t = F.interpolate(img_t.permute(2, 0, 1).unsqueeze(0), size=(1080, 1920), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
        tile = Image.fromarray(tonemap_u8(tile_t), "RGB").convert("RGBA")
        ov = Image.new("RGBA", tile.size, (0, 0, 0, 0))
        td = ImageDraw.Draw(ov)
        td.rounded_rectangle([28, 24, 900, 118], radius=14, fill=(6, 10, 20, 190), outline=(244, 186, 92, 180), width=2)
        td.text((52, 36), title, fill=(248, 250, 255, 255), font=fqt)
        td.text((52, 82), sub, fill=(252, 206, 128, 255), font=fqs)
        tile = Image.alpha_composite(tile, ov).convert("RGB")
        poster.paste(tile, (qx * 1920, qy * 1080))
    pd = ImageDraw.Draw(poster)
    pd.line([(1920, 0), (1920, 2160)], fill=(244, 186, 92), width=3)
    pd.line([(0, 1080), (3840, 1080)], fill=(244, 186, 92), width=3)
    still_path = OUT_DIR / "poincare_chaos_still_4k.png"
    poster.save(still_path, "PNG")
    still_s = time.perf_counter() - t_still
    print(f"[poincare] Saved {still_path.name} ({still_path.stat().st_size:,} B) in {still_s:.1f}s", flush=True)

    # ── EXP 2: POINCARE-HNN vs MLP-ODE ──
    hnn_info = run_hnn_experiment()

    # ── EXP 1B: 3-ACT 4K UHD FILM (480 frames @ 30fps = 16.0s) ──
    wav_path = OUT_DIR / "poincare_chaos_score.wav"
    synthesize_chaos_score_wav(wav_path, duration_s=16.0, sr=48000)
    mp4_path = OUT_DIR / "poincare_chaos_4k.mp4"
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

    # Live Act I state: 512x288 double-pendulum field evolving in real time
    dh, dw = 288, 512
    ys = torch.linspace(-math.pi, math.pi, dh, device=DEVICE)
    xs = torch.linspace(-math.pi, math.pi, dw, device=DEVICE)
    t2_0, t1_0 = torch.meshgrid(ys, xs, indexing="ij")
    eps = 1e-5
    d0 = eps * math.sqrt(2.0)
    t1a, w1a, t2a, w2a = t1_0.clone(), torch.zeros_like(t1_0), t2_0.clone(), torch.zeros_like(t2_0)
    t1b, w1b, t2b, w2b = t1_0 + eps, torch.zeros_like(t1_0), t2_0 + eps, torch.zeros_like(t2_0)
    log_sum = torch.zeros_like(t1_0)

    total_frames = 480
    contact_indices = [30, 120, 200, 290, 370, 465]
    contact_tiles = []
    t_anim = time.perf_counter()
    print("[poincare] Rendering 480 frames -> GPU bicubic 3840x2160 -> ffmpeg pipe...", flush=True)

    try:
        for f in range(total_frames):
            if f < 160:
                for s in range(3):
                    t1a, w1a, t2a, w2a = dp_rk4_step(t1a, w1a, t2a, w2a, 0.025)
                    t1b, w1b, t2b, w2b = dp_rk4_step(t1b, w1b, t2b, w2b, 0.025)
                    dt1, dt2, dw1, dw2 = t1b - t1a, t2b - t2a, w1b - w1a, w2b - w2a
                    dist = torch.sqrt(dt1 * dt1 + dt2 * dt2 + dw1 * dw1 + dw2 * dw2 + 1e-18)
                    if s == 2:
                        log_sum = log_sum + torch.log(torch.clamp(dist / d0, min=1e-6))
                        inv = d0 / torch.clamp(dist, min=1e-12)
                        t1b, t2b = t1a + dt1 * inv, t2a + dt2 * inv
                        w1b, w2b = w1a + dw1 * inv, w2a + dw2 * inv
                ftle = log_sum / max((f + 1) * 3 * 0.025, 0.05)
                hi = torch.quantile(ftle.reshape(-1), 0.985).clamp(min=0.35)
                rgb = ftle_palette(torch.clamp(ftle / hi, 0.0, 1.0))
                up = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT I  ·  LYAPUNOV FRACTAL", "CRYSTALLINE ORDER  →  CHAOS", "147,456 twin RK4 double pendulums · Live FTLE divergence map"
            elif f < 320:
                u = (f - 160) / 160.0
                yaw = 0.25 + u * math.pi * 1.45
                pitch = 0.25 + 0.30 * math.sin(u * math.pi)
                rgb = splat_cloud_hdr(pts_lor, spd_lor, 720, 1280, yaw, pitch, 0.94 + 0.08 * math.sin(u * math.pi),
                                      col_lo=(0.14, 0.72, 1.0), col_hi=(1.0, 0.68, 0.18), exposure=0.52)
                up = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT II  ·  LORENZ ATTRACTOR", "SENSITIVE DEPENDENCE IN 3D", "σ=10, ρ=28, β=8/3 · Orbiting HDR density-speed cloud"
            else:
                u = (f - 320) / 160.0
                if u < 0.5:
                    t_a = u * 2.0
                    rgb = splat_cloud_hdr(pts_aiz, spd_aiz, 720, 1280, 0.3 + t_a * math.pi * 1.1, 0.42 + 0.22 * math.sin(t_a * math.pi), 0.95,
                                          col_lo=(0.35, 0.42, 1.0), col_hi=(1.0, 0.45, 0.25), exposure=0.52)
                    act_lbl, ttl_lbl, sub_lbl = "ACT III  ·  AIZAWA MANIFOLD", "TORUS-BREAKING STRANGE ATTRACTOR", "Nonlinear phase-space flow · 55k CUDA RK4 trajectories"
                else:
                    t_h = (u - 0.5) * 2.0
                    rgb = splat_cloud_hdr(pts_hal, spd_hal, 720, 1280, 0.4 + t_h * math.pi * 1.2, 0.50 + 0.22 * math.cos(t_h * math.pi), 0.94,
                                          col_lo=(0.10, 0.88, 0.68), col_hi=(1.0, 0.36, 0.64), exposure=0.52)
                    act_lbl, ttl_lbl, sub_lbl = "ACT III  ·  HALVORSEN MANIFOLD", "CYCLICALLY SYMMETRIC CHAOS", "3-wing strange attractor · a=1.89 · Orbiting HDR cloud"
                up = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)

            frame_u8 = tonemap_u8(up)
            stamp_4k_overlay_fast(frame_u8, act_lbl, ttl_lbl, sub_lbl, f)
            ff_proc.stdin.write(frame_u8.tobytes())

            if f in contact_indices:
                tile = Image.fromarray(frame_u8, "RGB").resize((960, 540), resample=Image.Resampling.LANCZOS)
                td = ImageDraw.Draw(tile, "RGBA")
                td.rectangle([720, 0, 960, 38], fill=(6, 10, 22, 220))
                td.text((732, 8), f"F{f:03d}  t={f/30.0:.2f}s", fill=(252, 198, 108), font=load_font(20, True))
                contact_tiles.append(tile)
            if (f + 1) % 30 == 0 or f == 0:
                el = time.perf_counter() - t_anim
                eta_s = (el / (f + 1)) * (total_frames - f - 1)
                print(f"[poincare]   frame {f+1:3d}/{total_frames} | elapsed={el:.1f}s | ETA={eta_s:.1f}s", flush=True)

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
    sheet_path = OUT_DIR / "poincare_4k_contact_sheet.png"
    sheet.save(sheet_path, "PNG")

    total_s = time.perf_counter() - t_start
    summary = {
        "project": "PROJECT POINCARE",
        "gpu_name": gpu_name,
        "film_resolution": "3840x2160 @ 30fps (16.0s, 480 frames)",
        "still_resolution": "3840x2160 (2x2 Chaos & Strange Attractor gallery)",
        "still_render_s": round(still_s, 2),
        "anim_render_s": round(time.perf_counter() - t_anim, 2),
        "total_wall_s": round(total_s, 2),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "still_bytes": int(still_path.stat().st_size),
        "hnn": hnn_info,
    }
    (OUT_DIR / "poincare_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[poincare] ALL DONE in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
