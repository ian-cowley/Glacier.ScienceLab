#!/usr/bin/env python3
"""
PROJECT ALFVÉN — Google Colab CUDA Worker
1) Exact 2D Incompressible Resistive Spectral MHD Solver (torch.fft.rfft2, 2/3 Orszag de-aliasing, RK4):
   - Native 4K 2x2 Plasma Gallery: alfven_mhd_still_4k.png
     (Orszag–Tang |Jz|, Magnetic Energy |B|^2, Harris Sheet Reconnection, Vorticity)
   - 3-act 16s 30fps 4K UHD film: alfven_mhd_4k.mp4 (480 frames + solar-plasma synth WAV)
   - 6-frame contact sheet: alfven_4k_contact_sheet.png
2) ALFVEN-FNO2d: 4-layer 2D Spectral Fourier Neural Operator predicting coupled (omega, A_z)
   plasma evolution across unseen MHD turbulence states.
   - alfven_fno2d.pt, alfven_eval_data.npz, alfven_colab_summary.json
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

OUT_DIR = Path("/content/alfven_out")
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


def tonemap_u8(t: torch.Tensor) -> np.ndarray:
    return (torch.clamp(t, 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# EXACT 2D INCOMPRESSIBLE RESISTIVE SPECTRAL MHD (2/3 DE-ALIASED RK4)
# ─────────────────────────────────────────────────────────────────────────────

def build_spectral_grid(n: int):
    k = torch.fft.fftfreq(n, d=1.0 / n, device=DEVICE)
    kr = torch.fft.rfftfreq(n, d=1.0 / n, device=DEVICE)
    ky, kx = torch.meshgrid(k, kr, indexing="ij")
    k2 = kx * kx + ky * ky
    k2_safe = torch.where(k2 == 0, torch.ones_like(k2), k2)
    cutoff = (n // 3)
    dealias = (k2 <= (cutoff * cutoff)).float()
    return {"n": n, "kx": kx, "ky": ky, "k2": k2, "k2_safe": k2_safe, "dealias": dealias}


def mhd_fields_from_hat(wh, ah, g):
    kx, ky, k2, k2s = g["kx"], g["ky"], g["k2"], g["k2_safe"]
    psih = wh / k2s
    psih[..., 0, 0] = 0.0
    vx = torch.fft.irfft2(1j * ky * psih, s=(g["n"], g["n"]))
    vy = torch.fft.irfft2(-1j * kx * psih, s=(g["n"], g["n"]))
    bx = torch.fft.irfft2(1j * ky * ah, s=(g["n"], g["n"]))
    by = torch.fft.irfft2(-1j * kx * ah, s=(g["n"], g["n"]))
    jz = torch.fft.irfft2(k2 * ah, s=(g["n"], g["n"]))
    return vx, vy, bx, by, jz


def mhd_rhs_hat(wh, ah, g, nu: float, eta: float):
    kx, ky, k2, da = g["kx"], g["ky"], g["k2"], g["dealias"]
    n = g["n"]
    wh = wh * da
    ah = ah * da
    vx, vy, bx, by, jz = mhd_fields_from_hat(wh, ah, g)

    # Advection of vorticity: -v.grad(omega) = -(vx*wx + vy*wy)
    wx = torch.fft.irfft2(1j * kx * wh, s=(n, n))
    wy = torch.fft.irfft2(1j * ky * wh, s=(n, n))
    # Lorentz force curl: B.grad(Jz)
    jx = torch.fft.irfft2(1j * kx * (k2 * ah), s=(n, n))
    jy = torch.fft.irfft2(1j * ky * (k2 * ah), s=(n, n))
    # Induction: -v.grad(Az) = -(vx*Ax + vy*Ay) = -(vx*(-by) + vy*(bx)) = vx*by - vy*bx
    dwh = torch.fft.rfft2(-(vx * wx + vy * wy) + (bx * jx + by * jy)) * da - nu * k2 * wh
    dah = torch.fft.rfft2(vx * by - vy * bx) * da - eta * k2 * ah
    return dwh, dah


@torch.no_grad()
def mhd_rk4_step(wh, ah, g, dt: float, nu: float = 2.5e-4, eta: float = 2.5e-4):
    k1w, k1a = mhd_rhs_hat(wh, ah, g, nu, eta)
    k2w, k2a = mhd_rhs_hat(wh + 0.5 * dt * k1w, ah + 0.5 * dt * k1a, g, nu, eta)
    k3w, k3a = mhd_rhs_hat(wh + 0.5 * dt * k2w, ah + 0.5 * dt * k2a, g, nu, eta)
    k4w, k4a = mhd_rhs_hat(wh + dt * k3w, ah + dt * k3a, g, nu, eta)
    c = dt / 6.0
    wn = (wh + c * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)) * g["dealias"]
    an = (ah + c * (k1a + 2.0 * k2a + 2.0 * k3a + k4a)) * g["dealias"]
    return wn, an


def init_orszag_tang(n: int):
    x = torch.linspace(0.0, 2.0 * math.pi, n + 1, device=DEVICE)[:-1]
    yy, xx = torch.meshgrid(x, x, indexing="ij")
    # Classic Orszag–Tang vortex (1979): v=(-sin y, sin x), B=(-sin y, sin 2x)
    omega = 2.0 * (torch.cos(xx) + torch.cos(yy))
    az = torch.cos(yy) + 0.5 * torch.cos(2.0 * xx)
    return torch.fft.rfft2(omega), torch.fft.rfft2(az)


def init_harris_reconnection(n: int):
    x = torch.linspace(0.0, 2.0 * math.pi, n + 1, device=DEVICE)[:-1]
    yy, xx = torch.meshgrid(x, x, indexing="ij")
    # Smooth C^inf periodic double current sheet with tearing perturbation (zero Gibbs cusp!)
    az = 0.55 * torch.cos(2.0 * yy) + 0.16 * torch.cos(xx) * torch.sin(2.0 * yy) + 0.08 * torch.sin(xx)
    omega = 0.55 * torch.sin(2.0 * xx) * torch.cos(yy) + 0.25 * torch.cos(2.0 * xx)
    return torch.fft.rfft2(omega), torch.fft.rfft2(az)


def render_plasma_jz(jz: torch.Tensor, az: torch.Tensor | None = None, gain: float = 0.18) -> torch.Tensor:
    """Obsidian -> electric indigo -> fiery magenta -> incandescent solar amber/white."""
    s = torch.clamp(torch.abs(jz) * gain, 0.0, 1.35)
    r = torch.clamp(0.02 + 1.08 * (s ** 0.72), 0.0, 1.0)
    g = torch.clamp(0.02 + 0.68 * (s ** 1.35) + 0.35 * torch.clamp(s - 0.6, 0.0, 1.0), 0.0, 1.0)
    b = torch.clamp(0.07 + 0.72 * torch.sin(torch.clamp(s, 0.0, 1.0) * math.pi * 0.75) + 0.28 * torch.clamp(s - 0.85, 0.0, 1.0), 0.0, 1.0)
    rgb = torch.stack([r, g, b], dim=-1)
    if az is not None:
        # Crisp glowing cyan magnetic flux contours (A_z = const)
        a_n = (az - az.mean()) / torch.clamp(az.std(), min=1e-4)
        c_line = (torch.abs(torch.sin(a_n * 6.5)) < 0.075).float().unsqueeze(-1)
        rgb = rgb * (1.0 - 0.48 * c_line) + c_line * torch.tensor([0.22, 0.96, 1.0], device=DEVICE) * 0.72
    return torch.clamp(rgb, 0.0, 1.0)


def render_bmag_rgb(b2: torch.Tensor) -> torch.Tensor:
    s = torch.clamp(b2 / torch.clamp(torch.quantile(b2.reshape(-1), 0.985), min=1e-4), 0.0, 1.25)
    r = torch.clamp(0.02 + 0.28 * s + 0.85 * torch.clamp(s - 0.48, 0.0, 1.0) ** 1.1, 0.0, 1.0)
    g = torch.clamp(0.06 + 0.88 * (s ** 0.95), 0.0, 1.0)
    b = torch.clamp(0.14 + 0.96 * torch.sin(torch.clamp(s, 0.0, 1.0) * math.pi * 0.65), 0.0, 1.0)
    return torch.clamp(torch.stack([r, g, b], dim=-1), 0.0, 1.0)


def render_vort_rgb(w: torch.Tensor) -> torch.Tensor:
    s = torch.clamp(w / torch.clamp(torch.quantile(w.abs().reshape(-1), 0.985), min=1e-4), -1.0, 1.0)
    pos = torch.clamp(s, 0.0, 1.0)
    neg = torch.clamp(-s, 0.0, 1.0)
    r = 0.02 + 1.02 * (pos ** 0.82) + 0.14 * (neg ** 1.4)
    g = 0.04 + 0.56 * (pos ** 1.1) + 0.86 * (neg ** 0.82)
    b = 0.09 + 0.16 * (pos ** 1.6) + 1.04 * (neg ** 0.72)
    return torch.clamp(torch.stack([r, g, b], dim=-1), 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# EXP 2: ALFVEN-FNO2d (COUPLED PLASMA TURBULENCE SURROGATE)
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
        m1, m2 = min(self.m1, h // 2), min(self.m2, w // 2 + 1)
        w1 = torch.complex(self.w1_r[:, :, :m1, :m2], self.w1_i[:, :, :m1, :m2])
        w2 = torch.complex(self.w2_r[:, :, :m1, :m2], self.w2_i[:, :, :m1, :m2])
        out_ft[:, :, :m1, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], w1)
        out_ft[:, :, -m1:, :m2] = torch.einsum("bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], w2)
        return torch.fft.irfft2(out_ft, s=(h, w))


class AlfvenFNO2d(nn.Module):
    def __init__(self, in_c: int = 2, out_c: int = 2, width: int = 48, modes: int = 16, depth: int = 4):
        super().__init__()
        self.lift = nn.Conv2d(in_c, width, 1)
        self.convs = nn.ModuleList([SpectralConv2d(width, width, modes, modes) for _ in range(depth)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1) for _ in range(depth)])
        self.proj = nn.Sequential(nn.Conv2d(width, 64, 1), nn.GELU(), nn.Conv2d(64, out_c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.lift(x)
        for conv, w in zip(self.convs, self.ws):
            h = F.gelu(conv(h) + w(h))
        return self.proj(h)


def run_fno_experiment(ot_ek, ot_em, ot_spec_k, ot_spec_e) -> dict:
    print("[alfven] === EXP 2: ALFVEN-FNO2d Coupled MHD Surrogate ===", flush=True)
    torch.manual_seed(42)
    n = 128
    g128 = build_spectral_grid(n)
    x = torch.linspace(0.0, 2.0 * math.pi, n + 1, device=DEVICE)[:-1]
    yy, xx = torch.meshgrid(x, x, indexing="ij")

    n_total, n_train = 540, 450
    substeps = 24
    dt = 0.012
    inp_list, tgt_list = [], []
    t_gen0 = time.perf_counter()

    # Batch randomized multi-mode MHD states
    bs_gen = 30
    for b in range(n_total // bs_gen):
        w_init = torch.zeros((bs_gen, n, n), device=DEVICE)
        a_init = torch.zeros((bs_gen, n, n), device=DEVICE)
        for m in range(1, 4):
            for l in range(1, 4):
                amp_w = torch.randn((bs_gen, 1, 1), device=DEVICE) * (0.8 / (m + l))
                ph_w = torch.rand((bs_gen, 1, 1), device=DEVICE) * 2.0 * math.pi
                amp_a = torch.randn((bs_gen, 1, 1), device=DEVICE) * (0.45 / (m + l))
                ph_a = torch.rand((bs_gen, 1, 1), device=DEVICE) * 2.0 * math.pi
                w_init += amp_w * torch.sin(m * xx + l * yy + ph_w)
                a_init += amp_a * torch.cos(m * xx - l * yy + ph_a)
        wh = torch.fft.rfft2(w_init)
        ah = torch.fft.rfft2(a_init)
        # Warm up 12 steps into nonlinear turbulent cascade
        for _ in range(12):
            wh, ah = mhd_rk4_step(wh, ah, g128, dt, nu=1.5e-3, eta=1.5e-3)
        w0 = torch.fft.irfft2(wh, s=(n, n))
        a0 = torch.fft.irfft2(ah, s=(n, n))
        inp_list.append(torch.stack([w0, a0], dim=1))
        for _ in range(substeps):
            wh, ah = mhd_rk4_step(wh, ah, g128, dt, nu=1.5e-3, eta=1.5e-3)
        w1 = torch.fft.irfft2(wh, s=(n, n))
        a1 = torch.fft.irfft2(ah, s=(n, n))
        tgt_list.append(torch.stack([w1, a1], dim=1))

    X = torch.cat(inp_list, dim=0)
    Y = torch.cat(tgt_list, dim=0)
    assert torch.isfinite(X).all() and torch.isfinite(Y).all(), "Non-finite MHD dataset!"
    gen_s = time.perf_counter() - t_gen0
    print(f"[alfven] Generated {n_total} 24-step spectral MHD pairs in {gen_s:.2f}s", flush=True)

    x_tr, x_te = X[:n_train], X[n_train:]
    y_tr, y_te = Y[:n_train], Y[n_train:]

    model = AlfvenFNO2d(in_c=2, out_c=2, width=48, modes=16, depth=4).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    n_steps = 450
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    losses = []

    t_tr0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        bi = torch.randint(0, n_train, (24,), device=DEVICE)
        pred = model(x_tr[bi])
        loss = F.mse_loss(pred, y_tr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 150 == 0 or step == 1:
            print(f"[alfven]   FNO2d step {step:3d}/{n_steps} | loss={loss.item():.6f}", flush=True)
    train_s = time.perf_counter() - t_tr0

    # Benchmark exact 24-step spectral MHD vs 1-shot FNO2d on 90 test states
    model.eval()
    torch.cuda.synchronize()
    t_s0 = time.perf_counter()
    wh_b = torch.fft.rfft2(x_te[:, 0])
    ah_b = torch.fft.rfft2(x_te[:, 1])
    for _ in range(substeps):
        wh_b, ah_b = mhd_rk4_step(wh_b, ah_b, g128, dt, nu=1.5e-3, eta=1.5e-3)
    _ = torch.fft.irfft2(wh_b, s=(n, n))
    torch.cuda.synchronize()
    mhd_ms = (time.perf_counter() - t_s0) * 1000.0

    with torch.no_grad():
        _ = model(x_te)
        torch.cuda.synchronize()
        t_f0 = time.perf_counter()
        pred_te = model(x_te)
        torch.cuda.synchronize()
        fno_ms = (time.perf_counter() - t_f0) * 1000.0

    diff = pred_te - y_te
    rel_l2 = (torch.linalg.norm(diff.reshape(y_te.shape[0], -1), dim=-1) /
              torch.clamp(torch.linalg.norm(y_te.reshape(y_te.shape[0], -1), dim=-1), min=1e-6)).mean().item()
    w_mae = float(diff[:, 0].abs().mean().item())
    a_mae = float(diff[:, 1].abs().mean().item())
    speedup = mhd_ms / max(fno_ms, 1e-4)

    torch.save({"state_dict": model.state_dict(), "width": 48, "modes": 16}, OUT_DIR / "alfven_fno2d.pt")
    np.savez_compressed(
        OUT_DIR / "alfven_eval_data.npz",
        train_losses=np.array(losses, dtype=np.float32),
        w_true_ex=y_te[0, 0].cpu().numpy().astype(np.float32),
        w_pred_ex=pred_te[0, 0].cpu().numpy().astype(np.float32),
        ot_ek=np.array(ot_ek, dtype=np.float32),
        ot_em=np.array(ot_em, dtype=np.float32),
        spec_k=ot_spec_k.astype(np.float32),
        spec_e=ot_spec_e.astype(np.float32),
    )

    info = {
        "params": int(n_params),
        "train_samples": int(n_train),
        "test_samples": int(n_total - n_train),
        "dataset_gen_s": round(gen_s, 2),
        "train_s": round(train_s, 2),
        "final_loss": round(losses[-1], 6),
        "rel_l2": round(rel_l2, 5),
        "w_mae": round(w_mae, 5),
        "a_mae": round(a_mae, 5),
        "mhd_ms": round(mhd_ms, 2),
        "fno_ms": round(fno_ms, 2),
        "speedup_x": round(speedup, 1),
    }
    print(f"[alfven] FNO2d done! relL2={rel_l2:.4f} w_mae={w_mae:.4f} a_mae={a_mae:.4f} | "
          f"MHD={mhd_ms:.1f}ms vs FNO={fno_ms:.2f}ms ({speedup:.1f}x)", flush=True)
    return info


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO & CRISP RGBA 4K OVERLAYS
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_plasma_score_wav(path: Path, duration_s: float = 16.0, sr: int = 48000):
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    L = np.zeros(n); R = np.zeros(n)
    # Deep solar-wind plasma hum (D -> F -> A magnetic chord progression)
    for i, f in enumerate([36.71, 73.42, 110.0, 146.83, 220.0, 293.66]):
        a = 0.14 / (1.0 + 0.35 * i)
        mod = 0.85 + 0.15 * np.sin(2 * np.pi * (0.3 + 0.1 * i) * t)
        L += a * mod * np.sin(2 * np.pi * f * t)
        R += a * mod * np.sin(2 * np.pi * f * 1.0016 * t + 0.3)
    # Subtle Alfvén wave sweep shimmer
    sh = 0.04 * (0.5 + 0.5 * np.sin(2 * np.pi * 1.5 * t)) ** 2
    L += sh * np.sin(2 * np.pi * 440.0 * t)
    R += sh * np.sin(2 * np.pi * 441.5 * t + 0.5)
    env = np.clip(t / 1.0, 0, 1) * np.clip((duration_s - t) / 1.5, 0, 1)
    L = np.tanh(L * env * 0.88); R = np.tanh(R * env * 0.88)
    pcm = np.stack([np.clip(L * 30000, -32767, 32767), np.clip(R * 30000, -32767, 32767)], axis=1).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())


def stamp_4k_overlay_fast(frame_u8: np.ndarray, act_text: str, title_text: str, sub_text: str, frame_idx: int) -> None:
    fk, ft, fs = load_font(26, True), load_font(42, True), load_font(23)
    bx0, by0, bx1, by1 = 42, 38, 1360, 210
    patch = Image.fromarray(frame_u8[by0:by1, bx0:bx1].copy(), "RGB").convert("RGBA")
    ov = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([10, 8, 1298, 160], radius=16, fill=(6, 10, 22, 185), outline=(255, 136, 88, 185), width=2)
    d.text((38, 24), f"PROJECT ALFVÉN  ·  {act_text}", fill=(255, 156, 104, 255), font=fk)
    d.text((38, 62), title_text, fill=(248, 250, 255, 255), font=ft)
    d.text((38, 114), sub_text, fill=(198, 214, 238, 245), font=fs)
    frame_u8[by0:by1, bx0:bx1] = np.asarray(Image.alpha_composite(patch, ov).convert("RGB"), dtype=np.uint8)

    tx0, ty0, tx1, ty1 = 3240, 2080, 3824, 2146
    tp = Image.fromarray(frame_u8[ty0:ty1, tx0:tx1].copy(), "RGB").convert("RGBA")
    to = Image.new("RGBA", tp.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(to)
    td.text((16, 18), f"Spectral MHD  ·  RK4  ·  t = {frame_idx/30.0:05.2f} s", fill=(224, 236, 252, 235), font=fs)
    frame_u8[ty0:ty1, tx0:tx1] = np.asarray(Image.alpha_composite(tp, to).convert("RGB"), dtype=np.uint8)


def main():
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[alfven] Starting PROJECT ALFVÉN on {gpu_name} ({DEVICE})", flush=True)

    res = 512
    g = build_spectral_grid(res)

    # ── EXP 1A: NATIVE 4K 2x2 PLASMA GALLERY + EXACT ENERGY & SPECTRUM ──
    t_still = time.perf_counter()
    wh_ot, ah_ot = init_orszag_tang(res)
    ot_ek, ot_em = [], []
    dt_hi = 0.0020
    for s in range(640):
        wh_ot, ah_ot = mhd_rk4_step(wh_ot, ah_ot, g, dt_hi, nu=2.5e-3, eta=2.5e-3)
        if s % 10 == 0:
            vx, vy, bx, by, _ = mhd_fields_from_hat(wh_ot, ah_ot, g)
            ot_ek.append(float((0.5 * (vx * vx + vy * vy)).mean().item()))
            ot_em.append(float((0.5 * (bx * bx + by * by)).mean().item()))
    vx_o, vy_o, bx_o, by_o, jz_o = mhd_fields_from_hat(wh_ot, ah_ot, g)
    w_o = torch.fft.irfft2(wh_ot, s=(res, res))
    a_o = torch.fft.irfft2(ah_ot, s=(res, res))
    assert torch.isfinite(jz_o).all() and torch.isfinite(w_o).all(), "Non-finite Orszag–Tang!"

    # Compute isotropic magnetic + kinetic energy spectrum E(k)
    psih_o = wh_ot / g["k2_safe"]; psih_o[0, 0] = 0.0
    ek_mode = 0.5 * g["k2"] * (psih_o.abs() ** 2 + ah_ot.abs() ** 2) / (res ** 4)
    k_mag = torch.sqrt(g["k2"]).cpu().numpy()
    em_np = ek_mode.cpu().numpy()
    k_bins = np.arange(1, 64)
    spec_e = np.array([float(em_np[(k_mag >= kb - 0.5) & (k_mag < kb + 0.5)].sum()) for kb in k_bins])

    # Harris sheet tearing reconnection snapshot
    wh_hr, ah_hr = init_harris_reconnection(res)
    for _ in range(560):
        wh_hr, ah_hr = mhd_rk4_step(wh_hr, ah_hr, g, 0.0020, nu=2.5e-3, eta=2.5e-3)
    _, _, _, _, jz_hr = mhd_fields_from_hat(wh_hr, ah_hr, g)
    a_hr = torch.fft.irfft2(ah_hr, s=(res, res))
    assert torch.isfinite(jz_hr).all() and torch.isfinite(a_hr).all(), "Non-finite Harris reconnection!"

    img_ot_jz = render_plasma_jz(jz_o, az=a_o, gain=0.14)
    img_ot_b2 = render_bmag_rgb(bx_o * bx_o + by_o * by_o)
    img_harris = render_plasma_jz(jz_hr, az=a_hr, gain=0.26)
    img_vort = render_vort_rgb(w_o)

    quads = [
        (0, 0, img_ot_jz, "ORSZAG–TANG CURRENT |J_z|", "512² spectral MHD · Flux contours A_z overlaid"),
        (1, 0, img_ot_b2, "MAGNETIC ENERGY |B|²", "Compressed magnetic field filaments & Alfvén shocks"),
        (0, 1, img_harris, "MAGNETIC RECONNECTION", "Harris current sheet · Tearing-mode plasmoids & X-points"),
        (1, 1, img_vort, "PLASMA VORTICITY ω", "Coupled Kelvin–Helmholtz & Lorentz force eddies"),
    ]
    poster = Image.new("RGB", (3840, 2160), (5, 9, 18))
    fqt, fqs = load_font(36, True), load_font(22)
    for qx, qy, img_t, title, sub in quads:
        tile_t = F.interpolate(img_t.permute(2, 0, 1).unsqueeze(0), size=(1080, 1920), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
        tile = Image.fromarray(tonemap_u8(tile_t), "RGB").convert("RGBA")
        ov = Image.new("RGBA", tile.size, (0, 0, 0, 0))
        td = ImageDraw.Draw(ov)
        td.rounded_rectangle([28, 24, 900, 118], radius=14, fill=(6, 10, 20, 190), outline=(255, 136, 88, 180), width=2)
        td.text((52, 36), title, fill=(248, 250, 255, 255), font=fqt)
        td.text((52, 82), sub, fill=(255, 178, 128, 255), font=fqs)
        tile = Image.alpha_composite(tile, ov).convert("RGB")
        poster.paste(tile, (qx * 1920, qy * 1080))
    pd = ImageDraw.Draw(poster)
    pd.line([(1920, 0), (1920, 2160)], fill=(255, 136, 88), width=3)
    pd.line([(0, 1080), (3840, 1080)], fill=(255, 136, 88), width=3)
    still_path = OUT_DIR / "alfven_mhd_still_4k.png"
    poster.save(still_path, "PNG")
    still_s = time.perf_counter() - t_still
    print(f"[alfven] Saved {still_path.name} ({still_path.stat().st_size:,} B) in {still_s:.1f}s", flush=True)

    # ── EXP 2: ALFVEN-FNO2d ──
    fno_info = run_fno_experiment(ot_ek, ot_em, k_bins, spec_e)

    # ── EXP 1B: 3-ACT 4K UHD FILM (480 frames @ 30fps = 16.0s) ──
    wav_path = OUT_DIR / "alfven_plasma_score.wav"
    synthesize_plasma_score_wav(wav_path, duration_s=16.0, sr=48000)
    mp4_path = OUT_DIR / "alfven_mhd_4k.mp4"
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

    wh_a1, ah_a1 = init_orszag_tang(res)
    wh_a2, ah_a2 = init_harris_reconnection(res)
    total_frames = 480
    contact_indices = [40, 125, 200, 290, 365, 465]
    contact_tiles = []
    t_anim = time.perf_counter()
    print("[alfven] Rendering 480 frames -> GPU bicubic 3840x2160 -> ffmpeg pipe...", flush=True)

    try:
        for f in range(total_frames):
            if f < 160:
                for _ in range(3):
                    wh_a1, ah_a1 = mhd_rk4_step(wh_a1, ah_a1, g, 0.0020, nu=2.5e-3, eta=2.5e-3)
                _, _, _, _, jz = mhd_fields_from_hat(wh_a1, ah_a1, g)
                assert torch.isfinite(jz).all(), f"Non-finite Act I frame {f}"
                rgb = render_plasma_jz(jz, az=None, gain=0.20)
                act_lbl, ttl_lbl, sub_lbl = "ACT I  ·  ORSZAG–TANG VORTEX", "PLASMA CURRENT SHEETS |J_z|", "512² 2/3 de-aliased spectral MHD · Alfvén shocks & filaments"
            elif f < 320:
                for _ in range(3):
                    wh_a2, ah_a2 = mhd_rk4_step(wh_a2, ah_a2, g, 0.0020, nu=2.5e-3, eta=2.5e-3)
                _, _, _, _, jz = mhd_fields_from_hat(wh_a2, ah_a2, g)
                az = torch.fft.irfft2(ah_a2, s=(res, res))
                assert torch.isfinite(jz).all() and torch.isfinite(az).all(), f"Non-finite Act II frame {f}"
                rgb = render_plasma_jz(jz, az=az, gain=0.24)
                act_lbl, ttl_lbl, sub_lbl = "ACT II  ·  HARRIS SHEET", "MAGNETIC RECONNECTION PLASMOIDS", "Tearing instability · Field-line snapping & cyan A_z contours"
            else:
                for _ in range(3):
                    wh_a1, ah_a1 = mhd_rk4_step(wh_a1, ah_a1, g, 0.0020, nu=2.5e-3, eta=2.5e-3)
                _, _, _, _, jz = mhd_fields_from_hat(wh_a1, ah_a1, g)
                az = torch.fft.irfft2(ah_a1, s=(res, res))
                assert torch.isfinite(jz).all() and torch.isfinite(az).all(), f"Non-finite Act III frame {f}"
                rgb = render_plasma_jz(jz, az=az, gain=0.20)
                act_lbl, ttl_lbl, sub_lbl = "ACT III  ·  SOLAR CORONA TURBULENCE", "DUAL-FIELD |J_z| & FLUX LINES", "Coupled Lorentz & induction cascade · 2D incompressible MHD"

            up = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
            frame_u8 = tonemap_u8(up)
            stamp_4k_overlay_fast(frame_u8, act_lbl, ttl_lbl, sub_lbl, f)
            ff_proc.stdin.write(frame_u8.tobytes())

            if f in contact_indices:
                tile = Image.fromarray(frame_u8, "RGB").resize((960, 540), resample=Image.Resampling.LANCZOS)
                td = ImageDraw.Draw(tile, "RGBA")
                td.rectangle([720, 0, 960, 38], fill=(6, 10, 22, 220))
                td.text((732, 8), f"F{f:03d}  t={f/30.0:.2f}s", fill=(255, 156, 104), font=load_font(20, True))
                contact_tiles.append(tile)
            if (f + 1) % 30 == 0 or f == 0:
                el = time.perf_counter() - t_anim
                eta_s = (el / (f + 1)) * (total_frames - f - 1)
                print(f"[alfven]   frame {f+1:3d}/{total_frames} | elapsed={el:.1f}s | ETA={eta_s:.1f}s", flush=True)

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
    sheet_path = OUT_DIR / "alfven_4k_contact_sheet.png"
    sheet.save(sheet_path, "PNG")

    total_s = time.perf_counter() - t_start
    summary = {
        "project": "PROJECT ALFVEN",
        "gpu_name": gpu_name,
        "film_resolution": "3840x2160 @ 30fps (16.0s, 480 frames)",
        "still_resolution": "3840x2160 (2x2 spectral MHD gallery)",
        "still_render_s": round(still_s, 2),
        "anim_render_s": round(time.perf_counter() - t_anim, 2),
        "total_wall_s": round(total_s, 2),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "still_bytes": int(still_path.stat().st_size),
        "fno2d": fno_info,
    }
    (OUT_DIR / "alfven_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[alfven] ALL DONE in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
