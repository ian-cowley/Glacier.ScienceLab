#!/usr/bin/env python3
"""
PROJECT MAXWELL — Google Colab CUDA Worker
1) Exact 2D TMz Yee-Grid FDTD Electromagnetism (CFL S=0.50, absorbing sponge borders):
   - Native 4K 2x2 Photonics Gallery Poster: maxwell_photonics_still_4k.png
   - 3-act 16s 30fps 4K UHD film: maxwell_photonics_4k.mp4 (480 frames + laser synth WAV)
   - 6-frame contact sheet: maxwell_4k_contact_sheet.png
2) MAXWELL-FNO2d: 4-layer 2D Spectral Fourier Neural Operator predicting steady-state
   EM wave scattering Ez(x,y) across unseen randomized dielectric geometries.
   - maxwell_fno2d.pt, maxwell_eval_data.npz, maxwell_colab_summary.json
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

OUT_DIR = Path("/content/maxwell_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_font(size: int, bold: bool = False):
    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def tonemap_u8(t: torch.Tensor) -> np.ndarray:
    return (torch.clamp(t, 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()


# ─────────────────────────────────────────────────────────────────────────────
# EXACT 2D TMz YEE-GRID FDTD SOLVER (CUDA)
# ─────────────────────────────────────────────────────────────────────────────

def make_sponge(h: int, w: int, width: int = 24) -> torch.Tensor:
    ys = torch.arange(h, device=DEVICE, dtype=torch.float32)
    xs = torch.arange(w, device=DEVICE, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    d_x = torch.clamp(torch.maximum(width - xx, xx - (w - 1 - width)) / float(width), 0.0, 1.0)
    d_y = torch.clamp(torch.maximum(width - yy, yy - (h - 1 - width)) / float(width), 0.0, 1.0)
    d = torch.maximum(d_x, d_y)
    return torch.exp(-0.14 * d * d)


def yee_step(ez, hx, hy, eps, pec, damp, S: float = 0.50):
    hx[..., :-1, :] = hx[..., :-1, :] - S * (ez[..., 1:, :] - ez[..., :-1, :])
    hy[..., :, :-1] = hy[..., :, :-1] + S * (ez[..., :, 1:] - ez[..., :, :-1])
    curl = (hy[..., 1:-1, 1:-1] - hy[..., 1:-1, :-2]) - (hx[..., 1:-1, 1:-1] - hx[..., :-2, 1:-1])
    ez[..., 1:-1, 1:-1] = ez[..., 1:-1, 1:-1] + (S / eps[..., 1:-1, 1:-1]) * curl
    ez = ez * (1.0 - pec) * damp
    hx = hx * damp
    hy = hy * damp
    return ez, hx, hy


def build_scenes(res: int = 512):
    ys = torch.arange(res, device=DEVICE, dtype=torch.float32)
    xs = torch.arange(res, device=DEVICE, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    cx, cy = res * 0.52, res * 0.50
    r = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    # 1) Uncloaked PEC metal cylinder
    pec_bare = (r < 42.0).float()
    eps_bare = torch.ones((res, res), device=DEVICE)

    # 2) Graded-index dielectric bypass cloak (ring of high-to-low index guiding wave around core)
    r_in, r_out = 40.0, 96.0
    pec_cloak = (r < r_in).float()
    u_c = torch.clamp((r - r_in) / (r_out - r_in), 0.0, 1.0)
    # Smooth parabolic bypass profile matching free space at outer boundary
    in_ring = ((r >= r_in) & (r <= r_out)).float()
    eps_cloak = 1.0 + in_ring * (3.6 * (1.0 - u_c) ** 1.35)

    # 3) Hexagonal Photonic Crystal 90-degree Waveguide Bend (r/a=0.22, eps=11.5 -> TM bandgap at a/lambda ~ 0.36)
    eps_pc = torch.ones((res, res), device=DEVICE)
    pec_pc = torch.zeros((res, res), device=DEVICE)
    pitch = 18.0
    rod_r = 4.2
    for row in range(6, 28):
        for col in range(6, 26):
            rx = col * pitch + (pitch * 0.5 if row % 2 else 0.0) + 12.0
            ry = row * pitch * 0.866 + 24.0
            if rx < 115 or rx > 430 or ry < 56 or ry > 440:
                continue
            # Carve crisp L-shaped defect waveguide: enter left y~295, turn UP at x~270!
            in_h = (abs(ry - 295.0) < 16.0) and (rx <= 284.0)
            in_v = (abs(rx - 270.0) < 16.0) and (ry <= 310.0)
            if in_h or in_v:
                continue
            mask = ((xx - rx) ** 2 + (yy - ry) ** 2) < (rod_r * rod_r)
            eps_pc = torch.where(mask, torch.full_like(eps_pc, 11.5), eps_pc)

    # 4) Convex High-Index Dielectric Focusing Lens (n=2.1 => eps=4.41)
    lens_cx = 195.0
    lens_mask = ((xx - lens_cx) ** 2 / (36.0 ** 2) + (yy - 256.0) ** 2 / (128.0 ** 2)) <= 1.0
    eps_lens = torch.where(lens_mask, torch.full_like(eps_bare, 4.4), torch.ones_like(eps_bare))
    pec_lens = torch.zeros((res, res), device=DEVICE)

    return {
        "bare": (eps_bare, pec_bare),
        "cloak": (eps_cloak, pec_cloak),
        "pc": (eps_pc, pec_pc),
        "lens": (eps_lens, pec_lens),
    }


def render_ez_rgb(ez: torch.Tensor, eps: torch.Tensor, pec: torch.Tensor, gain: float = 1.65) -> torch.Tensor:
    """Diverging scientific palette: sapphire/cyan (-) -> deep navy (0) -> fiery amber/white (+)."""
    v = torch.clamp(ez * gain, -1.0, 1.0)
    pos = torch.clamp(v, 0.0, 1.0)
    neg = torch.clamp(-v, 0.0, 1.0)
    r = 0.02 + 1.05 * (pos ** 0.78) + 0.14 * (neg ** 1.5)
    g = 0.04 + 0.56 * (pos ** 1.08) + 0.72 * (neg ** 0.85)
    b = 0.10 + 0.18 * (pos ** 1.8) + 1.08 * (neg ** 0.72)
    rgb = torch.clamp(torch.stack([r, g, b], dim=-1), 0.0, 1.0)

    # Overlay dielectric structures softly in luminous translucent gold/teal tint
    d_m = torch.clamp((eps - 1.05) / 8.0, 0.0, 1.0).unsqueeze(-1)
    rgb = rgb * (1.0 - 0.35 * d_m) + d_m * torch.tensor([0.38, 0.88, 0.96], device=DEVICE) * 0.42
    # Crisp silver-slate metallic core
    p_m = pec.unsqueeze(-1)
    rgb = rgb * (1.0 - p_m) + p_m * torch.tensor([0.52, 0.56, 0.64], device=DEVICE)
    return torch.clamp(rgb, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# EXP 2: MAXWELL-FNO2d Neural Electromagnetic Field Surrogate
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


class MaxwellFNO2d(nn.Module):
    def __init__(self, in_c: int = 3, out_c: int = 1, width: int = 48, modes: int = 16, depth: int = 4):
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


def run_fno2d_experiment() -> dict:
    print("[maxwell] === EXP 2: MAXWELL-FNO2d Neural EM Scattering Surrogate ===", flush=True)
    res = 128
    n_total, n_train = 600, 480
    steps = 220
    damp = make_sponge(res, res, width=14)
    ys = torch.linspace(-1.0, 1.0, res, device=DEVICE)
    xs = torch.linspace(-1.0, 1.0, res, device=DEVICE)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    torch.manual_seed(1865)
    t0 = time.perf_counter()
    # Generate 600 randomized multi-cylinder dielectric geometries
    eps_all = torch.ones((n_total, res, res), device=DEVICE)
    pec_all = torch.zeros((n_total, res, res), device=DEVICE)
    for k in range(3):
        cx = torch.empty((n_total, 1, 1), device=DEVICE).uniform_(-0.25, 0.45)
        cy = torch.empty((n_total, 1, 1), device=DEVICE).uniform_(-0.45, 0.45)
        rad = torch.empty((n_total, 1, 1), device=DEVICE).uniform_(0.10, 0.24)
        ev = torch.empty((n_total, 1, 1), device=DEVICE).uniform_(2.2, 7.5)
        m = ((xx.unsqueeze(0) - cx) ** 2 + (yy.unsqueeze(0) - cy) ** 2) < (rad * rad)
        eps_all = torch.where(m, ev, eps_all)

    def run_fdtd_batch(eps_b, pec_b):
        bs = eps_b.shape[0]
        ez = torch.zeros((bs, res, res), device=DEVICE)
        hx = torch.zeros((bs, res, res), device=DEVICE)
        hy = torch.zeros((bs, res, res), device=DEVICE)
        for t in range(steps):
            src = math.sin(2.0 * math.pi * t / 18.0) * math.exp(-((t - 60) / 140.0) ** 2 if t < 60 else 0.0)
            ez[:, 20:-20, 18] = ez[:, 20:-20, 18] + 0.55 * src
            ez, hx, hy = yee_step(ez, hx, hy, eps_b, pec_b, damp, S=0.50)
        return ez

    ez_all = torch.empty((n_total, res, res), device=DEVICE)
    for i in range(0, n_total, 120):
        ez_all[i:i + 120] = run_fdtd_batch(eps_all[i:i + 120], pec_all[i:i + 120])
    assert torch.isfinite(ez_all).all(), "Non-finite Maxwell dataset!"
    gen_s = time.perf_counter() - t0
    print(f"[maxwell] Generated {n_total} 220-step Yee FDTD fields in {gen_s:.2f}s | ez_std={ez_all.std().item():.4f}", flush=True)

    X = torch.stack([
        (eps_all - 1.0) / 7.0,
        xx.unsqueeze(0).expand(n_total, -1, -1),
        yy.unsqueeze(0).expand(n_total, -1, -1),
    ], dim=1)
    Y = ez_all.unsqueeze(1)
    x_tr, x_te = X[:n_train], X[n_train:]
    y_tr, y_te = Y[:n_train], Y[n_train:]

    model = MaxwellFNO2d(in_c=3, out_c=1, width=48, modes=16, depth=4).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-5)
    n_steps = 500
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    losses = []

    t_tr0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        bi = torch.randint(0, n_train, (32,), device=DEVICE)
        pred = model(x_tr[bi])
        loss = F.mse_loss(pred, y_tr[bi])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 125 == 0 or step == 1:
            print(f"[maxwell]   FNO2d step {step:3d}/{n_steps} | loss={loss.item():.6f}", flush=True)
    train_s = time.perf_counter() - t_tr0

    # Benchmark 220-step exact Yee FDTD vs 1-shot MAXWELL-FNO2d on 120 unseen geometries
    model.eval()
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    t_f0 = time.perf_counter()
    _ = run_fdtd_batch(eps_all[n_train:], pec_all[n_train:])
    if DEVICE.type == "cuda": torch.cuda.synchronize()
    fdtd_ms = (time.perf_counter() - t_f0) * 1000.0

    with torch.no_grad():
        _ = model(x_te)
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        t_n0 = time.perf_counter()
        pred_te = model(x_te)
        if DEVICE.type == "cuda": torch.cuda.synchronize()
        fno_ms = (time.perf_counter() - t_n0) * 1000.0

    diff = pred_te - y_te
    rel_l2 = (torch.linalg.norm(diff.reshape(y_te.shape[0], -1), dim=-1) /
              torch.clamp(torch.linalg.norm(y_te.reshape(y_te.shape[0], -1), dim=-1), min=1e-6)).mean().item()
    # Mean Pearson correlation across test samples
    yt_f = y_te.reshape(y_te.shape[0], -1)
    yp_f = pred_te.reshape(y_te.shape[0], -1)
    yt_c = yt_f - yt_f.mean(dim=-1, keepdim=True)
    yp_c = yp_f - yp_f.mean(dim=-1, keepdim=True)
    corr = ((yt_c * yp_c).sum(dim=-1) / torch.clamp(torch.linalg.norm(yt_c, dim=-1) * torch.linalg.norm(yp_c, dim=-1), min=1e-6)).mean().item() * 100.0
    speedup = fdtd_ms / max(fno_ms, 1e-4)

    torch.save({"state_dict": model.state_dict(), "width": 48, "modes": 16}, OUT_DIR / "maxwell_fno2d.pt")
    np.savez_compressed(
        OUT_DIR / "maxwell_eval_data.npz",
        train_losses=np.array(losses, dtype=np.float32),
        eps_ex=eps_all[n_train].cpu().numpy().astype(np.float32),
        ez_true_ex=y_te[0, 0].cpu().numpy().astype(np.float32),
        ez_pred_ex=pred_te[0, 0].cpu().numpy().astype(np.float32),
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
        "corr_pct": round(corr, 2),
        "fdtd_ms": round(fdtd_ms, 2),
        "fno_ms": round(fno_ms, 2),
        "speedup_x": round(speedup, 1),
    }
    print(f"[maxwell] FNO2d done! corr={corr:.2f}% relL2={rel_l2:.4f} | FDTD={fdtd_ms:.1f}ms vs FNO={fno_ms:.2f}ms ({speedup:.1f}x)", flush=True)
    return info


def synthesize_laser_score_wav(path: Path, duration_s: float = 16.0, sr: int = 48000):
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    chords = [
        (0.0, 5.5, [65.41, 130.81, 196.0, 261.63, 392.0]),
        (5.2, 10.8, [73.42, 146.83, 220.0, 293.66, 440.0]),
        (10.4, 16.0, [55.0, 110.0, 164.81, 246.94, 329.63]),
    ]
    L = np.zeros(n); R = np.zeros(n)
    for t0, t1, fs in chords:
        env = (np.clip((t - t0) / 0.7, 0, 1) * np.clip((t1 - t) / 1.0, 0, 1)) ** 1.3
        for i, f in enumerate(fs):
            a = 0.13 / (1 + 0.35 * i)
            L += a * env * (np.sin(2 * np.pi * f * t) + 0.25 * np.sin(4 * np.pi * f * 1.001 * t))
            R += a * env * (np.sin(2 * np.pi * f * 1.0015 * t + 0.25) + 0.25 * np.sin(4 * np.pi * f * t + 0.15))
    # Subtle laser pulse shimmer
    pulse = (0.5 + 0.5 * np.sin(2 * np.pi * 2.0 * t)) ** 4
    L += 0.03 * pulse * np.sin(2 * np.pi * 587.33 * t)
    R += 0.03 * np.roll(pulse, 1200) * np.sin(2 * np.pi * 659.25 * t)
    me = np.clip(t / 1.0, 0, 1) * np.clip((duration_s - t) / 1.5, 0, 1)
    L = np.tanh(L * me * 0.85); R = np.tanh(R * me * 0.85)
    pcm = np.stack([np.clip(L * 30000, -32767, 32767), np.clip(R * 30000, -32767, 32767)], axis=1).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())


def stamp_4k_overlay_fast(frame_u8: np.ndarray, act_text: str, title_text: str, sub_text: str, frame_idx: int) -> None:
    fk, ft, fs = load_font(26, True), load_font(42, True), load_font(23)
    bx0, by0, bx1, by1 = 42, 38, 1340, 210
    patch = Image.fromarray(frame_u8[by0:by1, bx0:bx1].copy(), "RGB").convert("RGBA")
    ov = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([10, 8, 1278, 160], radius=16, fill=(6, 10, 22, 182), outline=(255, 168, 86, 175), width=2)
    d.text((38, 24), f"PROJECT MAXWELL  ·  {act_text}", fill=(255, 184, 102, 255), font=fk)
    d.text((38, 62), title_text, fill=(248, 250, 255, 255), font=ft)
    d.text((38, 114), sub_text, fill=(198, 214, 238, 245), font=fs)
    frame_u8[by0:by1, bx0:bx1] = np.asarray(Image.alpha_composite(patch, ov).convert("RGB"), dtype=np.uint8)

    tx0, ty0, tx1, ty1 = 3240, 2080, 3824, 2146
    tp = Image.fromarray(frame_u8[ty0:ty1, tx0:tx1].copy(), "RGB").convert("RGBA")
    to = Image.new("RGBA", tp.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(to)
    td.text((16, 18), f"CUDA Yee FDTD  ·  S=0.50  ·  t = {frame_idx/30.0:05.2f} s", fill=(224, 236, 252, 235), font=fs)
    frame_u8[ty0:ty1, tx0:tx1] = np.asarray(Image.alpha_composite(tp, to).convert("RGB"), dtype=np.uint8)


def main():
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[maxwell] Starting PROJECT MAXWELL on {gpu_name} ({DEVICE})", flush=True)

    res = 512
    damp = make_sponge(res, res, width=26)
    scenes = build_scenes(res)

    # ── EXP 1A: NATIVE 4K 2x2 PHOTONICS GALLERY POSTER ──
    t_still = time.perf_counter()
    specs = [
        (0, 0, "bare", "UNCLOAKED METAL CYLINDER", "Deep geometric shadow · Mie scattering", 34, 880),
        (1, 0, "cloak", "GRADED-INDEX BYPASS CLOAK", "Smooth radial eps(r) bends wave around core", 34, 880),
        (0, 1, "pc", "PHOTONIC CRYSTAL 90° BEND", "Hexagonal eps=11.5 bandgap defect waveguide", 92, 1280),
        (1, 1, "lens", "CONVEX DIELECTRIC LENS", "n=2.1 optical focusing & caustic intensity", 30, 860),
    ]
    poster = Image.new("RGB", (3840, 2160), (6, 10, 20))
    fqt, fqs = load_font(36, True), load_font(22)
    shadow_profiles = {}

    for qx, qy, key, title, sub, period, n_st in specs:
        eps, pec = scenes[key]
        ez = torch.zeros((res, res), device=DEVICE)
        hx = torch.zeros((res, res), device=DEVICE)
        hy = torch.zeros((res, res), device=DEVICE)
        rms_acc = torch.zeros((res,), device=DEVICE)
        rms_cnt = 0
        for t in range(n_st):
            src = math.sin(2.0 * math.pi * t / period)
            if key == "pc":
                ez[280:310, 62] = ez[280:310, 62] + 0.90 * src
            else:
                ez[52:-52, 62] = ez[52:-52, 62] + 0.55 * src
            ez, hx, hy = yee_step(ez, hx, hy, eps, pec, damp, S=0.50)
            if key in ("bare", "cloak") and t >= n_st - 128:
                rms_acc = rms_acc + ez[:, 395] ** 2
                rms_cnt += 1
        assert torch.isfinite(ez).all(), f"Non-finite in {key}!"
        if key in ("bare", "cloak"):
            shadow_profiles[key] = torch.sqrt(rms_acc / max(rms_cnt, 1)).cpu().numpy().astype(np.float32)

        rgb = render_ez_rgb(ez, eps, pec, gain=1.75)
        tile_t = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(1080, 1920), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
        tile = Image.fromarray(tonemap_u8(tile_t), "RGB").convert("RGBA")
        ov = Image.new("RGBA", tile.size, (0, 0, 0, 0))
        td = ImageDraw.Draw(ov)
        td.rounded_rectangle([28, 24, 830, 118], radius=14, fill=(6, 10, 20, 185), outline=(255, 168, 86, 175), width=2)
        td.text((52, 36), title, fill=(248, 250, 255, 255), font=fqt)
        td.text((52, 82), sub, fill=(255, 198, 128, 255), font=fqs)
        tile = Image.alpha_composite(tile, ov).convert("RGB")
        poster.paste(tile, (qx * 1920, qy * 1080))

    pd = ImageDraw.Draw(poster)
    pd.line([(1920, 0), (1920, 2160)], fill=(255, 168, 86), width=3)
    pd.line([(0, 1080), (3840, 1080)], fill=(255, 168, 86), width=3)
    still_path = OUT_DIR / "maxwell_photonics_still_4k.png"
    poster.save(still_path, "PNG")
    still_s = time.perf_counter() - t_still
    print(f"[maxwell] Saved {still_path.name} ({still_path.stat().st_size:,} B) in {still_s:.1f}s", flush=True)

    # ── EXP 2: MAXWELL-FNO2d ──
    fno_info = run_fno2d_experiment()

    # Append shadow suppression profiles to maxwell_eval_data.npz for EVO-X1 plate
    ev_path = OUT_DIR / "maxwell_eval_data.npz"
    prev = dict(np.load(ev_path))
    prev["shadow_bare"] = shadow_profiles["bare"]
    prev["shadow_cloak"] = shadow_profiles["cloak"]
    np.savez_compressed(ev_path, **prev)

    # ── EXP 1B: 3-ACT 4K UHD PHOTONICS FILM (480 frames @ 30fps = 16.0s) ──
    wav_path = OUT_DIR / "maxwell_synth_score.wav"
    synthesize_laser_score_wav(wav_path, duration_s=16.0, sr=48000)
    mp4_path = OUT_DIR / "maxwell_photonics_4k.mp4"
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

    # Initialize live states for each act
    ez_b = torch.zeros((res, res), device=DEVICE); hx_b = torch.zeros_like(ez_b); hy_b = torch.zeros_like(ez_b)
    ez_c = torch.zeros((res, res), device=DEVICE); hx_c = torch.zeros_like(ez_c); hy_c = torch.zeros_like(ez_c)
    ez_p = torch.zeros((res, res), device=DEVICE); hx_p = torch.zeros_like(ez_p); hy_p = torch.zeros_like(ez_p)
    ez_l = torch.zeros((res, res), device=DEVICE); hx_l = torch.zeros_like(ez_l); hy_l = torch.zeros_like(ez_l)

    total_frames = 480
    contact_indices = [40, 120, 200, 285, 365, 470]
    contact_tiles = []
    t_anim = time.perf_counter()
    print("[maxwell] Rendering 480 frames -> GPU bicubic 3840x2160 -> ffmpeg pipe...", flush=True)

    try:
        for f in range(total_frames):
            if f < 160:
                eps1, pec1 = scenes["bare"]; eps2, pec2 = scenes["cloak"]
                for s in range(6):
                    t = f * 6 + s
                    src = math.sin(2.0 * math.pi * t / 34.0)
                    ez_b[52:-52, 62] += 0.55 * src
                    ez_c[52:-52, 62] += 0.55 * src
                    ez_b, hx_b, hy_b = yee_step(ez_b, hx_b, hy_b, eps1, pec1, damp)
                    ez_c, hx_c, hy_c = yee_step(ez_c, hx_c, hy_c, eps2, pec2, damp)
                left_im = render_ez_rgb(ez_b, eps1, pec1, 1.8)
                right_im = render_ez_rgb(ez_c, eps2, pec2, 1.8)
                combo = torch.cat([left_im, right_im], dim=1)  # 512 x 1024
                up = F.interpolate(combo.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT I  ·  CLOAKING COMPARISON", "BARE CYLINDER  vs.  GRADED-INDEX CLOAK", "Live 512x512 Yee FDTD plane wave · Left: shadow · Right: bypass"
            elif f < 320:
                eps_p, pec_p = scenes["pc"]
                for s in range(8):
                    t = (f - 160) * 8 + s
                    src = math.sin(2.0 * math.pi * t / 92.0)
                    ez_p[280:310, 62] += 0.90 * src
                    ez_p, hx_p, hy_p = yee_step(ez_p, hx_p, hy_p, eps_p, pec_p, damp)
                rgb = render_ez_rgb(ez_p, eps_p, pec_p, 1.9)
                up = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT II  ·  PHOTONIC BANDGAP", "90° PHOTONIC CRYSTAL WAVEGUIDE", "Hexagonal eps=11.5 dielectric rods · Lossless sharp corner turn"
            else:
                eps_l, pec_l = scenes["lens"]
                for s in range(6):
                    t = (f - 320) * 6 + s
                    src = math.sin(2.0 * math.pi * t / 30.0)
                    ez_l[72:-72, 62] += 0.55 * src
                    ez_l, hx_l, hy_l = yee_step(ez_l, hx_l, hy_l, eps_l, pec_l, damp)
                rgb = render_ez_rgb(ez_l, eps_l, pec_l, 1.85)
                up = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
                act_lbl, ttl_lbl, sub_lbl = "ACT III  ·  DIELECTRIC OPTICS", "CONVEX LENS FOCAL CAUSTIC", "n=2.1 dielectric lens · Constructive interference focus beam"

            frame_u8 = tonemap_u8(up)
            stamp_4k_overlay_fast(frame_u8, act_lbl, ttl_lbl, sub_lbl, f)
            ff_proc.stdin.write(frame_u8.tobytes())

            if f in contact_indices:
                tile = Image.fromarray(frame_u8, "RGB").resize((960, 540), resample=Image.Resampling.LANCZOS)
                td = ImageDraw.Draw(tile, "RGBA")
                td.rectangle([720, 0, 960, 38], fill=(6, 10, 22, 220))
                td.text((732, 8), f"F{f:03d}  t={f/30.0:.2f}s", fill=(255, 184, 102), font=load_font(20, True))
                contact_tiles.append(tile)
            if (f + 1) % 30 == 0 or f == 0:
                el = time.perf_counter() - t_anim
                eta_s = (el / (f + 1)) * (total_frames - f - 1)
                print(f"[maxwell]   frame {f+1:3d}/{total_frames} | elapsed={el:.1f}s | ETA={eta_s:.1f}s", flush=True)

        ff_proc.stdin.close()
        stderr_data = ff_proc.stderr.read().decode("utf-8", errors="replace") if ff_proc.stderr else ""
        rc = ff_proc.wait(timeout=180)
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed rc={rc}: {stderr_data[-1000:]}")
    except Exception:
        if ff_proc.poll() is None:
            ff_proc.kill()
        raise

    sheet = Image.new("RGB", (960 * 3, 540 * 2), (6, 9, 18))
    for idx, tile in enumerate(contact_tiles):
        ri, ci = divmod(idx, 3)
        sheet.paste(tile, (ci * 960, ri * 540))
    sheet_path = OUT_DIR / "maxwell_4k_contact_sheet.png"
    sheet.save(sheet_path, "PNG")

    total_s = time.perf_counter() - t_start
    summary = {
        "project": "PROJECT MAXWELL",
        "gpu_name": gpu_name,
        "film_resolution": "3840x2160 @ 30fps (16.0s, 480 frames)",
        "still_resolution": "3840x2160 (2x2 Yee FDTD gallery)",
        "still_render_s": round(still_s, 2),
        "anim_render_s": round(time.perf_counter() - t_anim, 2),
        "total_wall_s": round(total_s, 2),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "still_bytes": int(still_path.stat().st_size),
        "fno2d": fno_info,
    }
    (OUT_DIR / "maxwell_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[maxwell] ALL DONE in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
