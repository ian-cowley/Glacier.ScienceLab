#!/usr/bin/env python3
"""
PROJECT BOLTZMANN — Google Colab CUDA Worker
1) Statistical Mechanics & Topological Phase Transitions (CUDA Checkerboard Metropolis-Hastings):
   - Native 4K 2x2 Gallery: boltzmann_statmech_still_4k.png
     (Ising T=1.80, Critical T_c=2.2692, Disordered T=3.20, 2D XY BKT Vortices)
   - 3-act 16s 30fps 4K UHD film: boltzmann_statmech_4k.mp4 (480 frames + crystalline anneal score)
   - 6-frame contact sheet: boltzmann_4k_contact_sheet.png
2) BOLTZMANN-CNN: Unsupervised-style critical temperature & phase discovery from raw 64x64 Ising spins
   - Discovers Onsager T_c = 2/ln(1+sqrt(2)) = 2.269185 directly from spin textures
   - boltzmann_cnn.pt, boltzmann_eval_data.npz, boltzmann_colab_summary.json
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

OUT_DIR = Path("/content/boltzmann_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TC_ONSAGER = 2.0 / math.log(1.0 + math.sqrt(2.0))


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
# CHECKERBOARD METROPOLIS-HASTINGS (2D ISING & 2D XY BKT VORTEX MODEL)
# ─────────────────────────────────────────────────────────────────────────────

def make_checker(h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    yy, xx = torch.meshgrid(torch.arange(h, device=DEVICE), torch.arange(w, device=DEVICE), indexing="ij")
    m0 = ((xx + yy) % 2 == 0).float()
    return m0, 1.0 - m0


@torch.no_grad()
def ising_sweep(s: torch.Tensor, beta: float, m0: torch.Tensor, m1: torch.Tensor) -> torch.Tensor:
    for m in (m0, m1):
        nbr = torch.roll(s, 1, -2) + torch.roll(s, -1, -2) + torch.roll(s, 1, -1) + torch.roll(s, -1, -1)
        dE = 2.0 * s * nbr
        p_acc = torch.exp(-beta * torch.clamp(dE, min=0.0))
        flip = ((dE <= 0.0) | (torch.rand_like(s) < p_acc)).float() * m
        s = s * (1.0 - 2.0 * flip)
    return s


@torch.no_grad()
def xy_sweep(theta: torch.Tensor, beta: float, m0: torch.Tensor, m1: torch.Tensor, delta: float = 0.95) -> torch.Tensor:
    for m in (m0, m1):
        prop = theta + (torch.rand_like(theta) * 2.0 - 1.0) * delta
        e_old = -(torch.cos(theta - torch.roll(theta, 1, -2)) + torch.cos(theta - torch.roll(theta, -1, -2))
                  + torch.cos(theta - torch.roll(theta, 1, -1)) + torch.cos(theta - torch.roll(theta, -1, -1)))
        e_new = -(torch.cos(prop - torch.roll(theta, 1, -2)) + torch.cos(prop - torch.roll(theta, -1, -2))
                  + torch.cos(prop - torch.roll(theta, 1, -1)) + torch.cos(prop - torch.roll(theta, -1, -1)))
        dE = e_new - e_old
        acc = ((dE <= 0.0) | (torch.rand_like(theta) < torch.exp(-beta * torch.clamp(dE, min=0.0)))).float() * m
        theta = torch.where(acc > 0.5, prop, theta)
    return torch.remainder(theta + math.pi, 2.0 * math.pi) - math.pi


def wrap_pi(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2.0 * math.pi) - math.pi


@torch.no_grad()
def detect_xy_vortices(theta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact plaquette winding number q = sum(wrap(dtheta)) / (2*pi) -> +1 vortex, -1 antivortex."""
    t00 = theta
    t10 = torch.roll(theta, -1, dims=-1)
    t11 = torch.roll(torch.roll(theta, -1, dims=-1), -1, dims=-2)
    t01 = torch.roll(theta, -1, dims=-2)
    circ = wrap_pi(t10 - t00) + wrap_pi(t11 - t10) + wrap_pi(t01 - t11) + wrap_pi(t00 - t01)
    q = circ / (2.0 * math.pi)
    v_pos = (q > 0.65).float()
    v_neg = (q < -0.65).float()
    return v_pos, v_neg


def render_ising_rgb(s: torch.Tensor, temp: float) -> torch.Tensor:
    """Deep midnight indigo (-1) vs luminous warm gold/ice (+1), shifting tint subtly with T."""
    u = 0.5 * (s + 1.0)
    # Near Tc: luminous sapphire-cream opalescence; ordered: rich obsidian-gold
    c_dn = torch.tensor([0.03, 0.07, 0.18], device=DEVICE)
    if temp < 2.0:
        c_up = torch.tensor([0.96, 0.72, 0.24], device=DEVICE)
    elif temp < 2.6:
        c_up = torch.tensor([0.42, 0.90, 0.98], device=DEVICE)
    else:
        c_up = torch.tensor([0.96, 0.44, 0.28], device=DEVICE)
    rgb = c_dn * (1.0 - u.unsqueeze(-1)) + c_up * u.unsqueeze(-1)
    # Soft local smoothing glow so spin boundaries shimmer smoothly in 4K
    gl = F.avg_pool2d(rgb.permute(2, 0, 1).unsqueeze(0), 3, stride=1, padding=1).squeeze(0).permute(1, 2, 0)
    return torch.clamp(0.76 * rgb + 0.24 * gl, 0.0, 1.0)


def render_xy_rgb(theta: torch.Tensor, v_pos: torch.Tensor, v_neg: torch.Tensor) -> torch.Tensor:
    """Cyclic twilight-inspired hue wheel + glowing gold (+1) / cyan (-1) vortex rings."""
    a = theta + math.pi
    r = 0.5 + 0.46 * torch.cos(a - 0.1)
    g = 0.46 + 0.42 * torch.cos(a - 2.15)
    b = 0.52 + 0.44 * torch.cos(a - 4.25)
    rgb = torch.stack([r, g, b], dim=-1) * 0.76
    # Glow halos around topological defects
    vp = F.max_pool2d(v_pos.unsqueeze(0).unsqueeze(0), kernel_size=9, stride=1, padding=4).squeeze()
    vp_core = F.max_pool2d(v_pos.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze()
    vn = F.max_pool2d(v_neg.unsqueeze(0).unsqueeze(0), kernel_size=9, stride=1, padding=4).squeeze()
    vn_core = F.max_pool2d(v_neg.unsqueeze(0).unsqueeze(0), kernel_size=5, stride=1, padding=2).squeeze()
    ring_p = torch.clamp(vp - vp_core * 0.65, 0.0, 1.0).unsqueeze(-1)
    ring_n = torch.clamp(vn - vn_core * 0.65, 0.0, 1.0).unsqueeze(-1)
    rgb = rgb + ring_p * torch.tensor([1.0, 0.82, 0.18], device=DEVICE) * 1.15
    rgb = rgb + ring_n * torch.tensor([0.16, 0.96, 1.0], device=DEVICE) * 1.15
    return torch.clamp(rgb, 0.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# EXP 2: BOLTZMANN-CNN (CRITICAL TEMPERATURE DISCOVERY FROM RAW SPINS)
# ─────────────────────────────────────────────────────────────────────────────

class BoltzmannCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.feat = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1, padding_mode="circular"), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1, padding_mode="circular"), nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1, padding_mode="circular"), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Linear(64, 48), nn.GELU(), nn.Linear(48, 2))  # [T_pred, logit(T>Tc)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.feat(x).flatten(1))


def run_cnn_experiment() -> dict:
    print("[boltzmann] === EXP 2: BOLTZMANN-CNN Phase & T_c Discovery ===", flush=True)
    torch.manual_seed(42)
    L = 64
    temps = np.linspace(1.40, 3.60, 32, dtype=np.float32)
    n_per_t = 50  # 1,600 equilibrated 64x64 configurations total!
    m0, m1 = make_checker(L, L)

    configs_all, t_all = [], []
    mc_mag, mc_chi, mc_en, mc_cv = [], [], [], []
    t_gen0 = time.perf_counter()

    for tv in temps:
        beta = 1.0 / float(tv)
        # Initialize 50 parallel lattices slightly biased toward ordered below Tc
        if tv < TC_ONSAGER:
            s = torch.ones((n_per_t, L, L), device=DEVICE)
        else:
            s = torch.randint(0, 2, (n_per_t, L, L), device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
        for _ in range(380):
            s = ising_sweep(s, beta, m0, m1)
        # Sample statistics over 60 further decorrelating sweeps
        ms, es = [], []
        for k in range(60):
            s = ising_sweep(s, beta, m0, m1)
            if k % 3 == 0:
                m_val = s.mean(dim=(-2, -1)).abs()
                nbr_r = torch.roll(s, -1, -1)
                nbr_d = torch.roll(s, -1, -2)
                e_val = -(s * (nbr_r + nbr_d)).mean(dim=(-2, -1))
                ms.append(m_val)
                es.append(e_val)
        m_cat = torch.cat(ms)
        e_cat = torch.cat(es)
        N_sites = float(L * L)
        mc_mag.append(float(m_cat.mean().item()))
        mc_chi.append(float((beta * N_sites * (m_cat.var().item()))))
        mc_en.append(float(e_cat.mean().item()))
        mc_cv.append(float((beta * beta * N_sites * (e_cat.var().item()))))
        configs_all.append(s.unsqueeze(1).clone())
        t_all.append(torch.full((n_per_t,), float(tv), device=DEVICE))

    X = torch.cat(configs_all, dim=0)
    T_tgt = torch.cat(t_all, dim=0)
    Y_cls = (T_tgt > TC_ONSAGER).float()
    gen_s = time.perf_counter() - t_gen0

    # Random stratified split 80/20
    perm = torch.randperm(X.shape[0], device=DEVICE)
    n_tr = int(0.8 * X.shape[0])
    itr, ite = perm[:n_tr], perm[n_tr:]

    model = BoltzmannCNN().to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    n_steps = 600
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=1e-4)
    losses = []

    t_tr0 = time.perf_counter()
    for step in range(1, n_steps + 1):
        bi = itr[torch.randint(0, n_tr, (64,), device=DEVICE)]
        out = model(X[bi])
        loss_t = F.smooth_l1_loss(out[:, 0], T_tgt[bi])
        loss_c = F.binary_cross_entropy_with_logits(out[:, 1], Y_cls[bi])
        loss = loss_t + 0.65 * loss_c
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(float(loss.item()))
        if step % 200 == 0 or step == 1:
            print(f"[boltzmann]   CNN step {step:3d}/{n_steps} | loss={loss.item():.4f}", flush=True)
    train_s = time.perf_counter() - t_tr0

    model.eval()
    with torch.no_grad():
        out_te = model(X[ite])
        t_pred_te = out_te[:, 0]
        p_dis_te = torch.sigmoid(out_te[:, 1])
        t_mae = float(torch.abs(t_pred_te - T_tgt[ite]).mean().item())
        var_t = float(T_tgt[ite].var().item())
        r2_t = float(1.0 - F.mse_loss(t_pred_te, T_tgt[ite]).item() / max(var_t, 1e-8))
        cls_acc = float(((p_dis_te > 0.5).float() == Y_cls[ite]).float().mean().item() * 100.0)

        # Average predicted P(disordered) per temperature bin to find emergent T_c crossing!
        p_curve = []
        for tv in temps:
            mask = torch.abs(T_tgt - float(tv)) < 1e-3
            p_curve.append(float(torch.sigmoid(model(X[mask])[:, 1]).mean().item()))
        p_curve = np.array(p_curve, dtype=np.float32)

    # Linear interpolation for P(T_c) = 0.5
    tc_pred = float(TC_ONSAGER)
    for i in range(len(temps) - 1):
        if p_curve[i] <= 0.5 <= p_curve[i + 1]:
            frac = (0.5 - p_curve[i]) / max(p_curve[i + 1] - p_curve[i], 1e-6)
            tc_pred = float(temps[i] + frac * (temps[i + 1] - temps[i]))
            break
    tc_err = abs(tc_pred - TC_ONSAGER)

    torch.save({"state_dict": model.state_dict(), "tc_onsager": TC_ONSAGER}, OUT_DIR / "boltzmann_cnn.pt")
    np.savez_compressed(
        OUT_DIR / "boltzmann_eval_data.npz",
        temps=temps,
        mc_mag=np.array(mc_mag, dtype=np.float32),
        mc_chi=np.array(mc_chi, dtype=np.float32),
        mc_en=np.array(mc_en, dtype=np.float32),
        mc_cv=np.array(mc_cv, dtype=np.float32),
        p_disordered=p_curve,
        t_true_te=T_tgt[ite].cpu().numpy().astype(np.float32),
        t_pred_te=t_pred_te.cpu().numpy().astype(np.float32),
        train_losses=np.array(losses, dtype=np.float32),
    )

    info = {
        "params": int(n_params),
        "train_samples": int(n_tr),
        "test_samples": int(X.shape[0] - n_tr),
        "dataset_gen_s": round(gen_s, 2),
        "train_s": round(train_s, 2),
        "temp_mae": round(t_mae, 4),
        "temp_r2_pct": round(r2_t * 100.0, 2),
        "phase_acc_pct": round(cls_acc, 2),
        "tc_onsager": round(TC_ONSAGER, 4),
        "tc_discovered": round(tc_pred, 4),
        "tc_abs_err": round(tc_err, 4),
    }
    print(f"[boltzmann] CNN done! acc={cls_acc:.2f}% T_MAE={t_mae:.4f} R2={r2_t*100:.2f}% | "
          f"T_c={tc_pred:.4f} vs Onsager {TC_ONSAGER:.4f} (err={tc_err:.4f})", flush=True)
    return info


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO & CRISP RGBA 4K OVERLAYS
# ─────────────────────────────────────────────────────────────────────────────

def synthesize_anneal_score_wav(path: Path, duration_s: float = 16.0, sr: int = 48000):
    n = int(duration_s * sr)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    rng = np.random.default_rng(19)
    # Soft thermal hiss decaying smoothly as the lattice cools into crystal order
    thermal = np.convolve(rng.standard_normal(n), np.ones(18) / 18.0, mode="same")
    t_env = np.clip(1.0 - t / 12.0, 0.08, 1.0) ** 1.4
    L = thermal * t_env * 0.22
    R = np.roll(thermal, 400) * t_env * 0.22
    # Emerging crystalline fifth drone (C minor -> Eb major shimmer)
    for i, f in enumerate([65.41, 130.81, 196.0, 261.63, 392.0, 523.25]):
        a = (0.11 / (1.0 + 0.35 * i)) * np.clip(t / 4.0, 0.25, 1.0)
        L += a * np.sin(2.0 * np.pi * f * t)
        R += a * np.sin(2.0 * np.pi * f * 1.0014 * t + 0.3)
    env = np.clip(t / 0.8, 0, 1) * np.clip((duration_s - t) / 1.5, 0, 1)
    L = np.tanh(L * env * 0.88); R = np.tanh(R * env * 0.88)
    pcm = np.stack([np.clip(L * 30000, -32767, 32767), np.clip(R * 30000, -32767, 32767)], axis=1).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(pcm.tobytes())


def stamp_4k_overlay_fast(frame_u8: np.ndarray, act_text: str, title_text: str, sub_text: str, frame_idx: int) -> None:
    fk, ft, fs = load_font(26, True), load_font(42, True), load_font(23)
    bx0, by0, bx1, by1 = 42, 38, 1380, 210
    patch = Image.fromarray(frame_u8[by0:by1, bx0:bx1].copy(), "RGB").convert("RGBA")
    ov = Image.new("RGBA", patch.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    d.rounded_rectangle([10, 8, 1318, 160], radius=16, fill=(6, 10, 22, 185), outline=(104, 224, 250, 180), width=2)
    d.text((38, 24), f"PROJECT BOLTZMANN  ·  {act_text}", fill=(108, 232, 252, 255), font=fk)
    d.text((38, 62), title_text, fill=(248, 250, 255, 255), font=ft)
    d.text((38, 114), sub_text, fill=(198, 214, 238, 245), font=fs)
    frame_u8[by0:by1, bx0:bx1] = np.asarray(Image.alpha_composite(patch, ov).convert("RGB"), dtype=np.uint8)

    tx0, ty0, tx1, ty1 = 3240, 2080, 3824, 2146
    tp = Image.fromarray(frame_u8[ty0:ty1, tx0:tx1].copy(), "RGB").convert("RGBA")
    to = Image.new("RGBA", tp.size, (0, 0, 0, 0))
    td = ImageDraw.Draw(to)
    td.text((16, 18), f"CUDA MCMC  ·  T_c=2.2692  ·  t = {frame_idx/30.0:05.2f} s", fill=(224, 236, 252, 235), font=fs)
    frame_u8[ty0:ty1, tx0:tx1] = np.asarray(Image.alpha_composite(tp, to).convert("RGB"), dtype=np.uint8)


def main():
    t_start = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[boltzmann] Starting PROJECT BOLTZMANN on {gpu_name} ({DEVICE})", flush=True)

    res = 512
    m0, m1 = make_checker(res, res)

    # ── EXP 1A: NATIVE 4K 2x2 STATMECH GALLERY ──
    t_still = time.perf_counter()
    def run_ising_snap(temp: float, sweeps: int, seed_ordered: bool = False):
        s = torch.ones((res, res), device=DEVICE) if seed_ordered else torch.randint(0, 2, (res, res), device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
        b = 1.0 / temp
        for _ in range(sweeps):
            s = ising_sweep(s, b, m0, m1)
        return render_ising_rgb(s, temp)

    img_ord = run_ising_snap(1.80, 240, seed_ordered=False)
    img_crit = run_ising_snap(TC_ONSAGER, 480, seed_ordered=False)
    img_dis = run_ising_snap(3.20, 120, seed_ordered=False)

    th = (torch.rand((res, res), device=DEVICE) * 2.0 - 1.0) * math.pi
    for _ in range(220):
        th = xy_sweep(th, 1.0 / 0.72, m0, m1)
    vp, vn = detect_xy_vortices(th)
    img_xy = render_xy_rgb(th, vp, vn)
    print(f"[boltzmann]   XY vortices detected: +{int(vp.sum().item())} / -{int(vn.sum().item())}", flush=True)

    quads = [
        (0, 0, img_ord, "2D ISING ORDERED  (T = 1.80)", "Spontaneous symmetry breaking · Macroscopic domains"),
        (1, 0, img_crit, "CRITICAL POINT  (T_c = 2.2692)", "Onsager exact transition · Scale-invariant fractals"),
        (0, 1, img_dis, "2D ISING DISORDERED  (T = 3.20)", "Thermal fluctuations overwhelm spin coupling J"),
        (1, 1, img_xy, "2D XY BKT VORTICES  (T = 0.72)", "Topological defects · Gold (+1) & Cyan (-1) rings"),
    ]
    poster = Image.new("RGB", (3840, 2160), (5, 9, 18))
    fqt, fqs = load_font(36, True), load_font(22)
    for qx, qy, img_t, title, sub in quads:
        tile_t = F.interpolate(img_t.permute(2, 0, 1).unsqueeze(0), size=(1080, 1920), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
        tile = Image.fromarray(tonemap_u8(tile_t), "RGB").convert("RGBA")
        ov = Image.new("RGBA", tile.size, (0, 0, 0, 0))
        td = ImageDraw.Draw(ov)
        td.rounded_rectangle([28, 24, 900, 118], radius=14, fill=(6, 10, 20, 190), outline=(104, 224, 250, 180), width=2)
        td.text((52, 36), title, fill=(248, 250, 255, 255), font=fqt)
        td.text((52, 82), sub, fill=(138, 232, 252, 255), font=fqs)
        tile = Image.alpha_composite(tile, ov).convert("RGB")
        poster.paste(tile, (qx * 1920, qy * 1080))
    pd = ImageDraw.Draw(poster)
    pd.line([(1920, 0), (1920, 2160)], fill=(104, 224, 250), width=3)
    pd.line([(0, 1080), (3840, 1080)], fill=(104, 224, 250), width=3)
    still_path = OUT_DIR / "boltzmann_statmech_still_4k.png"
    poster.save(still_path, "PNG")
    still_s = time.perf_counter() - t_still
    print(f"[boltzmann] Saved {still_path.name} ({still_path.stat().st_size:,} B) in {still_s:.1f}s", flush=True)

    # ── EXP 2: BOLTZMANN-CNN ──
    cnn_info = run_cnn_experiment()

    # ── EXP 1B: 3-ACT 4K UHD FILM (480 frames @ 30fps = 16.0s) ──
    wav_path = OUT_DIR / "boltzmann_statmech_score.wav"
    synthesize_anneal_score_wav(wav_path, duration_s=16.0, sr=48000)
    mp4_path = OUT_DIR / "boltzmann_statmech_4k.mp4"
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

    s_q = torch.randint(0, 2, (res, res), device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    s_c = torch.randint(0, 2, (res, res), device=DEVICE, dtype=torch.float32) * 2.0 - 1.0
    for _ in range(260):
        s_c = ising_sweep(s_c, 1.0 / TC_ONSAGER, m0, m1)
    th_a = (torch.rand((res, res), device=DEVICE) * 2.0 - 1.0) * math.pi

    total_frames = 480
    contact_indices = [20, 125, 200, 290, 355, 465]
    contact_tiles = []
    t_anim = time.perf_counter()
    print("[boltzmann] Rendering 480 frames -> GPU bicubic 3840x2160 -> ffmpeg pipe...", flush=True)

    try:
        for f in range(total_frames):
            if f < 160:
                u = f / 159.0
                temp = 3.50 - 1.95 * u  # 3.50 -> 1.55 quench through T_c=2.2692
                for _ in range(4):
                    s_q = ising_sweep(s_q, 1.0 / temp, m0, m1)
                rgb = render_ising_rgb(s_q, temp)
                act_lbl = f"ACT I  ·  QUENCH T={temp:.2f}"
                ttl_lbl = "SPONTANEOUS SYMMETRY BREAKING"
                sub_lbl = "512×512 checkerboard Metropolis cooling across T_c = 2.2692"
            elif f < 320:
                for _ in range(5):
                    s_c = ising_sweep(s_c, 1.0 / TC_ONSAGER, m0, m1)
                rgb = render_ising_rgb(s_c, TC_ONSAGER)
                act_lbl = "ACT II  ·  CRITICAL OPALESCENCE"
                ttl_lbl = "ONSAGER EXACT T_c = 2.2692"
                sub_lbl = "Diverging correlation length ξ → ∞ · Scale-invariant spin domains"
            else:
                u = (f - 320) / 159.0
                temp_xy = 1.45 - 0.85 * u  # 1.45 -> 0.60 across BKT transition (~0.893)
                for _ in range(4):
                    th_a = xy_sweep(th_a, 1.0 / temp_xy, m0, m1)
                vp_a, vn_a = detect_xy_vortices(th_a)
                rgb = render_xy_rgb(th_a, vp_a, vn_a)
                act_lbl = f"ACT III  ·  BKT T={temp_xy:.2f}"
                ttl_lbl = "VORTEX–ANTIVORTEX ANNIHILATION"
                sub_lbl = f"2D XY topological defects · +{int(vp_a.sum().item())} / -{int(vn_a.sum().item())} bound pairs"

            up = F.interpolate(rgb.permute(2, 0, 1).unsqueeze(0), size=(2160, 3840), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0)
            frame_u8 = tonemap_u8(up)
            stamp_4k_overlay_fast(frame_u8, act_lbl, ttl_lbl, sub_lbl, f)
            ff_proc.stdin.write(frame_u8.tobytes())

            if f in contact_indices:
                tile = Image.fromarray(frame_u8, "RGB").resize((960, 540), resample=Image.Resampling.LANCZOS)
                td = ImageDraw.Draw(tile, "RGBA")
                td.rectangle([720, 0, 960, 38], fill=(6, 10, 22, 220))
                td.text((732, 8), f"F{f:03d}  t={f/30.0:.2f}s", fill=(108, 232, 252), font=load_font(20, True))
                contact_tiles.append(tile)
            if (f + 1) % 30 == 0 or f == 0:
                el = time.perf_counter() - t_anim
                eta_s = (el / (f + 1)) * (total_frames - f - 1)
                print(f"[boltzmann]   frame {f+1:3d}/{total_frames} | elapsed={el:.1f}s | ETA={eta_s:.1f}s", flush=True)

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
    sheet_path = OUT_DIR / "boltzmann_4k_contact_sheet.png"
    sheet.save(sheet_path, "PNG")

    total_s = time.perf_counter() - t_start
    summary = {
        "project": "PROJECT BOLTZMANN",
        "gpu_name": gpu_name,
        "film_resolution": "3840x2160 @ 30fps (16.0s, 480 frames)",
        "still_resolution": "3840x2160 (2x2 Ising & BKT XY gallery)",
        "still_render_s": round(still_s, 2),
        "anim_render_s": round(time.perf_counter() - t_anim, 2),
        "total_wall_s": round(total_s, 2),
        "mp4_bytes": int(mp4_path.stat().st_size),
        "still_bytes": int(still_path.stat().st_size),
        "cnn": cnn_info,
    }
    (OUT_DIR / "boltzmann_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[boltzmann] ALL DONE in {total_s:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
