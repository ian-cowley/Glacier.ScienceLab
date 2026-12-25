#!/usr/bin/env python3
"""
EVO-X1 4K Scientific Publication Plate for PROJECT FEYNMAN.
Pure numpy + PIL (zero scipy/matplotlib required) using verified Cantarell & SourceCodePro fonts.

Generates: ./vault/feynman/feynman_quantum_plate_4k.png (3840x2160)
Panels:
  A. Exact 2D Split-Step Fourier Double-Slit Interference + Probability Current Vectors J = Im(ψ*∇ψ)
  B. Exact Analytical Quantum Barrier Tunneling Transmission T(E) vs E/V0 (3 barrier widths)
  C. FEYNMAN-FNO1d Training Loss & 1D Wavepacket Tunneling Density Overlay (|ψ_true|² vs |ψ_FNO|²)
  D. Quantum State Fidelity, Unitarity Error, Rel-L2, & CUDA Speedup (SSFM vs FNO1d)
"""

import json
import math
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
VAULT = "./vault/feynman"
OUT_PNG = os.path.join(VAULT, "feynman_quantum_plate_4k.png")
EVAL_NPZ = os.path.join(VAULT, "feynman_eval_data.npz")
SUMMARY_JSON = os.path.join(VAULT, "feynman_colab_summary.json")


def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf" if bold else "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
        "/usr/share/fonts/aajohan-comfortaa-fonts/Comfortaa-Bold.otf" if bold else "/usr/share/fonts/aajohan-comfortaa-fonts/Comfortaa-Regular.otf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_mono(size):
    candidates = [
        "/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-Regular.otf",
        "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf",
        "/usr/share/fonts/dejavu-sans-mono-fonts/DejaVuSansMono.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return load_font(size)


def compute_double_slit_2d(res=256, steps=165):
    L = 20.0
    xs = np.linspace(-L * 0.5, L * 0.5, res, dtype=np.float64)
    yy, xx = np.meshgrid(xs, xs, indexing="ij")
    dx = L / float(res)
    k = 2.0 * np.pi * np.fft.fftfreq(res, d=dx)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    k2 = kx * kx + ky * ky

    wall_x = np.abs(xx - (-1.2)) < 0.28
    slit_1 = np.abs(yy - 1.45) < 0.52
    slit_2 = np.abs(yy + 1.45) < 0.52
    barrier = (wall_x & (~(slit_1 | slit_2))).astype(np.float64)
    V = barrier * 30.0

    ex = np.clip((np.abs(xx) - 8.2) / 1.8, 0.0, 1.0) ** 2
    ey = np.clip((np.abs(yy) - 8.2) / 1.8, 0.0, 1.0) ** 2
    sponge = np.exp(-0.35 * (ex + ey))

    env = np.exp(-((xx + 5.2) ** 2) / (2.0 * 1.15 ** 2) - (yy ** 2) / (2.0 * 2.3 ** 2))
    psi = env * np.exp(1j * 5.2 * xx)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * dx * dx)

    dt = 0.015
    exp_k = np.exp(-1j * (0.5 * k2) * dt)
    exp_vh = np.exp(-1j * V * (0.5 * dt))

    for _ in range(steps):
        psi = psi * exp_vh
        psi = np.fft.ifft2(np.fft.fft2(psi) * exp_k)
        psi = psi * exp_vh * sponge

    # Probability current J = Im(psi* grad psi)
    dpsi_dy, dpsi_dx = np.gradient(psi, dx)
    jx = np.imag(np.conj(psi) * dpsi_dx)
    jy = np.imag(np.conj(psi) * dpsi_dy)
    return psi, barrier, jx, jy


def tunneling_transmission(e_over_v0, alpha):
    """Exact 1D rectangular barrier transmission T(E/V0), alpha = a * sqrt(2m V0)/hbar."""
    t = np.zeros_like(e_over_v0, dtype=np.float64)
    for i, eps in enumerate(e_over_v0):
        if eps <= 1e-6:
            t[i] = 0.0
        elif abs(eps - 1.0) < 1e-4:
            t[i] = 1.0 / (1.0 + 0.25 * alpha * alpha)
        elif eps < 1.0:
            kappa = alpha * math.sqrt(1.0 - eps)
            s = math.sinh(min(kappa, 25.0))
            t[i] = 1.0 / (1.0 + (s * s) / (4.0 * eps * (1.0 - eps)))
        else:
            q = alpha * math.sqrt(eps - 1.0)
            s = math.sin(q)
            t[i] = 1.0 / (1.0 + (s * s) / (4.0 * eps * (eps - 1.0)))
    return t


def phase_color_img(psi, barrier):
    prob = np.abs(psi) ** 2
    ref = max(float(np.quantile(prob, 0.996)), 1e-6)
    lum = np.clip((prob / (ref * 1.15)) ** 0.56, 0.0, 1.35)
    ph = np.angle(psi)
    h = ((ph / (2.0 * np.pi)) + 0.54) % 1.0
    r = np.clip(np.abs(h * 6.0 - 3.0) - 1.0, 0.0, 1.0)
    g = np.clip(2.0 - np.abs(h * 6.0 - 2.0), 0.0, 1.0)
    b = np.clip(2.0 - np.abs(h * 6.0 - 4.0), 0.0, 1.0)
    rgb = np.stack([0.16 + 0.84 * r, 0.16 + 0.84 * g, 0.16 + 0.84 * b], axis=-1)
    out = np.array([0.012, 0.018, 0.036]) + rgb * (lum[..., None] * 1.05)
    # Gold barrier wall
    out = out * (1.0 - 0.88 * barrier[..., None]) + np.array([0.95, 0.74, 0.34]) * (0.95 * barrier[..., None])
    out = np.clip(out ** (1.0 / 1.15), 0.0, 1.0)
    return (out * 255).astype(np.uint8)


def main():
    os.makedirs(VAULT, exist_ok=True)
    img = Image.new("RGB", (W, H), (6, 9, 17))
    draw = ImageDraw.Draw(img, "RGBA")

    for gx in range(0, W, 96):
        draw.line([(gx, 0), (gx, H)], fill=(18, 26, 44, 100), width=1)
    for gy in range(0, H, 96):
        draw.line([(0, gy), (W, gy)], fill=(18, 26, 44, 100), width=1)

    f_title = load_font(54, bold=True)
    f_sub = load_font(25, bold=False)
    f_panel = load_font(29, bold=True)
    f_label = load_font(21, bold=False)
    f_small = load_font(18, bold=False)
    f_mono = load_mono(20)
    f_big = load_font(44, bold=True)

    # Header
    draw.rectangle([0, 0, W, 150], fill=(8, 12, 24, 245))
    draw.line([(0, 150), (W, 150)], fill=(96, 206, 255, 225), width=3)
    draw.text((74, 28), "PROJECT FEYNMAN  ·  QUANTUM WAVE MECHANICS & SPECTRAL NEURAL PROPAGATOR", fill=(246, 249, 255), font=f_title)
    draw.text((76, 100), "2D Split-Step Fourier Double-Slit  |  Exact Barrier Tunneling T(E)  |  FEYNMAN-FNO1d CUDA Benchmark  |  EVO-X1 Plate", fill=(168, 188, 218), font=f_sub)

    eval_data = {}
    summary = {}
    if os.path.exists(EVAL_NPZ):
        npz = np.load(EVAL_NPZ)
        eval_data = {k: npz[k] for k in npz.files}
    if os.path.exists(SUMMARY_JSON):
        with open(SUMMARY_JSON, "r", encoding="utf-8") as fh:
            summary = json.load(fh)

    pad, gap, top_y = 56, 38, 188
    pw = (W - 2 * pad - gap) // 2
    ph = (H - top_y - pad - gap - 60) // 2
    p1 = (pad, top_y, pad + pw, top_y + ph)
    p2 = (pad + pw + gap, top_y, W - pad, top_y + ph)
    p3 = (pad, top_y + ph + gap, pad + pw, top_y + 2 * ph + gap)
    p4 = (pad + pw + gap, top_y + ph + gap, W - pad, top_y + 2 * ph + gap)

    def panel_box(box):
        draw.rounded_rectangle(box, radius=22, fill=(13, 18, 30), outline=(46, 66, 98), width=2)

    # ── PANEL A: 2D Double-Slit SSFM + Probability Current J ──
    panel_box(p1)
    draw.text((p1[0] + 34, p1[1] + 22), "A.  2D DOUBLE-SLIT INTERFERENCE  &  PROBABILITY CURRENT J", fill=(116, 218, 255), font=f_panel)
    draw.text((p1[0] + 34, p1[1] + 62), "Exact 256×256 Split-Step Fourier (165 steps on EVO-X1) · Brightness = |Ψ|² · Hue = arg(Ψ) · Arrows = J", fill=(154, 174, 206), font=f_label)

    psi2d, bar2d, jx, jy = compute_double_slit_2d(256, 165)
    ds_arr = phase_color_img(psi2d, bar2d)
    ds_im = Image.fromarray(ds_arr, mode="RGB")
    map_w = pw - 72
    map_h = ph - 140
    # Crop slightly top/bottom for wide crisp fill
    ch = int(256 * map_h / map_w)
    y0c = max(0, (256 - ch) // 2)
    ds_crop = ds_im.crop((0, y0c, 256, min(256, y0c + ch))).resize((map_w, map_h), Image.Resampling.BICUBIC)
    mx0, my0 = p1[0] + 36, p1[1] + 108
    img.paste(ds_crop, (mx0, my0))
    draw.rectangle([mx0, my0, mx0 + map_w, my0 + map_h], outline=(72, 98, 138), width=2)

    # Overlay sparse probability current vectors J
    j_mag = np.hypot(jx, jy)
    j_max = max(float(np.quantile(j_mag, 0.992)), 1e-6)
    step_g = 14
    for iy in range(y0c + 8, min(256, y0c + ch) - 8, step_g):
        for ix in range(10, 246, step_g):
            mag = j_mag[iy, ix]
            if mag < 0.08 * j_max:
                continue
            sx = mx0 + (ix / 256.0) * map_w
            sy = my0 + ((iy - y0c) / float(ch)) * map_h
            length = min(28.0, 10.0 + 20.0 * (mag / j_max))
            ux, uy = jx[iy, ix] / mag, jy[iy, ix] / mag
            ex, ey = sx + ux * length, sy + uy * length
            draw.line([(sx, sy), (ex, ey)], fill=(255, 255, 255, 195), width=2)
            draw.ellipse([ex - 2.5, ey - 2.5, ex + 2.5, ey + 2.5], fill=(255, 232, 160, 220))

    # ── PANEL B: Exact Analytical Quantum Tunneling Transmission T(E) ──
    panel_box(p2)
    draw.text((p2[0] + 34, p2[1] + 22), "B.  QUANTUM BARRIER TUNNELING  T(E)  vs.  E / V₀", fill=(250, 200, 102), font=f_panel)
    draw.text((p2[0] + 34, p2[1] + 62), "Exact analytical 1D rectangular barrier solution · Sub-barrier tunneling (E < V₀) & resonant transmission (E > V₀)", fill=(154, 174, 206), font=f_label)

    bx0, by0, bx1, by1 = p2[0] + 114, p2[1] + 124, p2[2] - 58, p2[3] - 96
    draw.rectangle([bx0, by0, bx1, by1], fill=(10, 14, 24), outline=(56, 76, 108), width=2)
    e_vals = np.linspace(0.01, 3.0, 600)
    # Shaded classically forbidden region E < V0
    x_v0 = bx0 + (1.0 / 3.0) * (bx1 - bx0)
    draw.rectangle([bx0, by0, x_v0, by1], fill=(120, 48, 62, 42))
    draw.line([(x_v0, by0), (x_v0, by1)], fill=(255, 128, 128, 180), width=2)
    draw.text((bx0 + 18, by0 + 18), "Classically forbidden\n(E < V₀ · tunneling)", fill=(255, 158, 158), font=f_small)

    for tv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        gy = by1 - tv * (by1 - by0)
        draw.line([(bx0, gy), (bx1, gy)], fill=(36, 48, 72), width=1)
        draw.text((bx0 - 66, gy - 12), f"{tv:.2f}", fill=(146, 166, 198), font=f_small)
    for ev in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        gx = bx0 + (ev / 3.0) * (bx1 - bx0)
        draw.line([(gx, by0), (gx, by1)], fill=(36, 48, 72), width=1)
        draw.text((gx - 18, by1 + 12), f"{ev:.1f}", fill=(146, 166, 198), font=f_small)

    curves = [
        (1.8, (112, 232, 204), "Narrow barrier  (α = 1.8)"),
        (3.2, (250, 206, 98), "Medium barrier  (α = 3.2)"),
        (5.2, (255, 108, 134), "Thick barrier     (α = 5.2)"),
    ]
    for idx, (alpha, col, lbl) in enumerate(curves):
        tv = tunneling_transmission(e_vals, alpha)
        pts = [(bx0 + (e / 3.0) * (bx1 - bx0), by1 - y * (by1 - by0)) for e, y in zip(e_vals, tv)]
        draw.line(pts, fill=col + (255,), width=4)
        ly = by1 - 148 + idx * 38
        lx = bx1 - 320
        draw.line([(lx, ly + 12), (lx + 38, ly + 12)], fill=col + (255,), width=5)
        draw.text((lx + 48, ly), lbl, fill=col, font=f_small)
    draw.text(((bx0 + bx1) // 2 - 54, by1 + 48), "Energy Ratio  E / V₀", fill=(172, 190, 220), font=f_label)

    # ── PANEL C: FNO1d 1D Tunneling Overlay + Loss Inset ──
    panel_box(p3)
    fno = summary.get("fno1d", {})
    draw.text((p3[0] + 34, p3[1] + 22), "C.  FEYNMAN-FNO1d  UNSEEN TEST TUNNELING  (|Ψ_true|² vs |Ψ_FNO|²)", fill=(122, 246, 194), font=f_panel)
    draw.text((p3[0] + 34, p3[1] + 62), f"1-shot Spectral Neural Propagator ({fno.get('params', 0):,} params) vs. 64-step exact Split-Step Fourier solver", fill=(154, 174, 206), font=f_label)

    cx0, cy0, cx1, cy1 = p3[0] + 104, p3[1] + 124, p3[2] - 58, p3[3] - 96
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(10, 14, 24), outline=(56, 76, 108), width=2)

    if "x_grid" in eval_data and "prob_true_ex" in eval_data:
        xg = eval_data["x_grid"]
        v_ex = eval_data["V_ex"][0]
        p_t = eval_data["prob_true_ex"][0]
        p_p = eval_data["prob_pred_ex"][0]
        p_0 = eval_data["psi0_prob_ex"][0]
        y_max = max(float(np.max(p_t)), float(np.max(p_p)), float(np.max(p_0)), 0.1) * 1.18
        v_max = max(float(np.max(v_ex)), 1.0)

        def to_xy(xx_arr, yy_arr, scale_y):
            pts = []
            for xv, yv in zip(xx_arr, yy_arr):
                px = cx0 + ((float(xv) + 10.0) / 20.0) * (cx1 - cx0)
                py = cy1 - np.clip(float(yv) / scale_y, 0.0, 1.0) * (cy1 - cy0)
                pts.append((px, py))
            return pts

        # Fill potential barrier
        v_pts = [(cx0, cy1)] + to_xy(xg, v_ex, v_max * 1.25) + [(cx1, cy1)]
        draw.polygon(v_pts, fill=(245, 182, 74, 52))
        draw.line(to_xy(xg, v_ex, v_max * 1.25), fill=(245, 182, 74, 170), width=2)

        # Initial packet (muted)
        draw.line(to_xy(xg, p_0, y_max), fill=(116, 144, 188, 170), width=2)
        # True SSFM
        draw.line(to_xy(xg, p_t, y_max), fill=(110, 212, 255, 255), width=5)
        # FNO1d prediction
        draw.line(to_xy(xg, p_p, y_max), fill=(122, 248, 188, 235), width=3)

        # Legend
        lx, ly = cx0 + 28, cy0 + 22
        draw.line([(lx, ly + 12), (lx + 34, ly + 12)], fill=(110, 212, 255), width=5)
        draw.text((lx + 44, ly), "Exact 64-step SSFM |Ψ|²", fill=(140, 224, 255), font=f_small)
        draw.line([(lx, ly + 42), (lx + 34, ly + 42)], fill=(122, 248, 188), width=4)
        draw.text((lx + 44, ly + 30), "FEYNMAN-FNO1d 1-shot |Ψ|²", fill=(122, 248, 188), font=f_small)
        draw.line([(lx, ly + 72), (lx + 34, ly + 72)], fill=(245, 182, 74), width=3)
        draw.text((lx + 44, ly + 60), "Potential Barrier V(x)", fill=(245, 198, 108), font=f_small)
        draw.line([(lx, ly + 102), (lx + 34, ly + 102)], fill=(136, 162, 200), width=2)
        draw.text((lx + 44, ly + 90), "Initial Wavepacket |Ψ₀|²", fill=(162, 182, 214), font=f_small)

        # Loss curve mini-inset top-right of Panel C
        losses = eval_data.get("train_losses", np.array([]))
        if len(losses) > 5:
            ix0, iy0, ix1, iy1 = cx1 - 440, cy0 + 18, cx1 - 18, cy0 + 204
            draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=12, fill=(7, 11, 20, 225), outline=(66, 92, 128), width=2)
            draw.text((ix0 + 14, iy0 + 10), f"Loss: {losses[0]:.3f} → {losses[-1]:.5f}", fill=(128, 246, 194), font=f_mono)
            ll = np.log10(np.maximum(losses.astype(np.float64), 1e-6))
            lmin, lmax = float(np.min(ll)), float(np.max(ll))
            if lmax <= lmin:
                lmax = lmin + 1.0
            lp = [
                (ix0 + 16 + (k / (len(ll) - 1)) * (ix1 - ix0 - 32), iy1 - 16 - ((v - lmin) / (lmax - lmin)) * (iy1 - iy0 - 54))
                for k, v in enumerate(ll[::max(1, len(ll) // 240)])
            ]
            draw.line(lp, fill=(122, 248, 188), width=3)
    draw.text(((cx0 + cx1) // 2 - 42, cy1 + 48), "Position x (a₀)", fill=(172, 190, 220), font=f_label)

    # ── PANEL D: Metrics & Speedup ──
    panel_box(p4)
    gpu_name = summary.get("gpu_name", "NVIDIA CUDA GPU")
    draw.text((p4[0] + 34, p4[1] + 22), "D.  QUANTUM PROPAGATOR ACCURACY  &  CUDA SPEEDUP", fill=(255, 166, 132), font=f_panel)
    draw.text((p4[0] + 34, p4[1] + 62), f"Benchmark on {gpu_name}  ·  1,000 held-out unseen potentials  (ħ = m = 1, N = 256 grid, ΔT = 1.6)", fill=(154, 174, 206), font=f_label)

    fid = fno.get("fidelity_pct", 0.0)
    unit_err = fno.get("unitarity_err", 0.0)
    rel_l2 = fno.get("rel_l2", 0.0)
    t_mae = fno.get("transmission_mae", 0.0)
    ssfm_ms = fno.get("ssfm_ms", 0.0)
    fno_ms = fno.get("fno_ms", 0.0)
    speedup = fno.get("speedup_x", 0.0)

    cards = [
        ("QUANTUM STATE FIDELITY", f"{fid:.2f}%", "Mean |⟨Ψ_FNO|Ψ_true⟩|²", (112, 246, 192)),
        ("INFERENCE SPEEDUP", f"{speedup:.1f}×", f"SSFM {ssfm_ms:.1f}ms → {fno_ms:.2f}ms", (250, 202, 98)),
        ("RELATIVE L2 ERROR", f"{rel_l2:.4f}", f"Transmission MAE = {t_mae:.4f}", (118, 212, 255)),
        ("UNITARITY ERROR", f"{unit_err:.4f}", "Mean |||Ψ_FNO||² − 1|", (255, 148, 122)),
    ]
    cw = (p4[2] - p4[0] - 108) // 2
    ch = 170
    for i, (kl, bv, sv, col) in enumerate(cards):
        ri, ci = divmod(i, 2)
        x0 = p4[0] + 38 + ci * (cw + 32)
        y0 = p4[1] + 128 + ri * (ch + 28)
        draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=18, fill=(20, 27, 42), outline=col + (165,), width=2)
        draw.text((x0 + 28, y0 + 22), kl, fill=(162, 182, 208), font=f_small)
        draw.text((x0 + 28, y0 + 56), bv, fill=col, font=f_big)
        draw.text((x0 + 28, y0 + 120), sv, fill=(196, 210, 230), font=f_label)

    # Bar comparison (scaled cleanly to max of both so bars never overflow panel!)
    by_bar = p4[1] + 536
    bar_x0 = p4[0] + 226
    bar_max = p4[2] - bar_x0 - 66
    b_denom = max(ssfm_ms, fno_ms, 1e-6)
    ss_w = max(46, int(bar_max * (ssfm_ms / b_denom)))
    fw = max(46, int(bar_max * (fno_ms / b_denom)))

    draw.text((p4[0] + 42, by_bar + 4), "EXACT SSFM", fill=(182, 200, 226), font=f_label)
    draw.rounded_rectangle([bar_x0, by_bar, bar_x0 + ss_w, by_bar + 36], radius=10, fill=(255, 128, 88))
    lx_s = bar_x0 + ss_w + 16 if ss_w < bar_max - 360 else bar_x0 + 18
    lc_s = (255, 168, 138) if ss_w < bar_max - 360 else (12, 14, 20)
    draw.text((lx_s, by_bar + 6), f"{ssfm_ms:.2f} ms / 1,000 trajs (cuFFT)", fill=lc_s, font=f_small)

    draw.text((p4[0] + 42, by_bar + 62), "FEYNMAN-FNO1d", fill=(122, 248, 192), font=f_label)
    draw.rounded_rectangle([bar_x0, by_bar + 58, bar_x0 + fw, by_bar + 94], radius=10, fill=(112, 246, 192))
    lx_f = bar_x0 + fw + 16 if fw < bar_max - 360 else bar_x0 + 18
    lc_f = (122, 248, 192) if fw < bar_max - 360 else (12, 14, 20)
    ratio_txt = f"{speedup:.1f}× faster" if speedup >= 1.0 else f"1-shot ({ssfm_ms/max(fno_ms,1e-6):.2f}× vs cuFFT)"
    draw.text((lx_f, by_bar + 64), f"{fno_ms:.2f} ms  ·  {ratio_txt}", fill=lc_f, font=f_small)

    # Fidelity histogram strip
    if "fidelities" in eval_data:
        fids = np.clip(eval_data["fidelities"], 0.85, 1.0)
        hx0, hy0, hx1, hy1 = p4[0] + 42, by_bar + 124, p4[2] - 42, p4[3] - 40
        draw.rectangle([hx0, hy0, hx1, hy1], fill=(10, 14, 24), outline=(56, 76, 108), width=2)
        draw.text((hx0 + 18, hy0 + 10), "TEST FIDELITY DISTRIBUTION  ·  1,000 unseen potentials (0.85 → 1.00)", fill=(166, 186, 214), font=f_small)
        hist, _ = np.histogram(fids, bins=40, range=(0.85, 1.0))
        hmax = max(int(np.max(hist)), 1)
        bw = (hx1 - hx0 - 48) / 40.0
        for i, c in enumerate(hist):
            bh = (c / hmax) * (hy1 - hy0 - 52)
            rx0 = hx0 + 24 + i * bw + 1
            ry0 = hy1 - 14 - bh
            draw.rectangle([rx0, ry0, rx0 + bw - 2, hy1 - 14], fill=(116, 240, 194, 215))

    draw.text((74, H - 54), f"PROJECT FEYNMAN  ·  Native 4K Gallery: {summary.get('still_resolution', '3840×2160')}  ·  Film: {summary.get('film_resolution', '3840×2160 @ 30fps')}  ·  Generated on EVO-X1 (24-core Linux)", fill=(128, 150, 182), font=f_label)

    img.save(OUT_PNG, "PNG")
    print(f"SAVED {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
