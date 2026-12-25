#!/usr/bin/env python3
"""
EVO-X1 4K Scientific Plate Generator for PROJECT EINSTEIN.
Pure numpy + PIL (zero scipy/matplotlib required).

Generates: ./vault/einstein/einstein_kerr_shadow_plate_4k.png (3840x2160)
Panels:
  1. Exact Bardeen-Kerr Black Hole Shadow Contours for a* in {0.0, 0.5, 0.85, 0.96, 0.998}
  2. 28 Exact 2D Schwarzschild Null Geodesic Trajectories (RK4, b in [0.5, 3.0] b_crit)
  3. EINSTEIN-SIREN Training Loss Curve & Test Error Metrics
  4. RK4 vs EINSTEIN-SIREN Throughput & Speedup Comparison + Capture Accuracy
"""
import json
import math
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
VAULT = "./vault/einstein"
OUT_PNG = os.path.join(VAULT, "einstein_kerr_shadow_plate_4k.png")
EVAL_NPZ = os.path.join(VAULT, "siren_eval_data.npz")
SUMMARY_JSON = os.path.join(VAULT, "einstein_colab_summary.json")


def load_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf" if bold else "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
        "/usr/share/fonts/aajohan-comfortaa-fonts/Comfortaa-Bold.otf" if bold else "/usr/share/fonts/aajohan-comfortaa-fonts/Comfortaa-Regular.otf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/liberation-sans/LiberationSans-Bold.ttf" if bold else "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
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
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/liberation-mono/LiberationMono-Regular.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return load_font(size)


def kerr_shadow_contour(a_star, n=1200):
    """
    Exact Bardeen (1973) equatorial observer (theta_0 = pi/2) shadow boundary
    in geometric units (M = 1, r_s = 2M).
    Returns (alpha, beta) arrays for the closed contour.
    """
    if a_star < 1e-6:
        phi = np.linspace(0.0, 2.0 * np.pi, n)
        r_sh = 3.0 * math.sqrt(3.0)  # 5.196 M
        return r_sh * np.cos(phi), r_sh * np.sin(phi)

    # Prograde (r1) and retrograde (r2) equatorial photon orbit radii
    r1 = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(-a_star)))
    r2 = 2.0 * (1.0 + math.cos((2.0 / 3.0) * math.acos(a_star)))
    r = np.linspace(r1 + 1e-5, r2 - 1e-5, n)

    # Bardeen impact parameters (xi, eta) for spherical photon orbits
    xi = -(r * r * (r - 3.0) + a_star * a_star * (r + 1.0)) / (a_star * (r - 1.0))
    eta = -(r * r * r * (r * (r - 3.0) ** 2 - 4.0 * a_star * a_star)) / (a_star * a_star * (r - 1.0) ** 2)

    valid = eta >= 0.0
    xi = xi[valid]
    eta = eta[valid]
    alpha_pos = -xi
    beta_pos = np.sqrt(np.maximum(eta, 0.0))

    alpha = np.concatenate([alpha_pos, alpha_pos[::-1], [alpha_pos[0]]])
    beta = np.concatenate([beta_pos, -beta_pos[::-1], [beta_pos[0]]])
    return alpha, beta


def integrate_schwarzschild_rays(r_s=1.0, n_rays=28):
    """
    Exact 2D Schwarzschild null geodesic RK4 integration:
      d^2 x / d lam^2 = -1.5 * r_s * h^2 * x / |x|^5
    with h = |x x v| (constant of motion).
    """
    b_crit = 1.5 * math.sqrt(3.0) * r_s  # ~2.598 r_s
    b_factors = np.linspace(0.45, 3.05, n_rays)
    rays = []
    for bf in b_factors:
        b = bf * b_crit
        pos = np.array([-11.0 * r_s, b], dtype=np.float64)
        vel = np.array([1.0, 0.0], dtype=np.float64)
        h = pos[0] * vel[1] - pos[1] * vel[0]
        h2 = h * h

        def accel(p):
            r2 = p[0] * p[0] + p[1] * p[1]
            r = math.sqrt(max(r2, 1e-4))
            r5 = r2 * r2 * r
            c = -1.5 * r_s * h2 / r5
            return np.array([c * p[0], c * p[1]], dtype=np.float64)

        pts = [pos.copy()]
        captured = False
        for _ in range(950):
            r = math.hypot(pos[0], pos[1])
            if r <= 1.02 * r_s:
                captured = True
                break
            if r > 14.5 * r_s and pos[0] > 0.0:
                break
            dt = float(np.clip(0.055 * (r - 0.55 * r_s), 0.008, 0.16))
            k1p = vel
            k1v = accel(pos)
            k2p = vel + 0.5 * dt * k1v
            k2v = accel(pos + 0.5 * dt * k1p)
            k3p = vel + 0.5 * dt * k2v
            k3v = accel(pos + 0.5 * dt * k2p)
            k4p = vel + dt * k3v
            k4v = accel(pos + dt * k3p)
            pos = pos + (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
            vel = vel + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
            pts.append(pos.copy())
        rays.append((bf, captured, np.array(pts)))
    return rays, b_crit


def draw_rounded_panel(draw, box, radius=24, fill=(14, 19, 30), outline=(44, 62, 92), width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def main():
    os.makedirs(VAULT, exist_ok=True)
    img = Image.new("RGB", (W, H), (6, 9, 16))
    draw = ImageDraw.Draw(img, "RGBA")

    # Subtle background grid
    for gx in range(0, W, 96):
        draw.line([(gx, 0), (gx, H)], fill=(18, 25, 40, 110), width=1)
    for gy in range(0, H, 96):
        draw.line([(0, gy), (W, gy)], fill=(18, 25, 40, 110), width=1)

    # Fonts
    f_title = load_font(56, bold=True)
    f_sub = load_font(26, bold=False)
    f_panel = load_font(30, bold=True)
    f_label = load_font(22, bold=False)
    f_mono = load_mono(20)
    f_big = load_font(44, bold=True)
    f_small = load_font(18, bold=False)

    # Header bar
    draw.rectangle([0, 0, W, 152], fill=(9, 13, 24, 245))
    draw.line([(0, 152), (W, 152)], fill=(235, 166, 68, 220), width=3)
    draw.text((76, 30), "PROJECT EINSTEIN  ·  RELATIVISTIC OPTICS & NEURAL GEODESIC SURROGATE", fill=(246, 248, 255), font=f_title)
    draw.text((78, 102), "Bardeen–Kerr Shadow Contours (a* = 0 → 0.998)  |  Exact 2D Schwarzschild Null Geodesics  |  EINSTEIN-SIREN CUDA Benchmark  |  EVO-X1 Plate", fill=(168, 186, 214), font=f_sub)

    # Load Colab eval data if available
    eval_data = {}
    summary = {}
    if os.path.exists(EVAL_NPZ):
        npz = np.load(EVAL_NPZ)
        eval_data = {k: npz[k] for k in npz.files}
    if os.path.exists(SUMMARY_JSON):
        with open(SUMMARY_JSON, "r", encoding="utf-8") as fh:
            summary = json.load(fh)

    # Panel geometry (2x2 clean grid)
    pad = 56
    gap = 40
    top_y = 192
    pw = (W - 2 * pad - gap) // 2
    ph = (H - top_y - pad - gap - 64) // 2

    p1 = (pad, top_y, pad + pw, top_y + ph)
    p2 = (pad + pw + gap, top_y, W - pad, top_y + ph)
    p3 = (pad, top_y + ph + gap, pad + pw, top_y + 2 * ph + gap)
    p4 = (pad + pw + gap, top_y + ph + gap, W - pad, top_y + 2 * ph + gap)

    # ── PANEL 1: Bardeen-Kerr Shadow Contours ──
    draw_rounded_panel(draw, p1)
    draw.text((p1[0] + 36, p1[1] + 24), "A.  BARDEEN–KERR BLACK HOLE SHADOW  (θ₀ = 90°, M = 1)", fill=(248, 200, 108), font=f_panel)
    draw.text((p1[0] + 36, p1[1] + 64), "Exact analytical prograde / retrograde spherical photon orbit boundaries (frame dragging shift)", fill=(154, 174, 206), font=f_label)

    cx1 = (p1[0] + p1[2]) // 2 - 40
    cy1 = (p1[1] + p1[3]) // 2 + 44
    scale1 = 56.0  # pixels per M
    # Axes & rings
    for r_m in [2, 4, 6]:
        rr = int(r_m * scale1)
        draw.ellipse([cx1 - rr, cy1 - rr, cx1 + rr, cy1 + rr], outline=(40, 56, 82, 160), width=1)
        draw.text((cx1 + rr + 6, cy1 + 6), f"{r_m}M", fill=(95, 118, 150), font=f_small)
    draw.line([(p1[0] + 60, cy1), (p1[2] - 460, cy1)], fill=(65, 86, 120, 180), width=2)
    draw.line([(cx1, p1[1] + 120), (cx1, p1[3] - 54)], fill=(65, 86, 120, 180), width=2)
    draw.text((p1[2] - 585, cy1 - 32), "α / M", fill=(160, 182, 214), font=f_small)
    draw.text((cx1 + 14, p1[1] + 116), "β / M", fill=(160, 182, 214), font=f_small)

    spins = [
        (0.0, (128, 188, 255), "a* = 0.000  (Schwarzschild)"),
        (0.5, (112, 232, 204), "a* = 0.500"),
        (0.85, (250, 212, 102), "a* = 0.850"),
        (0.96, (255, 142, 74), "a* = 0.960"),
        (0.998, (255, 82, 118), "a* = 0.998  (Extremal Kerr)"),
    ]
    # Fill extremal Kerr shadow softly
    a_ext, b_ext = kerr_shadow_contour(0.998)
    poly_ext = [(cx1 + x * scale1, cy1 - y * scale1) for x, y in zip(a_ext, b_ext)]
    draw.polygon(poly_ext, fill=(10, 8, 18, 220))

    # Draw Event Horizon reference for Schwarzschild (r=2M)
    r_eh = int(2.0 * scale1)
    draw.ellipse([cx1 - r_eh, cy1 - r_eh, cx1 + r_eh, cy1 + r_eh], fill=(4, 5, 10, 255), outline=(90, 96, 120, 140), width=2)
    draw.text((cx1 - 44, cy1 - 12), "r = 2M", fill=(130, 138, 164), font=f_small)

    for idx, (a_val, col, lbl) in enumerate(spins):
        al, be = kerr_shadow_contour(a_val)
        pts = [(cx1 + float(x) * scale1, cy1 - float(y) * scale1) for x, y in zip(al, be)]
        draw.line(pts, fill=col + (255,), width=4 if a_val in (0.0, 0.998) else 3)
        ly = p1[1] + 150 + idx * 46
        lx = p1[2] - 430
        draw.line([(lx, ly + 12), (lx + 42, ly + 12)], fill=col + (255,), width=5)
        draw.text((lx + 54, ly), lbl, fill=col, font=f_label)

    # Callout note (placed cleanly below legend, away from horizontal axis)
    draw.text((p1[2] - 430, p1[1] + 492), "Prograde edge shifts left\n(co-rotating photons orbit\ncloser to horizon: r₁ → M)\n\nD-shaped flattening appears\nat a* > 0.90 (EHT regime).", fill=(176, 194, 220), font=f_small)

    # ── PANEL 2: Exact 2D Schwarzschild Null Geodesics ──
    draw_rounded_panel(draw, p2)
    draw.text((p2[0] + 36, p2[1] + 24), "B.  EXACT SCHWARZSCHILD NULL GEODESICS  (28 RK4 RAYS)", fill=(120, 212, 255), font=f_panel)
    draw.text((p2[0] + 36, p2[1] + 64), "d²x/dλ² = −1.5 r_s h² x / |x|⁵   ·   Critical impact parameter b_crit = (3√3 / 2) r_s ≈ 2.598 r_s", fill=(154, 174, 206), font=f_label)

    cx2 = p2[0] + (p2[2] - p2[0]) // 2 + 40
    cy2 = p2[3] - 110
    scale2 = 52.0  # pixels per r_s
    # Draw ISCO (3 r_s), Photon Sphere (1.5 r_s), Event Horizon (1.0 r_s)
    r_isco = int(3.0 * scale2)
    r_ph = int(1.5 * scale2)
    r_h = int(1.0 * scale2)
    draw.ellipse([cx2 - r_isco, cy2 - r_isco, cx2 + r_isco, cy2 + r_isco], outline=(90, 140, 210, 110), width=2)
    draw.ellipse([cx2 - r_ph, cy2 - r_ph, cx2 + r_ph, cy2 + r_ph], outline=(255, 194, 72, 220), width=3)
    draw.ellipse([cx2 - r_h, cy2 - r_h, cx2 + r_h, cy2 + r_h], fill=(2, 2, 5, 255), outline=(220, 226, 240, 180), width=2)

    rays, b_crit = integrate_schwarzschild_rays(r_s=1.0, n_rays=28)
    for bf, cap, pts in rays:
        screen_pts = []
        for x, y in pts:
            sx = cx2 + x * scale2
            sy = cy2 - y * scale2
            if p2[0] + 28 <= sx <= p2[2] - 28 and p2[1] + 112 <= sy <= p2[3] - 28:
                screen_pts.append((sx, sy))
        if len(screen_pts) >= 2:
            if cap:
                col = (255, 92, 92, 220)
            elif abs(bf - 1.0) < 0.22:
                col = (255, 214, 96, 245)
            else:
                col = (94, 198, 255, 210)
            draw.line(screen_pts, fill=col, width=3 if abs(bf - 1.0) < 0.22 else 2)

    # Legend for Panel 2
    draw.text((p2[0] + 44, p2[1] + 126), "●  Captured rays  (b < b_crit)", fill=(255, 108, 108), font=f_small)
    draw.text((p2[0] + 44, p2[1] + 158), "●  Photon-ring grazing  (b ≈ 2.598 r_s)", fill=(255, 214, 96), font=f_small)
    draw.text((p2[0] + 44, p2[1] + 190), "●  Deflected escaping rays  (b > b_crit)", fill=(104, 204, 255), font=f_small)
    draw.text((cx2 - 120, cy2 + r_h + 18), "Photon sphere (1.5 r_s) · ISCO (3.0 r_s)", fill=(255, 204, 102), font=f_small)

    # ── PANEL 3: EINSTEIN-SIREN Training Loss Curve ──
    draw_rounded_panel(draw, p3)
    draw.text((p3[0] + 36, p3[1] + 24), "C.  EINSTEIN-SIREN  CONVERGENCE  (4-LAYER SINUSOIDAL MLP)", fill=(132, 244, 196), font=f_panel)
    siren_info = summary.get("siren", {})
    n_params = siren_info.get("params", 0)
    n_steps = siren_info.get("steps", 1600)
    n_train = siren_info.get("train_samples", 200000)
    draw.text((p3[0] + 36, p3[1] + 64), f"Trained from scratch on {n_train:,} exact RK4 geodesics  ·  {n_params:,} params  ·  {n_steps:,} Adam + CosineAnnealing steps", fill=(154, 174, 206), font=f_label)

    # Plot box
    bx0, by0, bx1, by1 = p3[0] + 124, p3[1] + 132, p3[2] - 64, p3[3] - 96
    draw.rectangle([bx0, by0, bx1, by1], fill=(10, 14, 23), outline=(56, 76, 108), width=2)

    losses = eval_data.get("train_losses", np.array([]))
    if len(losses) > 1:
        log_l = np.log10(np.maximum(losses.astype(np.float64), 1e-6))
        y_min = math.floor(float(np.min(log_l)) * 2.0) / 2.0
        y_max = math.ceil(float(np.max(log_l)) * 2.0) / 2.0
        if y_max <= y_min:
            y_max = y_min + 1.0
        # Grid lines
        for g in np.linspace(y_min, y_max, 5):
            gy = by1 - (g - y_min) / (y_max - y_min) * (by1 - by0)
            draw.line([(bx0, gy), (bx1, gy)], fill=(36, 48, 72), width=1)
            draw.text((bx0 - 94, gy - 12), f"1e{g:+.1f}", fill=(142, 162, 192), font=f_small)
        for frac in [0.0, 0.25, 0.5, 0.75, 1.0]:
            gx = bx0 + frac * (bx1 - bx0)
            draw.line([(gx, by0), (gx, by1)], fill=(36, 48, 72), width=1)
            st = int(round(frac * n_steps))
            draw.text((gx - 22, by1 + 14), f"{st}", fill=(142, 162, 192), font=f_small)
        pts_l = []
        for idx, lv in enumerate(log_l):
            px = bx0 + (idx / max(len(log_l) - 1, 1)) * (bx1 - bx0)
            py = by1 - (lv - y_min) / (y_max - y_min) * (by1 - by0)
            pts_l.append((px, py))
        draw.line(pts_l, fill=(108, 246, 188, 255), width=4)
        # Annotate start & end
        draw.text((bx0 + 18, by0 + 18), f"start loss = {losses[0]:.4f}", fill=(180, 210, 232), font=f_mono)
        draw.text((bx1 - 310, by0 + 18), f"final loss = {losses[-1]:.5f}", fill=(132, 244, 196), font=f_mono)
    else:
        draw.text((bx0 + 40, (by0 + by1) // 2), "Waiting for siren_eval_data.npz...", fill=(200, 140, 100), font=f_panel)
    draw.text(((bx0 + bx1) // 2 - 80, by1 + 48), "Optimization Step", fill=(168, 188, 218), font=f_label)

    # ── PANEL 4: Metrics Dashboard & Speedup ──
    draw_rounded_panel(draw, p4)
    draw.text((p4[0] + 36, p4[1] + 24), "D.  NEURAL SURROGATE ACCURACY  &  CUDA SPEEDUP", fill=(255, 164, 128), font=f_panel)
    gpu_name = summary.get("gpu_name", "NVIDIA CUDA GPU")
    draw.text((p4[0] + 36, p4[1] + 64), f"Benchmark on {gpu_name}  ·  40,000 held-out unseen test rays  (inclination, azimuth, impact)", fill=(154, 174, 206), font=f_label)

    cap_acc = siren_info.get("capture_accuracy_pct", 0.0)
    defl_mae = siren_info.get("deflection_mae_rad", 0.0)
    dopp_mae = siren_info.get("doppler_mae", 0.0)
    disk_mae = siren_info.get("disk_r_mae_rs", 0.0)
    rk4_ms = siren_info.get("rk4_ms", 0.0)
    siren_ms = siren_info.get("siren_ms", 0.0)
    speedup = siren_info.get("speedup_x", 0.0)

    cards = [
        ("CAPTURE ACCURACY", f"{cap_acc:.2f}%", "40k unseen rays", (112, 240, 188)),
        ("INFERENCE SPEEDUP", f"{speedup:.1f}×", f"RK4 {rk4_ms:.1f}ms → {siren_ms:.2f}ms", (255, 200, 92)),
        ("DEFLECTION MAE", f"{defl_mae:.4f} rad", f"≈ {math.degrees(defl_mae):.2f}° avg error", (120, 208, 255)),
        ("DOPPLER g-FACTOR MAE", f"{dopp_mae:.4f}", f"Disk r MAE = {disk_mae:.3f} r_s", (255, 146, 118)),
    ]
    cw = (p4[2] - p4[0] - 112) // 2
    ch = 166
    for i, (k_lbl, big_val, sub_val, col) in enumerate(cards):
        r_idx, c_idx = divmod(i, 2)
        x0 = p4[0] + 40 + c_idx * (cw + 32)
        y0 = p4[1] + 132 + r_idx * (ch + 28)
        draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=18, fill=(20, 27, 42), outline=col + (160,), width=2)
        draw.text((x0 + 28, y0 + 22), k_lbl, fill=(162, 180, 206), font=f_small)
        draw.text((x0 + 28, y0 + 56), big_val, fill=col, font=f_big)
        draw.text((x0 + 28, y0 + 118), sub_val, fill=(196, 208, 228), font=f_label)

    # Bar comparison for RK4 vs SIREN
    by_bar = p4[1] + 528
    bar_x0 = p4[0] + 220
    bar_max_w = p4[2] - bar_x0 - 80
    draw.text((p4[0] + 44, by_bar), "EXACT RK4", fill=(180, 198, 224), font=f_label)
    draw.rounded_rectangle([bar_x0, by_bar + 2, bar_x0 + bar_max_w, by_bar + 34], radius=10, fill=(255, 128, 86))
    draw.text((bar_x0 + 18, by_bar + 5), f"{rk4_ms:.2f} ms / 40k rays", fill=(12, 14, 20), font=f_small)

    draw.text((p4[0] + 44, by_bar + 56), "EINSTEIN-SIREN", fill=(132, 244, 196), font=f_label)
    siren_w = max(46, int(bar_max_w * (siren_ms / max(rk4_ms, 1e-6)))) if rk4_ms > 0 else 80
    draw.rounded_rectangle([bar_x0, by_bar + 58, bar_x0 + siren_w, by_bar + 90], radius=10, fill=(112, 240, 188))
    label_x = bar_x0 + siren_w + 18 if siren_w < bar_max_w - 280 else bar_x0 + 18
    label_col = (132, 244, 196) if siren_w < bar_max_w - 280 else (12, 14, 20)
    draw.text((label_x, by_bar + 61), f"{siren_ms:.2f} ms  ({speedup:.1f}× faster)", fill=label_col, font=f_small)

    # Prediction scatter strip (true vs predicted deflection angle)
    if "y_test_defl" in eval_data and "pred_defl" in eval_data:
        sx0, sy0, sx1, sy1 = p4[0] + 44, by_bar + 122, p4[2] - 44, p4[3] - 40
        draw.rectangle([sx0, sy0, sx1, sy1], fill=(10, 14, 23), outline=(56, 76, 108), width=2)
        draw.text((sx0 + 18, sy0 + 12), "TEST SET PARITY  ·  Predicted vs. True Gravitational Deflection Angle (rad)", fill=(166, 186, 214), font=f_small)
        yt = eval_data["y_test_defl"].astype(np.float64)
        yp = eval_data["pred_defl"].astype(np.float64)
        # Sample up to 900 dots
        step = max(1, len(yt) // 900)
        yt = yt[::step]
        yp = yp[::step]
        v_min = float(min(np.min(yt), 0.0))
        v_max = float(max(np.max(yt), 1.0))
        px0, py0, px1, py1 = sx0 + 36, sy0 + 44, sx1 - 36, sy1 - 24
        draw.line([(px0, py1), (px1, py0)], fill=(255, 200, 92, 160), width=2)
        for tv, pv in zip(yt, yp):
            xx = px0 + np.clip((tv - v_min) / (v_max - v_min), 0.0, 1.0) * (px1 - px0)
            yy = py1 - np.clip((pv - v_min) / (v_max - v_min), 0.0, 1.0) * (py1 - py0)
            draw.ellipse([xx - 2.5, yy - 2.5, xx + 2.5, yy + 2.5], fill=(116, 214, 255, 190))

    # Footer
    film_res = summary.get("film_resolution", "3840×2160 @ 30fps")
    still_res = summary.get("still_resolution", "3840×2160")
    draw.text((76, H - 56), f"PROJECT EINSTEIN  ·  Native 4K Still: {still_res}  ·  Film: {film_res}  ·  Metric: Schwarzschild & Bardeen–Kerr (G=c=1)  ·  Generated on EVO-X1 (24-core Linux)", fill=(128, 148, 180), font=f_label)

    img.save(OUT_PNG, "PNG", optimize=False)
    print(f"SAVED {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
