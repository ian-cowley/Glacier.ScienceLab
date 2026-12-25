#!/usr/bin/env python3
"""PROJECT PROMETHEUS — EVO-X1 4K Scientific Analysis Plate Generator (pure numpy + PIL).

Reads ./vault/prometheus/stage1/fno_eval_data.npz + stage1_fno_summary.json and renders
prometheus_fno_paper_plate_4k.png (3840x2160 publication-grade poster):
  - Top row: Held-out DNS vs. PROMETHEUS-FNO vorticity fields + absolute error map (t=+1,+3,+6)
  - Bottom left: Isotropic 2D Kinetic Energy Spectrum E(k) vs. Kraichnan k^-3 slope
  - Bottom center: 55-epoch training & validation relative L2 convergence curve
  - Bottom right: Autoregressive 6-step rollout L2 drift + GPU speedup readout
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VAULT_S1 = Path("./vault/prometheus/stage1")
OUT_PNG = VAULT_S1 / "prometheus_fno_paper_plate_4k.png"


def load_font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def vort_rgb(w: np.ndarray, vmax: float = 2.4) -> np.ndarray:
    v = np.clip(w / vmax, -1.0, 1.0)
    neg, pos = np.clip(-v, 0, 1), np.clip(v, 0, 1)
    r = 7 + pos ** 0.78 * 245 + neg ** 1.6 * 32
    g = 10 + pos ** 1.15 * 178 + neg ** 0.85 * 188
    b = 18 + pos ** 1.65 * 62 + neg ** 0.70 * 238
    return np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)


def err_rgb(e: np.ndarray, vmax: float = 1.2) -> np.ndarray:
    v = np.clip(e / vmax, 0, 1)
    return np.stack([v ** 0.7 * 255, (v ** 1.4) * 180, (v ** 2.4) * 90 + 18 * (1 - v)], axis=-1).clip(0, 255).astype(np.uint8)


def energy_spectrum_2d(w: np.ndarray):
    n = w.shape[0]
    w_hat = np.fft.fft2(w)
    k = np.fft.fftfreq(n) * n
    kx, ky = np.meshgrid(k, k, indexing="ij")
    kr = np.sqrt(kx * kx + ky * ky)
    k2 = np.where(kr == 0, 1.0, kr * kr)
    ke = 0.5 * (np.abs(w_hat) ** 2) / k2 / (n ** 4)
    k_bins = np.arange(1, n // 2)
    spec = np.zeros(len(k_bins), dtype=np.float64)
    for i, kb in enumerate(k_bins):
        mask = (kr >= kb - 0.5) & (kr < kb + 0.5)
        if np.any(mask):
            spec[i] = float(ke[mask].sum())
    return k_bins, spec


def draw_axes_plot(draw: ImageDraw.ImageDraw, box, title: str, f_lbl, f_sm, x_min, x_max, y_min, y_max, log_y=False, log_x=False, x_label="", y_label=""):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=14, fill=(11, 16, 25), outline=(42, 54, 76), width=2)
    draw.text((x0 + 24, y0 + 16), title, fill=(217, 178, 111), font=f_lbl)
    px0, py0, px1, py1 = x0 + 95, y0 + 78, x1 - 40, y1 - 74
    draw.rectangle((px0, py0, px1, py1), fill=(7, 10, 16), outline=(58, 72, 96), width=2)
    for i in range(1, 5):
        gy = py0 + (py1 - py0) * i // 5
        gx = px0 + (px1 - px0) * i // 5
        draw.line((px0, gy, px1, gy), fill=(26, 34, 48), width=1)
        draw.line((gx, py0, gx, py1), fill=(26, 34, 48), width=1)
    draw.text((px0 + (px1 - px0) // 2 - 80, py1 + 22), x_label, fill=(168, 180, 198), font=f_sm)
    draw.text((x0 + 18, py0 + (py1 - py0) // 2), y_label, fill=(168, 180, 198), font=f_sm)

    def map_pt(xv, yv):
        tx = (math.log10(max(xv, 1e-8)) - math.log10(x_min)) / (math.log10(x_max) - math.log10(x_min)) if log_x else (xv - x_min) / (x_max - x_min)
        ty = (math.log10(max(yv, 1e-12)) - math.log10(y_min)) / (math.log10(y_max) - math.log10(y_min)) if log_y else (yv - y_min) / (y_max - y_min)
        return (px0 + max(0, min(1, tx)) * (px1 - px0), py1 - max(0, min(1, ty)) * (py1 - py0))

    return map_pt


def main():
    ev = np.load(VAULT_S1 / "fno_eval_data.npz")
    meta = json.loads((VAULT_S1 / "stage1_fno_summary.json").read_text(encoding="utf-8"))

    poster = Image.new("RGB", (3840, 2160), (6, 9, 14))
    dr = ImageDraw.Draw(poster)
    f_t = load_font(54, bold=True)
    f_s = load_font(28, bold=False)
    f_l = load_font(28, bold=True)
    f_sm = load_font(22, bold=False)

    dr.text((90, 48), "PROJECT PROMETHEUS  |  FOURIER NEURAL OPERATOR (FNO2d) TURBULENCE BENCHMARK", fill=(217, 178, 111), font=f_t)
    dr.text((90, 116), f"{meta['gpu_name']}  •  {meta['fno_params']:,} params  •  1-step Rel L2 = {meta['final_test_1step_rel_l2']:.4f}  •  DNS {meta['dns_ms']:.1f}ms vs FNO {meta['fno_ms']:.1f}ms ({meta['speedup_x']}x speedup)", fill=(160, 174, 196), font=f_s)

    # Top row: Ground-truth DNS, FNO Rollout, Absolute Error for steps +1, +3, +6
    s_dns = ev["sample_dns"]
    s_fno = ev["sample_fno"]
    picks = [(0, "+1"), (2, "+3"), (5, "+6")]
    tw = 365
    gap = 40
    ox = 90
    oy = 210
    for gi, (idx, lbl) in enumerate(picks):
        gx = ox + gi * (3 * tw + gap * 2)
        for ci, (arr_im, cap, border) in enumerate([
            (vort_rgb(s_dns[idx]), f"DNS {lbl}", (94, 234, 212)),
            (vort_rgb(s_fno[idx]), f"FNO {lbl}", (217, 178, 111)),
            (err_rgb(np.abs(s_dns[idx] - s_fno[idx])), f"|Err| {lbl}", (244, 114, 182)),
        ]):
            tx = gx + ci * (tw + 14)
            im = Image.fromarray(arr_im).resize((tw, tw), Image.BILINEAR)
            poster.paste(im, (tx, oy + 40))
            dr.rectangle((tx - 2, oy + 38, tx + tw + 1, oy + 40 + tw + 1), outline=border, width=2)
            dr.text((tx + 10, oy + 4), cap, fill=border, font=f_l)

    # Second row of vortex frames + error scale label -> actually leave spacious clean scientific plots below!
    plot_y0, plot_y1 = 760, 2060

    # Plot 1: Isotropic 2D Energy Spectrum E(k)
    kb, e_dns = energy_spectrum_2d(s_dns[2])
    _, e_fno = energy_spectrum_2d(s_fno[2])
    mp1 = draw_axes_plot(dr, (90, plot_y0, 1290, plot_y1), "Isotropic Energy Spectrum E(k)  [Rollout +3]", f_l, f_sm, 1, 64, 1e-9, 1e-1, log_x=True, log_y=True, x_label="Wavenumber k (log)", y_label="E(k)")
    pts_d = [mp1(float(kb[i]), float(e_dns[i])) for i in range(len(kb))]
    pts_f = [mp1(float(kb[i]), float(e_fno[i])) for i in range(len(kb))]
    # Kraichnan k^-3 reference line
    ref_pts = [mp1(float(k), 0.18 * (float(k) ** -3.0)) for k in range(4, 38)]
    dr.line(ref_pts, fill=(148, 163, 184), width=3)
    dr.line(pts_d, fill=(94, 234, 212), width=6)
    dr.line(pts_f, fill=(217, 178, 111), width=5)
    dr.text((900, plot_y0 + 98), "── DNS Truth", fill=(94, 234, 212), font=f_sm)
    dr.text((900, plot_y0 + 132), "── PROMETHEUS-FNO", fill=(217, 178, 111), font=f_sm)
    dr.text((900, plot_y0 + 166), "── k^-3 Cascade", fill=(148, 163, 184), font=f_sm)

    # Plot 2: Training & Validation Relative L2 Convergence
    ltr = ev["loss_tr"]
    lte = ev["loss_te"]
    ymax = max(0.35, float(max(ltr.max(), lte.max())) * 1.1)
    mp2 = draw_axes_plot(dr, (1330, plot_y0, 2530, plot_y1), "FNO2d Training & Held-Out Convergence", f_l, f_sm, 1, len(ltr), 0.0, ymax, x_label="Epoch", y_label="Rel L2")
    dr.line([mp2(i + 1, float(ltr[i])) for i in range(len(ltr))], fill=(94, 234, 212), width=5)
    dr.line([mp2(i + 1, float(lte[i])) for i in range(len(lte))], fill=(217, 178, 111), width=5)
    dr.text((2160, plot_y0 + 98), "── Train Rel L2", fill=(94, 234, 212), font=f_sm)
    dr.text((2160, plot_y0 + 132), "── Test 1-step", fill=(217, 178, 111), font=f_sm)

    # Plot 3: 6-Step Autoregressive Rollout Error Bar Chart
    re_arr = ev["roll_err"]
    rmax = max(0.35, float(re_arr.max()) * 1.2)
    mp3 = draw_axes_plot(dr, (2570, plot_y0, 3750, plot_y1), "6-Step Autoregressive Rollout Relative L2", f_l, f_sm, 0.5, 6.5, 0.0, rmax, x_label="Rollout Step (dt=0.5s)", y_label="Rel L2")
    for i, val in enumerate(re_arr):
        px, py = mp3(i + 1, float(val))
        _, py0 = mp3(i + 1, 0.0)
        dr.rectangle((px - 42, py, px + 42, py0), fill=(217, 178, 111), outline=(255, 240, 195), width=2)
        dr.text((px - 36, py - 34), f"{val:.3f}", fill=(255, 240, 195), font=f_sm)

    poster.save(OUT_PNG)
    print(f"[evox1-fno] Saved {OUT_PNG} ({OUT_PNG.stat().st_size:,} B)", flush=True)


if __name__ == "__main__":
    main()
