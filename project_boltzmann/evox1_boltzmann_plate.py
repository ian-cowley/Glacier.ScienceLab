#!/usr/bin/env python3
"""
EVO-X1 4K Scientific Publication Plate for PROJECT BOLTZMANN.
Pure numpy + PIL using verified Cantarell & SourceCodePro fonts.
"""
import json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
VAULT = "./vault/boltzmann"
OUT_PNG = os.path.join(VAULT, "boltzmann_statmech_plate_4k.png")
EVAL_NPZ = os.path.join(VAULT, "boltzmann_eval_data.npz")
SUMMARY_JSON = os.path.join(VAULT, "boltzmann_colab_summary.json")
TC = 2.0 / math.log(1.0 + math.sqrt(2.0))


def load_font(size, bold=False):
    for p in [
        "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf" if bold else "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    ]:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()


def load_mono(size):
    for p in ["/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-Regular.otf", "/usr/share/fonts/adwaita-mono-fonts/AdwaitaMono-Regular.ttf"]:
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return load_font(size)


def onsager_mag(T_arr):
    out = np.zeros_like(T_arr, dtype=np.float64)
    m = T_arr < TC
    s = np.sinh(2.0 / T_arr[m])
    out[m] = np.maximum(1.0 - (s ** -4), 0.0) ** 0.125
    return out


def main():
    os.makedirs(VAULT, exist_ok=True)
    img = Image.new("RGB", (W, H), (5, 9, 18))
    draw = ImageDraw.Draw(img, "RGBA")
    for gx in range(0, W, 96): draw.line([(gx, 0), (gx, H)], fill=(16, 28, 46, 100), width=1)
    for gy in range(0, H, 96): draw.line([(0, gy), (W, gy)], fill=(16, 28, 46, 100), width=1)

    ft = load_font(54, True); fs = load_font(25); fp = load_font(29, True); fl = load_font(21); fml = load_font(18); fm = load_mono(20); fb = load_font(44, True)
    draw.rectangle([0, 0, W, 150], fill=(7, 13, 26, 245))
    draw.line([(0, 150), (W, 150)], fill=(104, 224, 250, 230), width=3)
    draw.text((74, 28), "PROJECT BOLTZMANN  ·  2D ISING PHASE TRANSITION & BKT VORTICES", fill=(246, 250, 255), font=ft)
    draw.text((76, 100), "Onsager Exact Solution  |  Susceptibility & Heat Capacity Divergence  |  BOLTZMANN-CNN Critical Point Discovery  |  EVO-X1 Plate", fill=(168, 194, 222), font=fs)

    ev = dict(np.load(EVAL_NPZ)) if os.path.exists(EVAL_NPZ) else {}
    sm = json.load(open(SUMMARY_JSON, "r", encoding="utf-8")) if os.path.exists(SUMMARY_JSON) else {}
    cn = sm.get("cnn", {})

    pad, gap, top_y = 56, 38, 188
    pw = (W - 2 * pad - gap) // 2
    ph = (H - top_y - pad - gap - 60) // 2
    p1 = (pad, top_y, pad + pw, top_y + ph)
    p2 = (pad + pw + gap, top_y, W - pad, top_y + ph)
    p3 = (pad, top_y + ph + gap, pad + pw, top_y + 2 * ph + gap)
    p4 = (pad + pw + gap, top_y + ph + gap, W - pad, top_y + 2 * ph + gap)
    pbox = lambda b: draw.rounded_rectangle(b, radius=22, fill=(11, 18, 32), outline=(44, 72, 106), width=2)

    temps = ev.get("temps", np.linspace(1.4, 3.6, 32))
    t_min, t_max = float(temps[0]), float(temps[-1])
    map_x = lambda x0, x1, tv: x0 + ((tv - t_min) / (t_max - t_min)) * (x1 - x0)

    # Panel A: Onsager Exact M(T) vs CUDA Monte Carlo |M(T)|
    pbox(p1)
    draw.text((p1[0] + 34, p1[1] + 22), "A.  ONSAGER EXACT MAGNETIZATION  vs.  CUDA MONTE CARLO", fill=(104, 224, 250), font=fp)
    draw.text((p1[0] + 34, p1[1] + 62), "M(T) = (1 - sinh^-4(2J/k_B T))^(1/8)  vanishing continuously at T_c = 2.2692", fill=(154, 178, 208), font=fl)
    ax0, ay0, ax1, ay1 = p1[0] + 92, p1[1] + 124, p1[2] - 58, p1[3] - 88
    draw.rectangle([ax0, ay0, ax1, ay1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    tc_x = map_x(ax0, ax1, TC)
    draw.line([(tc_x, ay0), (tc_x, ay1)], fill=(252, 188, 92, 180), width=2)
    draw.text((tc_x + 10, ay0 + 16), f"T_c = {TC:.4f}", fill=(252, 198, 102), font=fml)
    tf = np.linspace(t_min, t_max, 500)
    mf = onsager_mag(tf)
    pts_o = [(map_x(ax0, ax1, float(tv)), ay1 - float(mv) * (ay1 - ay0) * 0.90 - 18) for tv, mv in zip(tf, mf)]
    draw.line(pts_o, fill=(104, 220, 255), width=4)
    if "mc_mag" in ev:
        for tv, mv in zip(temps, ev["mc_mag"]):
            px, py = map_x(ax0, ax1, float(tv)), ay1 - float(mv) * (ay1 - ay0) * 0.90 - 18
            draw.ellipse([px - 7, py - 7, px + 7, py + 7], fill=(252, 198, 92), outline=(8, 12, 22), width=2)
    draw.text((ax0 + 24, ay1 - 92), "— Onsager exact (1944)", fill=(104, 220, 255), font=fml)
    draw.text((ax0 + 24, ay1 - 62), "● CUDA MCMC (64×64)", fill=(252, 198, 92), font=fml)
    draw.text(((ax0 + ax1) // 2 - 58, ay1 + 36), "Temperature T (J/k_B)", fill=(172, 194, 222), font=fl)

    # Panel B: Susceptibility chi(T) & Heat Capacity Cv(T)
    pbox(p2)
    draw.text((p2[0] + 34, p2[1] + 22), "B.  SUSCEPTIBILITY χ(T)  &  SPECIFIC HEAT C_v(T)  DIVERGENCE", fill=(252, 200, 102), font=fp)
    draw.text((p2[0] + 34, p2[1] + 62), "Fluctuation-dissipation peaks sharpen sharply around Onsager T_c = 2.2692", fill=(154, 178, 208), font=fl)
    bx0, by0, bx1, by1 = p2[0] + 92, p2[1] + 124, p2[2] - 58, p2[3] - 88
    draw.rectangle([bx0, by0, bx1, by1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    tc_xb = map_x(bx0, bx1, TC)
    draw.line([(tc_xb, by0), (tc_xb, by1)], fill=(252, 188, 92, 180), width=2)
    if "mc_chi" in ev and "mc_cv" in ev:
        chi = ev["mc_chi"]; cv = ev["mc_cv"]
        c_max = max(float(np.max(chi)), 1e-4); v_max = max(float(np.max(cv)), 1e-4)
        p_chi = [(map_x(bx0, bx1, float(tv)), by1 - (float(v) / c_max) * (by1 - by0) * 0.86 - 16) for tv, v in zip(temps, chi)]
        p_cv = [(map_x(bx0, bx1, float(tv)), by1 - (float(v) / v_max) * (by1 - by0) * 0.72 - 16) for tv, v in zip(temps, cv)]
        draw.line(p_chi, fill=(255, 128, 102), width=4)
        draw.line(p_cv, fill=(122, 248, 192), width=4)
    draw.text((bx0 + 24, by0 + 20), "— Magnetic susceptibility χ(T) (norm)", fill=(255, 128, 102), font=fml)
    draw.text((bx0 + 24, by0 + 48), "— Specific heat C_v(T) (norm)", fill=(122, 248, 192), font=fml)
    draw.text(((bx0 + bx1) // 2 - 58, by1 + 36), "Temperature T (J/k_B)", fill=(172, 194, 222), font=fl)

    # Panel C: BOLTZMANN-CNN Phase Discovery Curve + T_pred Scatter Inset
    pbox(p3)
    draw.text((p3[0] + 34, p3[1] + 22), "C.  BOLTZMANN-CNN  CRITICAL TEMPERATURE DISCOVERY", fill=(122, 246, 194), font=fp)
    draw.text((p3[0] + 34, p3[1] + 62), f"Disordered-phase probability P(T > T_c) learned purely from raw 64×64 spin textures", fill=(154, 178, 208), font=fl)
    cx0, cy0, cx1, cy1 = p3[0] + 92, p3[1] + 124, p3[2] - 58, p3[3] - 88
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    tc_xc = map_x(cx0, cx1, TC)
    my = (cy0 + cy1) // 2
    draw.line([(cx0, my), (cx1, my)], fill=(72, 92, 124), width=1)
    draw.line([(tc_xc, cy0), (tc_xc, cy1)], fill=(252, 188, 92, 180), width=2)
    if "p_disordered" in ev:
        pd_arr = ev["p_disordered"]
        pts_p = [(map_x(cx0, cx1, float(tv)), cy1 - float(pv) * (cy1 - cy0) * 0.90 - 18) for tv, pv in zip(temps, pd_arr)]
        draw.line(pts_p, fill=(122, 248, 192), width=4)
        for px, py in pts_p:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(122, 248, 192))
    # Inset scatter T_pred vs T_true
    if "t_true_te" in ev and "t_pred_te" in ev:
        ix0, iy0, ix1, iy1 = cx1 - 310, cy1 - 280, cx1 - 18, cy1 - 18
        draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=12, fill=(6, 10, 18, 232), outline=(64, 92, 128), width=2)
        draw.text((ix0 + 14, iy0 + 10), "T_pred vs T_true", fill=(200, 218, 240), font=fml)
        draw.line([(ix0 + 22, iy1 - 20), (ix1 - 20, iy0 + 42)], fill=(104, 214, 255, 160), width=2)
        for tr, pr in zip(ev["t_true_te"], ev["t_pred_te"]):
            sx = ix0 + 22 + ((float(tr) - t_min) / (t_max - t_min)) * (ix1 - ix0 - 42)
            sy = iy1 - 20 - ((float(pr) - t_min) / (t_max - t_min)) * (iy1 - iy0 - 62)
            if ix0 < sx < ix1 and iy0 + 36 < sy < iy1 - 8:
                draw.ellipse([sx - 2, sy - 2, sx + 2, sy + 2], fill=(252, 202, 102))
    draw.text(((cx0 + cx1) // 2 - 58, cy1 + 36), "Temperature T (J/k_B)", fill=(172, 194, 222), font=fl)

    # Panel D: Scorecard
    pbox(p4)
    draw.text((p4[0] + 34, p4[1] + 22), "D.  BOLTZMANN-CNN SCORECARD & T_c ACCURACY", fill=(255, 166, 132), font=fp)
    draw.text((p4[0] + 34, p4[1] + 62), f"Benchmark on {sm.get('gpu_name','NVIDIA CUDA')}  ·  Periodic CNN ({cn.get('params',0):,} params, 1,600 states)", fill=(154, 178, 208), font=fl)
    cards = [
        ("DISCOVERED T_c", f"{cn.get('tc_discovered',0):.4f}", f"Onsager exact: {TC:.4f}", (252, 200, 102)),
        ("PHASE ACCURACY", f"{cn.get('phase_acc_pct',0):.2f}%", "Ordered vs. disordered", (118, 248, 188)),
        ("TEMP REGRESSION R²", f"{cn.get('temp_r2_pct',0):.2f}%", f"MAE = {cn.get('temp_mae',0):.4f} J/k_B", (104, 220, 255)),
        ("T_c ERROR |ΔT_c|", f"{cn.get('tc_abs_err',0):.4f}", "Emergent crossing P=0.5", (255, 148, 122)),
    ]
    cw = (p4[2] - p4[0] - 108) // 2; ch = 178
    for i, (kl, bv, sv, col) in enumerate(cards):
        ri, ci = divmod(i, 2)
        x0 = p4[0] + 38 + ci * (cw + 32); y0 = p4[1] + 132 + ri * (ch + 32)
        draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=18, fill=(18, 27, 44), outline=col + (165,), width=2)
        draw.text((x0 + 28, y0 + 24), kl, fill=(162, 184, 210), font=fml)
        draw.text((x0 + 28, y0 + 58), bv, fill=col, font=fb)
        draw.text((x0 + 28, y0 + 124), sv, fill=(198, 214, 232), font=fl)

    by = p4[1] + 572; bx0 = p4[0] + 244; bmax = p4[2] - bx0 - 66
    t_d = cn.get("tc_discovered", TC)
    denom = max(TC, t_d, 1e-6)
    wo = max(46, int(bmax * (TC / denom) * 0.85)); wp = max(46, int(bmax * (t_d / denom) * 0.85))
    draw.text((p4[0] + 42, by + 4), "ONSAGER EXACT", fill=(104, 220, 255), font=fl)
    draw.rounded_rectangle([bx0, by, bx0 + wo, by + 38], radius=10, fill=(104, 220, 255))
    draw.text((bx0 + 18, by + 7), f"T_c = {TC:.4f} J/k_B", fill=(12, 14, 20), font=fml)
    draw.text((p4[0] + 42, by + 64), "CNN DISCOVERED", fill=(122, 248, 192), font=fl)
    draw.rounded_rectangle([bx0, by + 60, bx0 + wp, by + 98], radius=10, fill=(112, 246, 192))
    draw.text((bx0 + 18, by + 67), f"T_c = {t_d:.4f} J/k_B  (|Δ|={cn.get('tc_abs_err',0):.4f})", fill=(12, 14, 20), font=fml)

    draw.text((74, H - 54), f"PROJECT BOLTZMANN  ·  Film: {sm.get('film_resolution','3840×2160 @ 30fps')}  ·  Generated on EVO-X1 (24-core Linux)", fill=(128, 152, 184), font=fl)
    img.save(OUT_PNG, "PNG")
    print(f"SAVED {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
