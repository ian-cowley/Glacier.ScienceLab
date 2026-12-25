#!/usr/bin/env python3
"""
EVO-X1 4K Scientific Publication Plate for PROJECT POINCARÉ.
Pure numpy + PIL using verified Cantarell & SourceCodePro fonts.
"""
import json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
VAULT = "./vault/poincare"
OUT_PNG = os.path.join(VAULT, "poincare_chaos_plate_4k.png")
EVAL_NPZ = os.path.join(VAULT, "poincare_eval_data.npz")
SUMMARY_JSON = os.path.join(VAULT, "poincare_colab_summary.json")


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


def render_logistic_panel(pw_in, ph_in):
    r_vals = np.linspace(2.6, 4.0, pw_in)
    x = np.full(pw_in, 0.37, dtype=np.float64)
    # Burn-in
    for _ in range(320):
        x = r_vals * x * (1.0 - x)
    # Accumulate bifurcation density + Lyapunov exponent
    bif_h = int(ph_in * 0.72)
    lyap_h = ph_in - bif_h
    canvas = np.zeros((bif_h, pw_in, 3), dtype=np.float32)
    canvas[:] = np.array([0.031, 0.051, 0.094], dtype=np.float32)
    lyap = np.zeros(pw_in, dtype=np.float64)
    n_plot = 220
    for _ in range(n_plot):
        x = r_vals * x * (1.0 - x)
        deriv = np.abs(r_vals * (1.0 - 2.0 * x))
        lyap += np.log(np.maximum(deriv, 1e-12))
        iy = np.clip(((1.0 - x) * (bif_h - 1)).astype(np.int32), 0, bif_h - 1)
        ix = np.arange(pw_in)
        # Warm gold density accumulation
        canvas[iy, ix, 0] = np.minimum(canvas[iy, ix, 0] + 0.09, 1.0)
        canvas[iy, ix, 1] = np.minimum(canvas[iy, ix, 1] + 0.068, 0.94)
        canvas[iy, ix, 2] = np.minimum(canvas[iy, ix, 2] + 0.028, 0.75)
    lyap /= n_plot
    im_bif = Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8), "RGB")

    # Lyapunov curve strip
    im_ly = Image.new("RGB", (pw_in, lyap_h), (8, 13, 24))
    dl = ImageDraw.Draw(im_ly)
    zy = int(lyap_h * 0.42)
    dl.line([(0, zy), (pw_in, zy)], fill=(72, 96, 130), width=1)
    pts_neg, pts_pos = [], []
    for i, lv in enumerate(lyap):
        yy = int(np.clip(zy - (lv / 1.5) * (lyap_h * 0.45), 4, lyap_h - 4))
        if lv > 0:
            dl.line([(i, zy), (i, yy)], fill=(252, 118, 92), width=1)
        else:
            dl.line([(i, zy), (i, yy)], fill=(92, 198, 250), width=1)
    full = Image.new("RGB", (pw_in, ph_in), (8, 13, 24))
    full.paste(im_bif, (0, 0))
    full.paste(im_ly, (0, bif_h))
    return full


def render_poincare_section(pw_in, ph_in):
    """Vectorized Hénon–Heiles Poincaré surface of section (y, p_y) at x=0, p_x > 0 for E=1/8."""
    E = 0.125
    rng = np.random.default_rng(7)
    ys0 = np.array([-0.22, -0.14, -0.06, 0.02, 0.10, 0.18, 0.26, 0.34, 0.42, -0.30, -0.02, 0.08, 0.16, 0.24, 0.32, 0.0, 0.12, -0.18, 0.28, -0.08, 0.05, 0.20, 0.38, -0.26])
    pys0 = np.array([0.0, 0.12, 0.22, 0.08, -0.12, 0.16, -0.06, 0.04, 0.0, 0.05, -0.24, 0.26, -0.18, 0.10, -0.14, 0.36, 0.28, -0.15, 0.02, 0.30, -0.32, -0.22, -0.04, 0.08])
    n = len(ys0)
    # Keep strictly real p_x
    x = np.zeros(n)
    y = ys0.copy()
    py = pys0.copy()
    rad = 2.0 * (E - 0.5 * (y * y + py * py) + (y ** 3) / 3.0)
    ok = rad > 0.01
    x, y, py = x[ok], y[ok], py[ok]
    px = np.sqrt(rad[ok])
    n = len(x)
    colors = np.array([
        [0.35 + 0.6 * ((i * 37) % 17) / 16.0,
         0.50 + 0.48 * ((i * 19) % 13) / 12.0,
         0.95 - 0.55 * ((i * 29) % 11) / 10.0]
        for i in range(n)
    ], dtype=np.float32)

    canvas = np.zeros((ph_in, pw_in, 3), dtype=np.float32)
    canvas[:] = np.array([0.031, 0.051, 0.094], dtype=np.float32)

    def f(x_, y_, px_, py_):
        return px_, py_, -x_ - 2.0 * x_ * y_, -y_ - x_ * x_ + y_ * y_

    dt = 0.06
    for _ in range(22000):
        px_prev = x.copy()
        y_prev = y.copy()
        py_prev = py.copy()
        k1x, k1y, k1px, k1py = f(x, y, px, py)
        k2x, k2y, k2px, k2py = f(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, px + 0.5 * dt * k1px, py + 0.5 * dt * k1py)
        k3x, k3y, k3px, k3py = f(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, px + 0.5 * dt * k2px, py + 0.5 * dt * k2py)
        k4x, k4y, k4px, k4py = f(x + dt * k3x, y + dt * k3y, px + dt * k3px, py + dt * k3py)
        c = dt / 6.0
        x += c * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += c * (k1y + 2 * k2y + 2 * k3y + k4y)
        px += c * (k1px + 2 * k2px + 2 * k3px + k4px)
        py += c * (k1py + 2 * k2py + 2 * k3py + k4py)
        cross = (px_prev < 0.0) & (x >= 0.0) & (px > 0.0)
        if np.any(cross):
            idx = np.where(cross)[0]
            alpha = -px_prev[idx] / np.maximum(x[idx] - px_prev[idx], 1e-9)
            yc = y_prev[idx] + alpha * (y[idx] - y_prev[idx])
            pyc = py_prev[idx] + alpha * (py[idx] - py_prev[idx])
            ix = np.clip(((yc + 0.55) / 1.15 * (pw_in - 1)).astype(np.int32), 1, pw_in - 2)
            iy = np.clip(((0.58 - pyc) / 1.16 * (ph_in - 1)).astype(np.int32), 1, ph_in - 2)
            for k_i, (xi, yi) in enumerate(zip(ix, iy)):
                col = colors[idx[k_i]]
                canvas[yi - 1:yi + 2, xi - 1:xi + 2] = np.maximum(canvas[yi - 1:yi + 2, xi - 1:xi + 2], col * 0.92)
    return Image.fromarray((np.clip(canvas, 0, 1) * 255).astype(np.uint8), "RGB")


def main():
    os.makedirs(VAULT, exist_ok=True)
    img = Image.new("RGB", (W, H), (5, 9, 18))
    draw = ImageDraw.Draw(img, "RGBA")
    for gx in range(0, W, 96): draw.line([(gx, 0), (gx, H)], fill=(16, 28, 46, 100), width=1)
    for gy in range(0, H, 96): draw.line([(0, gy), (W, gy)], fill=(16, 28, 46, 100), width=1)

    ft = load_font(54, True); fs = load_font(25); fp = load_font(29, True); fl = load_font(21); fml = load_font(18); fm = load_mono(20); fb = load_font(44, True)
    draw.rectangle([0, 0, W, 150], fill=(7, 13, 26, 245))
    draw.line([(0, 150), (W, 150)], fill=(244, 186, 92, 230), width=3)
    draw.text((74, 28), "PROJECT POINCARÉ  ·  CHAOS THEORY, KAM TORI & HAMILTONIAN NEURAL NETS", fill=(246, 250, 255), font=ft)
    draw.text((76, 100), "Logistic Bifurcation & Lyapunov Exponent  |  Hénon–Heiles Surface of Section  |  POINCARE-HNN vs. MLP-ODE  |  EVO-X1 Plate", fill=(168, 194, 222), font=fs)

    ev = dict(np.load(EVAL_NPZ)) if os.path.exists(EVAL_NPZ) else {}
    sm = json.load(open(SUMMARY_JSON, "r", encoding="utf-8")) if os.path.exists(SUMMARY_JSON) else {}
    hi = sm.get("hnn", {})

    pad, gap, top_y = 56, 38, 188
    pw = (W - 2 * pad - gap) // 2
    ph = (H - top_y - pad - gap - 60) // 2
    p1 = (pad, top_y, pad + pw, top_y + ph)
    p2 = (pad + pw + gap, top_y, W - pad, top_y + ph)
    p3 = (pad, top_y + ph + gap, pad + pw, top_y + 2 * ph + gap)
    p4 = (pad + pw + gap, top_y + ph + gap, W - pad, top_y + 2 * ph + gap)
    pbox = lambda b: draw.rounded_rectangle(b, radius=22, fill=(11, 18, 32), outline=(44, 72, 106), width=2)

    # Panel A: Logistic Bifurcation + Lyapunov Exponent
    pbox(p1)
    draw.text((p1[0] + 34, p1[1] + 22), "A.  LOGISTIC BIFURCATION  &  LYAPUNOV EXPONENT λ(r)", fill=(252, 200, 104), font=fp)
    draw.text((p1[0] + 34, p1[1] + 62), "Period-doubling cascade x_{n+1} = r x_n (1 - x_n)  ·  Feigenbaum δ ≈ 4.66920", fill=(154, 178, 208), font=fl)
    im_log = render_logistic_panel(pw - 76, ph - 166)
    img.paste(im_log, (p1[0] + 38, p1[1] + 108))
    draw.rectangle([p1[0] + 38, p1[1] + 108, p1[0] + 38 + pw - 76, p1[1] + 108 + ph - 166], outline=(64, 92, 128), width=2)
    draw.text((p1[0] + 44, p1[3] - 48), "r = 2.60", fill=(154, 178, 208), font=fml)
    draw.text((p1[0] + pw // 2 - 48, p1[3] - 48), "r = 3.57 (chaos onset)", fill=(252, 186, 108), font=fml)
    draw.text((p1[2] - 110, p1[3] - 48), "r = 4.00", fill=(154, 178, 208), font=fml)

    # Panel B: Hénon-Heiles Poincaré Surface of Section
    pbox(p2)
    draw.text((p2[0] + 34, p2[1] + 22), "B.  HÉNON–HEILES POINCARÉ SURFACE OF SECTION  (E = 1/8)", fill=(104, 224, 250), font=fp)
    draw.text((p2[0] + 34, p2[1] + 62), "Slice (y, p_y) at x = 0, p_x > 0 across 24 RK4 orbits — KAM islands inside chaotic sea", fill=(154, 178, 208), font=fl)
    im_sec = render_poincare_section(pw - 76, ph - 166)
    img.paste(im_sec, (p2[0] + 38, p2[1] + 108))
    draw.rectangle([p2[0] + 38, p2[1] + 108, p2[0] + 38 + pw - 76, p2[1] + 108 + ph - 166], outline=(64, 92, 128), width=2)
    draw.text((p2[0] + pw // 2 - 46, p2[3] - 48), "Position y", fill=(154, 178, 208), font=fml)

    # Panel C: Log-scale Energy Drift over 400 steps (HNN vs MLP vs Exact)
    pbox(p3)
    draw.text((p3[0] + 34, p3[1] + 22), "C.  400-STEP SYMPLECTIC ENERGY DRIFT  (LOG₁₀ |ΔE / E₀|)", fill=(122, 246, 194), font=fp)
    draw.text((p3[0] + 34, p3[1] + 62), "Median relative energy error across 200 unseen chaotic-regime rollouts (dt=0.05, T=20.0)", fill=(154, 178, 208), font=fl)
    cx0, cy0, cx1, cy1 = p3[0] + 104, p3[1] + 124, p3[2] - 58, p3[3] - 90
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    if "drift_hnn" in ev and "drift_mlp" in ev:
        dh = np.maximum(ev["drift_hnn"], 1e-8)
        dm = np.maximum(ev["drift_mlp"], 1e-8)
        de = np.maximum(ev["drift_exact"], 1e-8)
        ldh, ldm, lde = np.log10(dh), np.log10(dm), np.log10(de)
        lo, hi_v = -7.2, 0.2
        to_p = lambda arr: [(cx0 + (i / max(len(arr) - 1, 1)) * (cx1 - cx0), cy1 - ((float(np.clip(v, lo, hi_v)) - lo) / (hi_v - lo)) * (cy1 - cy0)) for i, v in enumerate(arr)]
        for gv in [-6, -5, -4, -3, -2, -1, 0]:
            gy = cy1 - ((gv - lo) / (hi_v - lo)) * (cy1 - cy0)
            draw.line([(cx0, gy), (cx1, gy)], fill=(32, 48, 72), width=1)
            draw.text((cx0 - 66, gy - 10), f"1e{gv}", fill=(142, 166, 198), font=fml)
        draw.line(to_p(ldm), fill=(255, 118, 96), width=4)
        draw.line(to_p(ldh), fill=(118, 248, 188), width=4)
        draw.line(to_p(lde), fill=(104, 214, 255), width=3)
        draw.text((cx0 + 26, cy0 + 18), "— Baseline MLP-ODE (unconstrained)", fill=(255, 128, 108), font=fml)
        draw.text((cx0 + 26, cy0 + 46), "— POINCARE-HNN (symplectic grad)", fill=(122, 248, 188), font=fml)
        draw.text((cx0 + 26, cy0 + 74), "— Exact RK4 reference", fill=(104, 218, 255), font=fml)

        # Inset unseen trajectory comparison (x, y)
        if "traj_true" in ev and "traj_hnn" in ev and "traj_mlp" in ev:
            ix0, iy0, ix1, iy1 = cx1 - 310, cy1 - 280, cx1 - 18, cy1 - 18
            draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=12, fill=(6, 10, 18, 232), outline=(64, 92, 128), width=2)
            draw.text((ix0 + 14, iy0 + 10), "Orbit (x, y) · T=20", fill=(200, 218, 240), font=fml)
            def tp(tr):
                return [(ix0 + 24 + ((float(p[0]) + 0.65) / 1.30) * (ix1 - ix0 - 48), iy0 + 44 + ((0.68 - float(p[1])) / 1.30) * (iy1 - iy0 - 58)) for p in tr]
            draw.line(tp(ev["traj_mlp"][:260]), fill=(255, 118, 96, 175), width=2)
            draw.line(tp(ev["traj_true"][:260]), fill=(104, 218, 255, 215), width=3)
            draw.line(tp(ev["traj_hnn"][:260]), fill=(122, 248, 188, 235), width=2)
    draw.text(((cx0 + cx1) // 2 - 90, cy1 + 42), "RK4 Rollout Step (0 → 400)", fill=(172, 194, 222), font=fl)

    # Panel D: Scorecard
    pbox(p4)
    draw.text((p4[0] + 34, p4[1] + 22), "D.  HAMILTONIAN SURROGATE SCORECARD", fill=(255, 166, 132), font=fp)
    draw.text((p4[0] + 34, p4[1] + 62), f"Benchmark on {sm.get('gpu_name','NVIDIA CUDA')}  ·  Matched capacity ({hi.get('hnn_params',0):,} vs {hi.get('mlp_params',0):,} params)", fill=(154, 178, 208), font=fl)
    h_dr = hi.get("hnn_drift_pct", 0.0)
    m_dr = hi.get("mlp_drift_pct", 0.0)
    gx_v = hi.get("energy_gain_x", 0.0)
    r2h = hi.get("hnn_r2_pct", 0.0)
    r2m = hi.get("mlp_r2_pct", 0.0)
    cards = [
        ("CONSERVATION GAIN", f"{gx_v:.1f}×", "Lower drift vs. MLP-ODE", (252, 200, 102)),
        ("HNN ENERGY DRIFT", f"{h_dr:.3f}%", "400-step median |ΔE/E₀|", (118, 248, 188)),
        ("MLP ENERGY DRIFT", f"{m_dr:.3f}%", "Unconstrained vector field", (255, 128, 108)),
        ("VECTOR-FIELD R²", f"{r2h:.2f}%", f"MLP baseline: {r2m:.2f}%", (104, 220, 255)),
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
    denom = max(m_dr, h_dr, 1e-6)
    wm = max(46, int(bmax * (m_dr / denom))); wh = max(46, int(bmax * (h_dr / denom)))
    draw.text((p4[0] + 42, by + 4), "MLP-ODE DRIFT", fill=(255, 142, 120), font=fl)
    draw.rounded_rectangle([bx0, by, bx0 + wm, by + 38], radius=10, fill=(255, 118, 96))
    txm = bx0 + 18 if wm > 260 else bx0 + wm + 16
    tcm = (12, 14, 20) if wm > 260 else (255, 142, 120)
    draw.text((txm, by + 7), f"{m_dr:.3f}% median |ΔE/E₀| (400 steps)", fill=tcm, font=fml)
    draw.text((p4[0] + 42, by + 64), "POINCARE-HNN", fill=(122, 248, 192), font=fl)
    draw.rounded_rectangle([bx0, by + 60, bx0 + wh, by + 98], radius=10, fill=(112, 246, 192))
    txh = bx0 + wh + 16 if wh < bmax - 300 else bx0 + 18
    tch = (122, 248, 192) if wh < bmax - 300 else (12, 14, 20)
    draw.text((txh, by + 67), f"{h_dr:.3f}%  ({gx_v:.1f}× lower drift)", fill=tch, font=fml)

    draw.text((74, H - 54), f"PROJECT POINCARÉ  ·  Film: {sm.get('film_resolution','3840×2160 @ 30fps')}  ·  Generated on EVO-X1 (24-core Linux)", fill=(128, 152, 184), font=fl)
    img.save(OUT_PNG, "PNG")
    print(f"SAVED {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
