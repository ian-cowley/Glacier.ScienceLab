#!/usr/bin/env python3
"""
EVO-X1 4K Scientific Publication Plate for PROJECT LAPLACE.
Pure numpy + PIL using verified Cantarell & SourceCodePro fonts.
"""
import json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
VAULT = "./vault/laplace"
OUT_PNG = os.path.join(VAULT, "laplace_tides_plate_4k.png")
EVAL_NPZ = os.path.join(VAULT, "laplace_eval_data.npz")
SUMMARY_JSON = os.path.join(VAULT, "laplace_colab_summary.json")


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


def main():
    os.makedirs(VAULT, exist_ok=True)
    img = Image.new("RGB", (W, H), (5, 9, 18))
    draw = ImageDraw.Draw(img, "RGBA")
    for gx in range(0, W, 96): draw.line([(gx, 0), (gx, H)], fill=(16, 28, 46, 100), width=1)
    for gy in range(0, H, 96): draw.line([(0, gy), (W, gy)], fill=(16, 28, 46, 100), width=1)

    ft = load_font(54, True); fs = load_font(25); fp = load_font(29, True); fl = load_font(21); fml = load_font(18); fm = load_mono(20); fb = load_font(44, True)
    draw.rectangle([0, 0, W, 150], fill=(7, 13, 26, 245))
    draw.line([(0, 150), (W, 150)], fill=(92, 218, 248, 225), width=3)
    draw.text((74, 28), "PROJECT LAPLACE  ·  ROTATING-SPHERE OCEAN TIDES & NEURAL SURROGATE", fill=(246, 250, 255), font=ft)
    draw.text((76, 100), "Harmonic Tidal Constituents (M2/S2/N2/K1/O1)  |  Amphidromic Co-Range Map  |  LAPLACE-FNO2d Benchmark  |  EVO-X1 Plate", fill=(168, 194, 222), font=fs)

    ev = dict(np.load(EVAL_NPZ)) if os.path.exists(EVAL_NPZ) else {}
    sm = json.load(open(SUMMARY_JSON, "r", encoding="utf-8")) if os.path.exists(SUMMARY_JSON) else {}
    fno = sm.get("fno2d", {})

    pad, gap, top_y = 56, 38, 188
    pw = (W - 2 * pad - gap) // 2
    ph = (H - top_y - pad - gap - 60) // 2
    p1 = (pad, top_y, pad + pw, top_y + ph)
    p2 = (pad + pw + gap, top_y, W - pad, top_y + ph)
    p3 = (pad, top_y + ph + gap, pad + pw, top_y + 2 * ph + gap)
    p4 = (pad + pw + gap, top_y + ph + gap, W - pad, top_y + 2 * ph + gap)
    pbox = lambda b: draw.rounded_rectangle(b, radius=22, fill=(11, 18, 32), outline=(44, 72, 106), width=2)

    # Panel A: Harmonic tidal constituents & 30-day spring-neap beat
    pbox(p1)
    draw.text((p1[0] + 34, p1[1] + 22), "A.  HARMONIC TIDAL CONSTITUENTS  &  30-DAY SPRING–NEAP BEAT", fill=(104, 224, 250), font=fp)
    draw.text((p1[0] + 34, p1[1] + 62), "Principal lunar (M2, 12.42 h), solar (S2, 12.00 h), elliptic (N2), and diurnal (K1, O1) synthesis", fill=(154, 178, 208), font=fl)
    ax0, ay0, ax1, ay1 = p1[0] + 92, p1[1] + 124, p1[2] - 54, p1[3] - 320
    draw.rectangle([ax0, ay0, ax1, ay1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    t_days = np.linspace(0, 30.0, 1400)
    # Exact astronomical angular frequencies in cycles/day
    comps = [("M2", 1.93227, 1.00), ("S2", 2.00000, 0.46), ("N2", 1.89598, 0.19), ("K1", 1.00274, 0.58), ("O1", 0.92954, 0.41)]
    eta_30 = sum(a * np.cos(2 * np.pi * freq * t_days) for _, freq, a in comps)
    ym = max(float(np.max(np.abs(eta_30))), 1.0) * 1.15
    midy = (ay0 + ay1) // 2
    draw.line([(ax0, midy), (ax1, midy)], fill=(48, 68, 96), width=1)
    pts = [(ax0 + (td / 30.0) * (ax1 - ax0), midy - (ev_v / ym) * (ay1 - ay0) * 0.46) for td, ev_v in zip(t_days, eta_30)]
    draw.line(pts, fill=(96, 220, 250, 240), width=2)
    for d in [0, 5, 10, 15, 20, 25, 30]:
        gx = ax0 + (d / 30.0) * (ax1 - ax0)
        draw.text((gx - 12, ay1 + 10), f"{d}d", fill=(154, 178, 208), font=fml)
    # Constituent amplitude bar spectrum below
    sx0, sy0, sx1, sy1 = ax0, ay1 + 66, ax1, p1[3] - 42
    draw.rectangle([sx0, sy0, sx1, sy1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    bw = (sx1 - sx0 - 120) / len(comps)
    cols = [(96, 220, 250), (250, 198, 96), (118, 244, 192), (255, 146, 122), (186, 152, 255)]
    for i, (nm, fr, am) in enumerate(comps):
        bx = sx0 + 60 + i * bw + 24
        bh = am * (sy1 - sy0 - 68)
        draw.rounded_rectangle([bx, sy1 - 36 - bh, bx + bw - 48, sy1 - 36], radius=8, fill=cols[i])
        draw.text((bx + 24, sy1 - 30), f"{nm} ({24/fr:.2f}h)", fill=(210, 226, 244), font=fml)
        draw.text((bx + 24, sy1 - 66 - bh), f"{am:.2f}", fill=cols[i], font=fm)

    # Panel B: Global Amphidromic Co-Range Map
    pbox(p2)
    draw.text((p2[0] + 34, p2[1] + 22), "B.  GLOBAL AMPHIDROMIC CO-RANGE AMPLITUDE MAP", fill=(250, 202, 102), font=fp)
    draw.text((p2[0] + 34, p2[1] + 62), "Peak tidal range across synthetic Earth-like ocean basins (dark nodes = amphidromic points)", fill=(154, 178, 208), font=fl)
    if "amph_amp" in ev and "land_mask" in ev:
        amp = ev["amph_amp"]; land = ev["land_mask"]
        s = np.clip(amp / max(float(np.quantile(amp[land < 0.5], 0.99)), 1e-4), 0.0, 1.0)
        r = np.clip(0.03 + 0.25 * (s ** 2) + 0.72 * np.clip((s - 0.65) / 0.35, 0, 1), 0, 1)
        g = np.clip(0.10 + 0.68 * (s ** 1.1) + 0.22 * np.clip((s - 0.7) / 0.3, 0, 1), 0, 1)
        b = np.clip(0.26 + 0.68 * np.sin(s * math.pi * 0.85), 0, 1)
        rgb = np.stack([r, g, b], axis=-1)
        rgb = rgb * (1.0 - land[..., None]) + np.array([0.18, 0.23, 0.20]) * land[..., None]
        im_map = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB").resize((pw - 72, ph - 144), Image.Resampling.BICUBIC)
        img.paste(im_map, (p2[0] + 36, p2[1] + 108))
        draw.rectangle([p2[0] + 36, p2[1] + 108, p2[0] + 36 + pw - 72, p2[1] + 108 + ph - 144], outline=(72, 102, 140), width=2)

    # Panel C: FNO2d Coastal Time Series + Loss Inset
    pbox(p3)
    draw.text((p3[0] + 34, p3[1] + 22), "C.  LAPLACE-FNO2d  COASTAL TIDE TRACKING  (UNSEEN TEST)", fill=(122, 246, 194), font=fp)
    draw.text((p3[0] + 34, p3[1] + 62), f"1-shot 2D Fourier Neural Operator ({fno.get('params',0):,} params) vs. 32-step rotating RK2 PDE", fill=(154, 178, 208), font=fl)
    cx0, cy0, cx1, cy1 = p3[0] + 104, p3[1] + 124, p3[2] - 58, p3[3] - 96
    draw.rectangle([cx0, cy0, cx1, cy1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    if "coastal_true" in ev and "coastal_pred" in ev:
        ct, cp = ev["coastal_true"], ev["coastal_pred"]
        ym = max(float(np.max(np.abs(ct))), float(np.max(np.abs(cp))), 0.05) * 1.25
        my = (cy0 + cy1) // 2
        draw.line([(cx0, my), (cx1, my)], fill=(48, 68, 96), width=1)
        to_p = lambda arr: [(cx0 + (i / max(len(arr) - 1, 1)) * (cx1 - cx0), my - (float(v) / ym) * (cy1 - cy0) * 0.45) for i, v in enumerate(arr)]
        draw.line(to_p(ct), fill=(104, 218, 255), width=5)
        draw.line(to_p(cp), fill=(122, 248, 188), width=3)
        draw.text((cx0 + 24, cy0 + 20), "— Exact 32-step SWE PDE", fill=(120, 224, 255), font=fml)
        draw.text((cx0 + 24, cy0 + 48), "— LAPLACE-FNO2d 1-shot", fill=(122, 248, 188), font=fml)
        losses = ev.get("train_losses", np.array([]))
        if len(losses) > 5:
            ix0, iy0, ix1, iy1 = cx1 - 440, cy0 + 18, cx1 - 18, cy0 + 196
            draw.rounded_rectangle([ix0, iy0, ix1, iy1], radius=12, fill=(6, 10, 18, 230), outline=(64, 92, 128), width=2)
            draw.text((ix0 + 14, iy0 + 10), f"Loss: {losses[0]:.4f} → {losses[-1]:.5f}", fill=(122, 248, 188), font=fm)
            ll = np.log10(np.maximum(losses.astype(np.float64), 1e-7))
            lmin, lmax = float(np.min(ll)), float(np.max(ll))
            if lmax <= lmin: lmax = lmin + 1.0
            lp = [(ix0 + 16 + (k / (len(ll) - 1)) * (ix1 - ix0 - 32), iy1 - 14 - ((v - lmin) / (lmax - lmin)) * (iy1 - iy0 - 54)) for k, v in enumerate(ll)]
            draw.line(lp, fill=(122, 248, 188), width=3)
    draw.text(((cx0 + cx1) // 2 - 70, cy1 + 48), "Unseen Test Index", fill=(172, 194, 222), font=fl)

    # Panel D: Metrics & Speedup
    pbox(p4)
    draw.text((p4[0] + 34, p4[1] + 22), "D.  OCEAN SURROGATE ACCURACY  &  CUDA SPEEDUP", fill=(255, 166, 132), font=fp)
    draw.text((p4[0] + 34, p4[1] + 62), f"Benchmark on {sm.get('gpu_name','NVIDIA CUDA')}  ·  90 unseen global ocean states (128×64, 32 substeps)", fill=(154, 178, 208), font=fl)
    rel_l2 = fno.get("rel_l2", 0.0); eta_mae = fno.get("eta_mae", 0.0); vel_mae = fno.get("vel_mae", 0.0)
    pde_ms = fno.get("pde_ms", 0.0); fno_ms = fno.get("fno_ms", 0.0); sp = fno.get("speedup_x", 0.0)
    cards = [
        ("RELATIVE L2 ERROR", f"{rel_l2:.4f}", "Masked ocean fields", (112, 246, 192)),
        ("INFERENCE SPEEDUP", f"{sp:.1f}×", f"PDE {pde_ms:.1f}ms → {fno_ms:.1f}ms", (250, 202, 98)),
        ("ELEVATION MAE (η)", f"{eta_mae:.4f}", "Global tide height error", (104, 220, 255)),
        ("VELOCITY MAE (u, v)", f"{vel_mae:.4f}", "Barotropic current error", (255, 148, 122)),
    ]
    cw = (p4[2] - p4[0] - 108) // 2; ch = 178
    for i, (kl, bv, sv, col) in enumerate(cards):
        ri, ci = divmod(i, 2)
        x0 = p4[0] + 38 + ci * (cw + 32); y0 = p4[1] + 132 + ri * (ch + 32)
        draw.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=18, fill=(18, 27, 44), outline=col + (165,), width=2)
        draw.text((x0 + 28, y0 + 24), kl, fill=(162, 184, 210), font=fml)
        draw.text((x0 + 28, y0 + 58), bv, fill=col, font=fb)
        draw.text((x0 + 28, y0 + 124), sv, fill=(198, 214, 232), font=fl)

    by = p4[1] + 572; bx0 = p4[0] + 226; bmax = p4[2] - bx0 - 66
    denom = max(pde_ms, fno_ms, 1e-6)
    wp = max(46, int(bmax * (pde_ms / denom))); wf = max(46, int(bmax * (fno_ms / denom)))
    draw.text((p4[0] + 42, by + 4), "EXACT SWE PDE", fill=(182, 202, 226), font=fl)
    draw.rounded_rectangle([bx0, by, bx0 + wp, by + 38], radius=10, fill=(255, 128, 88))
    draw.text((bx0 + 18, by + 7), f"{pde_ms:.2f} ms / 90 states (32 RK2 steps)", fill=(12, 14, 20), font=fml)
    draw.text((p4[0] + 42, by + 64), "LAPLACE-FNO2d", fill=(122, 248, 192), font=fl)
    draw.rounded_rectangle([bx0, by + 60, bx0 + wf, by + 98], radius=10, fill=(112, 246, 192))
    tx = bx0 + wf + 16 if wf < bmax - 300 else bx0 + 18
    tc = (122, 248, 192) if wf < bmax - 300 else (12, 14, 20)
    draw.text((tx, by + 67), f"{fno_ms:.2f} ms  ({sp:.1f}× vs RK2 PDE)", fill=tc, font=fml)

    draw.text((74, H - 54), f"PROJECT LAPLACE  ·  Film: {sm.get('film_resolution','3840×2160 @ 30fps')}  ·  Generated on EVO-X1 (24-core Linux)", fill=(128, 152, 184), font=fl)
    img.save(OUT_PNG, "PNG")
    print(f"SAVED {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
