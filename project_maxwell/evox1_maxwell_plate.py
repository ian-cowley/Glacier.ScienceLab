#!/usr/bin/env python3
"""
EVO-X1 4K Scientific Publication Plate for PROJECT MAXWELL.
Pure numpy + PIL using verified Cantarell & SourceCodePro fonts.
"""
import json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
VAULT = "./vault/maxwell"
OUT_PNG = os.path.join(VAULT, "maxwell_photonics_plate_4k.png")
EVAL_NPZ = os.path.join(VAULT, "maxwell_eval_data.npz")
SUMMARY_JSON = os.path.join(VAULT, "maxwell_colab_summary.json")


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


def fresnel_reflectance(theta_deg, n2):
    ti = np.radians(theta_deg)
    sin_t = np.sin(ti) / n2
    cos_i = np.cos(ti)
    cos_t = np.sqrt(np.maximum(1.0 - sin_t * sin_t, 0.0))
    rs = ((cos_i - n2 * cos_t) / np.maximum(cos_i + n2 * cos_t, 1e-8)) ** 2
    rp = ((n2 * cos_i - cos_t) / np.maximum(n2 * cos_i + cos_t, 1e-8)) ** 2
    return rs, rp


def ez_color_img(ez, eps=None):
    v = np.clip(ez * 1.8, -1.0, 1.0)
    pos = np.clip(v, 0.0, 1.0); neg = np.clip(-v, 0.0, 1.0)
    r = np.clip(0.02 + 1.05 * (pos ** 0.78) + 0.14 * (neg ** 1.5), 0, 1)
    g = np.clip(0.04 + 0.56 * (pos ** 1.08) + 0.72 * (neg ** 0.85), 0, 1)
    b = np.clip(0.10 + 0.18 * (pos ** 1.8) + 1.08 * (neg ** 0.72), 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    if eps is not None:
        dm = np.clip((eps - 1.05) / 8.0, 0.0, 1.0)[..., None]
        rgb = rgb * (1.0 - 0.35 * dm) + dm * np.array([0.38, 0.88, 0.96]) * 0.42
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)


def main():
    os.makedirs(VAULT, exist_ok=True)
    img = Image.new("RGB", (W, H), (6, 9, 18))
    draw = ImageDraw.Draw(img, "RGBA")
    for gx in range(0, W, 96): draw.line([(gx, 0), (gx, H)], fill=(18, 26, 44, 100), width=1)
    for gy in range(0, H, 96): draw.line([(0, gy), (W, gy)], fill=(18, 26, 44, 100), width=1)

    ft = load_font(54, True); fs = load_font(25); fp = load_font(29, True); fl = load_font(21); fml = load_font(18); fm = load_mono(20); fb = load_font(44, True)
    draw.rectangle([0, 0, W, 150], fill=(8, 12, 24, 245))
    draw.line([(0, 150), (W, 150)], fill=(255, 168, 86, 225), width=3)
    draw.text((74, 28), "PROJECT MAXWELL  ·  YEE-GRID FDTD PHOTONICS & EM NEURAL SURROGATE", fill=(248, 250, 255), font=ft)
    draw.text((76, 100), "Shadow Suppression (Cloak vs. Bare)  |  Exact Fresnel Reflectance & Brewster Angles  |  MAXWELL-FNO2d Benchmark  |  EVO-X1 Plate", fill=(168, 190, 220), font=fs)

    ev = dict(np.load(EVAL_NPZ)) if os.path.exists(EVAL_NPZ) else {}
    sm = json.load(open(SUMMARY_JSON, "r", encoding="utf-8")) if os.path.exists(SUMMARY_JSON) else {}
    fno = sm.get("fno2d", {})

    pad, gap, top_y = 56, 38, 188
    pw = (W - 2 * pad - gap) // 2; ph = (H - top_y - pad - gap - 60) // 2
    p1 = (pad, top_y, pad + pw, top_y + ph)
    p2 = (pad + pw + gap, top_y, W - pad, top_y + ph)
    p3 = (pad, top_y + ph + gap, pad + pw, top_y + 2 * ph + gap)
    p4 = (pad + pw + gap, top_y + ph + gap, W - pad, top_y + 2 * ph + gap)
    pbox = lambda b: draw.rounded_rectangle(b, radius=22, fill=(12, 18, 30), outline=(46, 66, 98), width=2)

    # Panel A: Uncloaked vs Cloaked far-field shadow suppression profile
    pbox(p1)
    draw.text((p1[0] + 34, p1[1] + 22), "A.  FAR-FIELD SHADOW PROFILE  (BARE vs. BYPASS CLOAK)", fill=(255, 182, 98), font=fp)
    draw.text((p1[0] + 34, p1[1] + 62), "Transmitted |E_z| amplitude slice downstream of cylinder (x = 395 / 512)", fill=(154, 178, 208), font=fl)
    ax0, ay0, ax1, ay1 = p1[0] + 94, p1[1] + 124, p1[2] - 54, p1[3] - 92
    draw.rectangle([ax0, ay0, ax1, ay1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    if "shadow_bare" in ev and "shadow_cloak" in ev:
        sb = ev["shadow_bare"]; sc = ev["shadow_cloak"]
        ym = max(float(np.max(sb)), float(np.max(sc)), 0.1) * 1.15
        to_p = lambda arr: [(ax0 + (i / (len(arr) - 1)) * (ax1 - ax0), ay1 - (float(v) / ym) * (ay1 - ay0) * 0.92) for i, v in enumerate(arr)]
        draw.line(to_p(sb), fill=(255, 108, 118), width=4)
        draw.line(to_p(sc), fill=(112, 240, 204), width=4)
        draw.text((ax0 + 28, ay0 + 20), "— Uncloaked Metal Cylinder", fill=(255, 128, 138), font=fml)
        draw.text((ax0 + 28, ay0 + 50), "— Graded-Index Bypass Cloak", fill=(112, 240, 204), font=fml)
    draw.text(((ax0 + ax1) // 2 - 70, ay1 + 42), "Transverse Position y", fill=(172, 194, 222), font=fl)

    # Panel B: Exact Fresnel Reflectance & Brewster Angles
    pbox(p2)
    draw.text((p2[0] + 34, p2[1] + 22), "B.  EXACT FRESNEL REFLECTANCE  R_s(θ), R_p(θ)  &  BREWSTER ANGLES", fill=(116, 218, 255), font=fp)
    draw.text((p2[0] + 34, p2[1] + 62), "p-polarized reflection drops identically to zero at θ_B = arctan(n₂ / n₁)", fill=(154, 178, 208), font=fl)
    bx0, by0, bx1, by1 = p2[0] + 104, p2[1] + 124, p2[2] - 58, p2[3] - 92
    draw.rectangle([bx0, by0, bx1, by1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    th = np.linspace(0.0, 89.5, 500)
    for yv in [0, 0.25, 0.5, 0.75, 1.0]:
        gy = by1 - yv * (by1 - by0); draw.line([(bx0, gy), (bx1, gy)], fill=(36, 48, 72), width=1)
        draw.text((bx0 - 62, gy - 12), f"{yv:.2f}", fill=(146, 168, 200), font=fml)
    for deg in [0, 30, 60, 90]:
        gx = bx0 + (deg / 90.0) * (bx1 - bx0); draw.text((gx - 14, by1 + 12), f"{deg}°", fill=(146, 168, 200), font=fml)
    mats = [(1.50, (112, 232, 204), "Glass n=1.50"), (2.42, (250, 202, 98), "Diamond n=2.42"), (3.48, (255, 116, 138), "Silicon n=3.48")]
    for idx, (n2, col, nm) in enumerate(mats):
        rs, rp = fresnel_reflectance(th, n2)
        draw.line([(bx0 + (t / 90.0) * (bx1 - bx0), by1 - y * (by1 - by0)) for t, y in zip(th, rs)], fill=col + (180,), width=2)
        draw.line([(bx0 + (t / 90.0) * (bx1 - bx0), by1 - y * (by1 - by0)) for t, y in zip(th, rp)], fill=col + (255,), width=4)
        tb = math.degrees(math.atan(n2))
        tx = bx0 + (tb / 90.0) * (bx1 - bx0)
        draw.ellipse([tx - 7, by1 - 7, tx + 7, by1 + 7], fill=col)
        draw.text((bx0 + 30, by0 + 22 + idx * 36), f"{nm}  ·  θ_B = {tb:.1f}° (solid=R_p, thin=R_s)", fill=col, font=fml)
    draw.text(((bx0 + bx1) // 2 - 74, by1 + 44), "Incidence Angle θ", fill=(172, 194, 222), font=fl)

    # Panel C: Truth vs FNO2d Ez side-by-side + Loss Inset
    pbox(p3)
    draw.text((p3[0] + 34, p3[1] + 22), "C.  MAXWELL-FNO2d  SCATTERED FIELD  (EXACT FDTD vs. 1-SHOT)", fill=(122, 246, 194), font=fp)
    draw.text((p3[0] + 34, p3[1] + 62), f"Unseen randomized multi-cylinder dielectrics ({fno.get('params',0):,} params, 128×128 grid)", fill=(154, 178, 208), font=fl)
    if "ez_true_ex" in ev and "ez_pred_ex" in ev:
        eps = ev.get("eps_ex")
        im_t = Image.fromarray(ez_color_img(ev["ez_true_ex"], eps), "RGB").resize((800, 620), Image.Resampling.BICUBIC)
        im_p = Image.fromarray(ez_color_img(ev["ez_pred_ex"], eps), "RGB").resize((800, 620), Image.Resampling.BICUBIC)
        img.paste(im_t, (p3[0] + 40, p3[1] + 126))
        img.paste(im_p, (p3[0] + 876, p3[1] + 126))
        draw.rectangle([p3[0] + 40, p3[1] + 126, p3[0] + 840, p3[1] + 746], outline=(104, 218, 255), width=2)
        draw.rectangle([p3[0] + 876, p3[1] + 126, p3[0] + 1676, p3[1] + 746], outline=(122, 248, 188), width=2)
        draw.text((p3[0] + 56, p3[1] + 138), "EXACT 220-STEP FDTD", fill=(246, 250, 255), font=fm)
        draw.text((p3[0] + 892, p3[1] + 138), "MAXWELL-FNO2d 1-SHOT", fill=(122, 248, 188), font=fm)
        losses = ev.get("train_losses", np.array([]))
        if len(losses) > 5:
            draw.text((p3[0] + 44, p3[3] - 58), f"Training MSE: {losses[0]:.5f} → {losses[-1]:.6f}  ({fno.get('steps',500)} AdamW steps)", fill=(122, 248, 188), font=fm)

    # Panel D: Metrics & Speedup
    pbox(p4)
    draw.text((p4[0] + 34, p4[1] + 22), "D.  EM SURROGATE ACCURACY  &  CUDA SPEEDUP", fill=(255, 166, 132), font=fp)
    draw.text((p4[0] + 34, p4[1] + 62), f"Benchmark on {sm.get('gpu_name','NVIDIA CUDA')}  ·  120 unseen dielectric geometries (220 Yee steps)", fill=(154, 178, 208), font=fl)
    corr = fno.get("corr_pct", 0.0); rl2 = fno.get("rel_l2", 0.0)
    f_ms = fno.get("fdtd_ms", 0.0); n_ms = fno.get("fno_ms", 0.0); sp = fno.get("speedup_x", 0.0)
    cards = [
        ("FIELD CORRELATION", f"{corr:.2f}%", "Mean Pearson r × 100%", (112, 246, 192)),
        ("INFERENCE SPEEDUP", f"{sp:.1f}×", f"FDTD {f_ms:.1f}ms → {n_ms:.1f}ms", (250, 202, 98)),
        ("RELATIVE L2 ERROR", f"{rl2:.4f}", "120 unseen geometries", (116, 218, 255)),
        ("COURANT NUMBER", "S = 0.50", "Strictly < 1/√2 ≈ 0.707", (255, 148, 122)),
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
    denom = max(f_ms, n_ms, 1e-6)
    wf = max(46, int(bmax * (f_ms / denom))); wn = max(46, int(bmax * (n_ms / denom)))
    draw.text((p4[0] + 42, by + 4), "EXACT FDTD", fill=(182, 202, 226), font=fl)
    draw.rounded_rectangle([bx0, by, bx0 + wf, by + 38], radius=10, fill=(255, 128, 88))
    tx_f = bx0 + wf + 16 if wf < bmax - 300 else bx0 + 18
    tc_f = (255, 168, 138) if wf < bmax - 300 else (12, 14, 20)
    draw.text((tx_f, by + 7), f"{f_ms:.2f} ms / 120 geoms", fill=tc_f, font=fml)
    draw.text((p4[0] + 42, by + 64), "MAXWELL-FNO2d", fill=(122, 248, 192), font=fl)
    draw.rounded_rectangle([bx0, by + 60, bx0 + wn, by + 98], radius=10, fill=(112, 246, 192))
    tx_n = bx0 + wn + 16 if wn < bmax - 300 else bx0 + 18
    tc_n = (122, 248, 192) if wn < bmax - 300 else (12, 14, 20)
    draw.text((tx_n, by + 67), f"{n_ms:.2f} ms  ({sp:.1f}× vs Yee FDTD)", fill=tc_n, font=fml)

    draw.text((74, H - 54), f"PROJECT MAXWELL  ·  Film: {sm.get('film_resolution','3840×2160 @ 30fps')}  ·  Generated on EVO-X1 (24-core Linux)", fill=(128, 152, 184), font=fl)
    img.save(OUT_PNG, "PNG")
    print(f"SAVED {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
