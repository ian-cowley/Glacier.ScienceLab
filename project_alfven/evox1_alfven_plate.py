#!/usr/bin/env python3
"""
EVO-X1 4K Scientific Publication Plate for PROJECT ALFVÉN.
Pure numpy + PIL using verified Cantarell & SourceCodePro fonts.
"""
import json, math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 3840, 2160
VAULT = "./vault/alfven"
OUT_PNG = os.path.join(VAULT, "alfven_mhd_plate_4k.png")
EVAL_NPZ = os.path.join(VAULT, "alfven_eval_data.npz")
SUMMARY_JSON = os.path.join(VAULT, "alfven_colab_summary.json")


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


def vort_rgb(w):
    sc = max(float(np.quantile(np.abs(w), 0.985)), 1e-4)
    s = np.clip(w / sc, -1.0, 1.0)
    pos = np.clip(s, 0.0, 1.0); neg = np.clip(-s, 0.0, 1.0)
    r = np.clip(0.02 + 1.02 * (pos ** 0.82) + 0.14 * (neg ** 1.4), 0, 1)
    g = np.clip(0.04 + 0.56 * (pos ** 1.1) + 0.86 * (neg ** 0.82), 0, 1)
    b = np.clip(0.09 + 0.16 * (pos ** 1.6) + 1.04 * (neg ** 0.72), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def main():
    os.makedirs(VAULT, exist_ok=True)
    img = Image.new("RGB", (W, H), (5, 9, 18))
    draw = ImageDraw.Draw(img, "RGBA")
    for gx in range(0, W, 96): draw.line([(gx, 0), (gx, H)], fill=(16, 28, 46, 100), width=1)
    for gy in range(0, H, 96): draw.line([(0, gy), (W, gy)], fill=(16, 28, 46, 100), width=1)

    ft = load_font(54, True); fs = load_font(25); fp = load_font(29, True); fl = load_font(21); fml = load_font(18); fm = load_mono(20); fb = load_font(44, True)
    draw.rectangle([0, 0, W, 150], fill=(7, 13, 26, 245))
    draw.line([(0, 150), (W, 150)], fill=(255, 136, 88, 230), width=3)
    draw.text((74, 28), "PROJECT ALFVÉN  ·  RESISTIVE SPECTRAL MHD & PLASMA NEURAL SURROGATE", fill=(246, 250, 255), font=ft)
    draw.text((76, 100), "Orszag–Tang Alfvén Energy Exchange  |  Isotropic MHD Cascade Spectrum E(k)  |  ALFVEN-FNO2d Benchmark  |  EVO-X1 Plate", fill=(168, 194, 222), font=fs)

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

    # Panel A: Orszag-Tang Kinetic, Magnetic & Total Energy Exchange
    pbox(p1)
    draw.text((p1[0] + 34, p1[1] + 22), "A.  ORSZAG–TANG  ALFVÉN ENERGY EXCHANGE", fill=(255, 156, 104), font=fp)
    draw.text((p1[0] + 34, p1[1] + 62), "Kinetic E_kin(t), magnetic E_mag(t), and decaying total energy E_tot(t) (ν = η = 2.5e-3)", fill=(154, 178, 208), font=fl)
    ax0, ay0, ax1, ay1 = p1[0] + 92, p1[1] + 124, p1[2] - 58, p1[3] - 88
    draw.rectangle([ax0, ay0, ax1, ay1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    if "ot_ek" in ev and "ot_em" in ev:
        ek, em = ev["ot_ek"], ev["ot_em"]; et = ek + em
        emx = max(float(np.max(et)), 1e-4) * 1.15
        tp = lambda arr: [(ax0 + (i / max(len(arr) - 1, 1)) * (ax1 - ax0), ay1 - (float(v) / emx) * (ay1 - ay0) * 0.90 - 16) for i, v in enumerate(arr)]
        draw.line(tp(et), fill=(252, 212, 108), width=4)
        draw.line(tp(ek), fill=(104, 220, 255), width=4)
        draw.line(tp(em), fill=(255, 128, 102), width=4)
    draw.text((ax0 + 24, ay0 + 20), "— Total energy E_tot(t)", fill=(252, 212, 108), font=fml)
    draw.text((ax0 + 24, ay0 + 48), "— Kinetic energy E_kin(t)", fill=(104, 220, 255), font=fml)
    draw.text((ax0 + 24, ay0 + 76), "— Magnetic energy E_mag(t)", fill=(255, 128, 102), font=fml)
    draw.text(((ax0 + ax1) // 2 - 58, ay1 + 36), "Simulation Time (steps)", fill=(172, 194, 222), font=fl)

    # Panel B: Log-log isotropic MHD spectrum E(k) with k^-5/3 and k^-3/2 guides
    pbox(p2)
    draw.text((p2[0] + 34, p2[1] + 22), "B.  ISOTROPIC MHD ENERGY SPECTRUM  E(k)", fill=(104, 224, 250), font=fp)
    draw.text((p2[0] + 34, p2[1] + 62), "Log-log inertial cascade vs. Kolmogorov k^(-5/3) & Iroshnikov–Kraichnan k^(-3/2) slopes", fill=(154, 178, 208), font=fl)
    bx0, by0, bx1, by1 = p2[0] + 92, p2[1] + 124, p2[2] - 58, p2[3] - 88
    draw.rectangle([bx0, by0, bx1, by1], fill=(8, 13, 24), outline=(54, 78, 112), width=2)
    if "spec_k" in ev and "spec_e" in ev:
        kk, ee = ev["spec_k"], np.maximum(ev["spec_e"], 1e-12)
        lk, le = np.log10(kk), np.log10(ee)
        lx0, lx1 = float(lk[0]), float(lk[-1])
        ly0, ly1 = float(np.min(le)) - 0.3, float(np.max(le)) + 0.4
        if ly1 <= ly0: ly1 = ly0 + 1.0
        mp = lambda x, y: (bx0 + ((x - lx0) / (lx1 - lx0)) * (bx1 - bx0), by1 - ((y - ly0) / (ly1 - ly0)) * (by1 - by0))
        pts = [mp(float(a), float(b)) for a, b in zip(lk, le)]
        draw.line(pts, fill=(104, 224, 255), width=4)
        # Reference slope lines anchored at k=4
        ref_k = np.array([3.0, 28.0])
        base_e = float(le[3]) + 0.4
        p53 = [mp(float(np.log10(kv)), base_e - (5.0 / 3.0) * float(np.log10(kv / 3.0))) for kv in ref_k]
        p32 = [mp(float(np.log10(kv)), base_e - 0.25 - 1.5 * float(np.log10(kv / 3.0))) for kv in ref_k]
        draw.line(p53, fill=(252, 200, 102, 200), width=3)
        draw.line(p32, fill=(122, 248, 192, 200), width=3)
    draw.text((bx0 + 24, by1 - 108), "— Spectral MHD E(k)", fill=(104, 224, 255), font=fml)
    draw.text((bx0 + 24, by1 - 80), "— Reference k^(-5/3) (Kolmogorov)", fill=(252, 200, 102), font=fml)
    draw.text((bx0 + 24, by1 - 52), "— Reference k^(-3/2) (Iroshnikov–Kraichnan)", fill=(122, 248, 192), font=fml)
    draw.text(((bx0 + bx1) // 2 - 58, by1 + 36), "log10 Wavenumber k", fill=(172, 194, 222), font=fl)

    # Panel C: Exact 24-step Spectral MHD vs 1-Shot ALFVEN-FNO2d
    pbox(p3)
    draw.text((p3[0] + 34, p3[1] + 22), "C.  ALFVEN-FNO2d  VORTICITY PREDICTION  (UNSEEN TEST)", fill=(122, 246, 194), font=fp)
    draw.text((p3[0] + 34, p3[1] + 62), f"Coupled (ω, A_z) 1-shot forecast ({fno.get('params',0):,} params, 128×128 grid)", fill=(154, 178, 208), font=fl)
    if "w_true_ex" in ev and "w_pred_ex" in ev:
        ts = 620
        im_t = Image.fromarray(vort_rgb(ev["w_true_ex"]), "RGB").resize((ts, ts), Image.Resampling.BICUBIC)
        im_p = Image.fromarray(vort_rgb(ev["w_pred_ex"]), "RGB").resize((ts, ts), Image.Resampling.BICUBIC)
        y_im = p3[1] + 126
        img.paste(im_t, (p3[0] + 44, y_im)); img.paste(im_p, (p3[0] + 44 + ts + 36, y_im))
        draw.rectangle([p3[0] + 44, y_im, p3[0] + 44 + ts, y_im + ts], outline=(104, 220, 255), width=2)
        draw.rectangle([p3[0] + 44 + ts + 36, y_im, p3[0] + 44 + 2 * ts + 36, y_im + ts], outline=(122, 248, 192), width=2)
        draw.text((p3[0] + 60, y_im + 14), "EXACT 24-STEP SPECTRAL MHD", fill=(248, 250, 255), font=fml)
        draw.text((p3[0] + 60 + ts + 36, y_im + 14), "ALFVEN-FNO2d 1-SHOT", fill=(122, 248, 192), font=fml)
    draw.text((p3[0] + 44, p3[3] - 60), f"Final training MSE: {fno.get('final_loss',0):.6f}  (450 AdamW steps)", fill=(154, 178, 208), font=fm)

    # Panel D: Scorecard
    pbox(p4)
    draw.text((p4[0] + 34, p4[1] + 22), "D.  MHD SURROGATE ACCURACY  &  CUDA SPEEDUP", fill=(255, 166, 132), font=fp)
    draw.text((p4[0] + 34, p4[1] + 62), f"Benchmark on {sm.get('gpu_name','NVIDIA CUDA')}  ·  90 unseen coupled MHD states (24 RK4 steps)", fill=(154, 178, 208), font=fl)
    rel_l2 = fno.get("rel_l2", 0.0); sp = fno.get("speedup_x", 0.0)
    mhd_ms = fno.get("mhd_ms", 0.0); fno_ms = fno.get("fno_ms", 0.0)
    cards = [
        ("INFERENCE SPEEDUP", f"{sp:.1f}×", f"MHD {mhd_ms:.1f}ms → {fno_ms:.1f}ms", (252, 200, 102)),
        ("RELATIVE L2 ERROR", f"{rel_l2:.4f}", "Coupled (ω, A_z) fields", (118, 248, 188)),
        ("VORTICITY MAE (ω)", f"{fno.get('w_mae',0):.4f}", "Fluid circulation field", (104, 220, 255)),
        ("FLUX POTENTIAL MAE", f"{fno.get('a_mae',0):.4f}", "Magnetic vector potential A_z", (255, 148, 122)),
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
    denom = max(mhd_ms, fno_ms, 1e-6)
    wm = max(46, int(bmax * (mhd_ms / denom))); wf = max(46, int(bmax * (fno_ms / denom)))
    draw.text((p4[0] + 42, by + 4), "SPECTRAL MHD", fill=(255, 148, 122), font=fl)
    draw.rounded_rectangle([bx0, by, bx0 + wm, by + 38], radius=10, fill=(255, 128, 88))
    draw.text((bx0 + 18, by + 7), f"{mhd_ms:.2f} ms / 90 states (24 RK4 steps)", fill=(12, 14, 20), font=fml)
    draw.text((p4[0] + 42, by + 64), "ALFVEN-FNO2d", fill=(122, 248, 192), font=fl)
    draw.rounded_rectangle([bx0, by + 60, bx0 + wf, by + 98], radius=10, fill=(112, 246, 192))
    tx = bx0 + wf + 16 if wf < bmax - 300 else bx0 + 18
    tc = (122, 248, 192) if wf < bmax - 300 else (12, 14, 20)
    draw.text((tx, by + 67), f"{fno_ms:.2f} ms  ({sp:.1f}× vs spectral MHD)", fill=tc, font=fml)

    draw.text((74, H - 54), f"PROJECT ALFVÉN  ·  Film: {sm.get('film_resolution','3840×2160 @ 30fps')}  ·  Generated on EVO-X1 (24-core Linux)", fill=(128, 152, 184), font=fl)
    img.save(OUT_PNG, "PNG")
    print(f"SAVED {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
