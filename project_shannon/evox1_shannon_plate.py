import json
import math
import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WORK = sys.argv[1] if len(sys.argv) > 1 else "./vault/shannon"
DATA_JSON = os.path.join(WORK, "shannon_gauntlet_results.json")
DATA_NPZ = os.path.join(WORK, "shannon_visual_data.npz")
OUT_PNG = os.path.join(WORK, "shannon_entropy_plate_4k.png")

W, H = 3840, 2160
BG = (7, 11, 20)
PANEL_BG = (11, 17, 30)
BORDER = (36, 56, 86)
GRID = (24, 38, 60)
TEXT = (232, 240, 250)
MUTED = (140, 160, 190)
CYAN = (34, 211, 238)
EMERALD = (52, 211, 153)
AMBER = (251, 191, 36)
CORAL = (248, 113, 113)
VIOLET = (167, 139, 250)
SLATE = (90, 108, 138)

FONT_BOLD = "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Bold.otf"
FONT_REG = "/usr/share/fonts/abattis-cantarell-fonts/Cantarell-Regular.otf"
FONT_MONO = "/usr/share/fonts/adobe-source-code-pro-fonts/SourceCodePro-Regular.otf"


def fnt(path, size):
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def draw_panel(draw, box, title, subtitle):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, radius=18, fill=PANEL_BG, outline=BORDER, width=2)
    draw.text((x0 + 28, y0 + 20), title, font=fnt(FONT_BOLD, 30), fill=TEXT)
    draw.text((x0 + 28, y0 + 58), subtitle, font=fnt(FONT_REG, 20), fill=MUTED)
    draw.line([(x0 + 24, y0 + 92), (x1 - 24, y0 + 92)], fill=GRID, width=2)


def short_name(name: str) -> str:
    rep = {
        "linux_rdrand": "L: RDRAND (on-die)",
        "linux_rdseed": "L: RDSEED (N/A SKU)",
        "linux_rdtscp_naive_stuck": "L: RDTSCP Naive (trap)",
        "linux_rdtscp_jitter_raw": "L: RDTSCP+L1/L2 Raw",
        "linux_rdtscp_jitter_whitened": "L: RDTSCP + SHA256",
        "linux_core_race_raw": "L: Core Race Raw",
        "linux_core_race_whitened": "L: Core Race + SHA256",
        "linux_getrandom": "L: getrandom (kernel)",
        "linux_audio_adc_raw": "L: ALSA Mic Raw",
        "linux_audio_adc_whitened": "L: ALSA Mic + SHA256",
        "win11_qpc_jitter_raw": "W: QPC Jitter Raw",
        "win11_qpc_jitter_whitened": "W: QPC + SHA256",
        "win11_core_race_raw": "W: Core Race Raw",
        "win11_core_race_whitened": "W: Core Race + SHA256",
        "win11_cng_csprng": "W: CNG CSPRNG",
        "win11_webcam_qrng_raw": "W: Webcam (ISP clamp)",
        "win11_webcam_qrng_nz_raw": "W: Webcam NonZero Raw",
        "win11_webcam_qrng_whitened": "W: Webcam NZ + SHA256",
        "win11_audio_adc_raw": "W: Mic ADC Raw",
        "win11_audio_adc_whitened": "W: Mic ADC + SHA256",
        "mac_arm_rndr": "M6: ARM RNDR (N/A)",
        "mac_arm_rndrrs": "M6: ARM RNDRRS (N/A)",
        "mac_secrandom": "M6: SecRandom (SEP)",
        "mac_cntvct_jitter_raw": "M6: CNTVCT+L1/L2 Raw",
        "mac_cntvct_jitter_whitened": "M6: CNTVCT + SHA256",
        "mac_core_race_raw": "M6: Core Race Raw",
        "mac_core_race_whitened": "M6: Core Race + SHA256",
        "mac_metal_gpu_race_raw": "M6: Metal GPU Race Raw",
        "mac_metal_gpu_race_whitened": "M6: Metal GPU + SHA256",
        "ctrl_xoshiro256ss": "CTRL: xoshiro256**",
        "ctrl_randu_lcg": "CTRL: IBM RANDU (1968)",
    }
    return rep.get(name, name)


def verdict_color(v):
    if v == "PASS":
        return EMERALD
    if v == "RAW_BIASED":
        return AMBER
    if v == "UNSUPPORTED":
        return SLATE
    return CORAL


def cell_color(ok_val, warn_val=False):
    if ok_val:
        return (16, 78, 60)
    if warn_val:
        return (88, 62, 16)
    return (96, 30, 36)


def main():
    data = json.load(open(DATA_JSON))
    npz = np.load(DATA_NPZ)
    sources = data["sources"]

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # Subtle background grid
    for gx in range(0, W, 160):
        draw.line([(gx, 0), (gx, H)], fill=(12, 19, 34), width=1)
    for gy in range(0, H, 160):
        draw.line([(0, gy), (W, gy)], fill=(12, 19, 34), width=1)

    # Header
    draw.rectangle([0, 0, W, 152], fill=(9, 14, 26))
    draw.line([(0, 152), (W, 152)], fill=CYAN, width=3)
    draw.text((64, 28), "PROJECT SHANNON  //  HARDWARE & QUANTUM ENTROPY LAB", font=fnt(FONT_BOLD, 48), fill=TEXT)
    sub = (f"Win11 (Ryzen AI 9 HX 370) + Linux (Ryzen AI 9 HX 370) + macOS (Apple M6)  |  "
           f"{data['total_sources_tested']} live streams  |  {data['sources_passed']} PASS  |  {data['sources_raw_biased']} RAW WARN  |  {data['sources_failed']} FAIL")
    draw.text((66, 94), sub, font=fnt(FONT_REG, 22), fill=CYAN)

    # Top-right badge strip
    badges = [
        ("TARGET", "128 KB / STREAM", CYAN),
        ("WHITENER", "SHA-256 4:1", VIOLET),
        ("CONTROL", "RANDU (15 PLANES)", CORAL),
    ]
    bx = W - 64
    for lbl, val, col in reversed(badges):
        bw = 250
        bx -= bw
        draw.rounded_rectangle([bx, 34, bx + bw, 118], radius=12, fill=(14, 23, 40), outline=col, width=2)
        draw.text((bx + 18, 46), lbl, font=fnt(FONT_MONO, 16), fill=MUTED)
        draw.text((bx + 18, 72), val, font=fnt(FONT_BOLD, 21), fill=col)
        bx -= 18

    # ---------- PANEL A: 8-Test Statistical Gauntlet Heatmap Scorecard ----------
    pa = (56, 184, 2160, 1168)
    draw_panel(draw, pa, "A. 8-Test Cryptographic & Physical Entropy Gauntlet",
               "Shannon H1, Min-Entropy H_inf, NIST Monobit, Byte Chi2, Wald-Wolfowitz Runs, Lag 1-16 Autocorr, zlib-9 Ratio, Marsaglia (9,-6,1) KS")

    cols = ["H1 (b/B)", "H_inf", "Mono p", "Chi2 p", "Runs p", "Max |r|", "zlib-9", "Marsaglia", "Verdict"]
    col_x = [pa[0] + 410 + i * 184 for i in range(len(cols))]
    hy = pa[1] + 108
    for i, c in enumerate(cols):
        draw.text((col_x[i] + 12, hy), c, font=fnt(FONT_BOLD, 19), fill=CYAN)

    live_rows = [s for s in sources if s["verdict"] != "UNSUPPORTED"]
    # Show all rows cleanly except duplicate mac_arm_rndrrs unsupported row (includes M6 Metal GPU Raw & Whitened!)
    display_rows = [s for s in sources if s["name"] != "mac_arm_rndrrs"]
    row_h = min(31, (pa[3] - hy - 38) // max(len(display_rows), 1))
    ry = hy + 30
    for s in display_rows:
        v = s["verdict"]
        draw.text((pa[0] + 28, ry + (row_h - 16) // 2), short_name(s["name"]), font=fnt(FONT_MONO, 14),
                  fill=TEXT if v != "UNSUPPORTED" else MUTED)
        if v == "UNSUPPORTED":
            draw.rounded_rectangle([col_x[0], ry + 2, col_x[-1] + 150, ry + row_h - 2], radius=4, fill=(22, 30, 46))
            note = s.get("note", "Unavailable")[:84]
            draw.text((col_x[0] + 14, ry + (row_h - 15) // 2), f"UNSUPPORTED: {note}", font=fnt(FONT_MONO, 13), fill=MUTED)
            ry += row_h
            continue

        cells = [
            (f"{s['h1']:.4f}", s["h1"] >= 7.985, s["h1"] >= 7.0),
            (f"{s['h_inf']:.3f}", s["h_inf"] >= 7.75, s["h_inf"] >= 6.0),
            (f"{s['monobit_p']:.1e}", s["monobit_p"] >= 0.001, s["monobit_p"] >= 1e-6),
            (f"{s['chi2_p']:.1e}", s["chi2_p"] >= 0.001, s["chi2_p"] >= 1e-6),
            (f"{s['runs_p']:.1e}", s["runs_p"] >= 0.001, s["runs_p"] >= 1e-6),
            (f"{s['max_abs_autocorr']:.4f}", s["max_abs_autocorr"] < 0.02, s["max_abs_autocorr"] < 0.10),
            (f"{s['zlib_ratio']:.4f}", s["zlib_ratio"] >= 0.995, s["zlib_ratio"] >= 0.90),
            (f"{s['marsaglia_ks_p']:.1e}", s["marsaglia_ks_p"] >= 0.001, s["marsaglia_ks_p"] >= 1e-6),
        ]
        for i, (txt, ok, wrn) in enumerate(cells):
            bg = cell_color(ok, wrn)
            draw.rounded_rectangle([col_x[i] + 2, ry + 2, col_x[i] + 174, ry + row_h - 2], radius=4, fill=bg)
            draw.text((col_x[i] + 14, ry + (row_h - 15) // 2), txt, font=fnt(FONT_MONO, 14), fill=TEXT)

        vc = verdict_color(v)
        vtxt = "RAW WARN" if v == "RAW_BIASED" else v
        draw.rounded_rectangle([col_x[-1] + 2, ry + 2, col_x[-1] + 162, ry + row_h - 2], radius=4, fill=(14, 23, 40), outline=vc, width=2)
        draw.text((col_x[-1] + 18, ry + (row_h - 15) // 2), vtxt, font=fnt(FONT_BOLD, 14), fill=vc)
        ry += row_h

    # ---------- PANEL B: 3D Marsaglia Spectral Hyperplane Proof ----------
    pb = (2192, 184, 3784, 1168)
    draw_panel(draw, pb, "B. 3D Marsaglia Spectral Hyperplane Proof (9,-6,1)",
               "IBM RANDU collapses into 15 discrete planes in [0,1)^3; real hardware & sensor noise fills space uniformly")

    # Choose 3 streams to compare side-by-side
    cand_right = "mac_metal_gpu_race_whitened" if "mac_metal_gpu_race_whitened_cloud" in npz else (
        "win11_webcam_qrng_whitened" if "win11_webcam_qrng_whitened_cloud" in npz else "win11_cng_csprng"
    )
    trio = [
        ("ctrl_randu_lcg", "IBM RANDU (1968)\n15 hyperplanes (FAIL)", CORAL),
        ("linux_rdrand", "Linux RDRAND\nOn-die TRNG/DRBG", CYAN),
        (cand_right, "Apple M6 Metal GPU\nZero-seed race + SHA256" if cand_right == "mac_metal_gpu_race_whitened" else short_name(cand_right) + "\nPhysical / CSPRNG", EMERALD),
    ]

    # Projection basis that looks edge-on down the (9, -6, 1) plane normal!
    e1 = np.array([6.0, 9.0, 0.0], dtype=np.float64); e1 /= np.linalg.norm(e1)
    nvec = np.array([9.0, -6.0, 1.0], dtype=np.float64); nvec /= np.linalg.norm(nvec)
    e2 = np.cross(nvec, e1); e2 /= np.linalg.norm(e2)

    cw = (pb[2] - pb[0] - 96) // 3
    for idx, (sname, label, col) in enumerate(trio):
        cx0 = pb[0] + 28 + idx * (cw + 20)
        cx1 = cx0 + cw
        cy0 = pb[1] + 124
        cy1 = cy0 + 470
        draw.rounded_rectangle([cx0, cy0, cx1, cy1], radius=12, fill=(6, 10, 18), outline=col, width=2)
        if f"{sname}_cloud" in npz:
            pts = npz[f"{sname}_cloud"].astype(np.float64) - 0.5
            # Edge-on rotated view (u = e1, v = nvec) reveals RANDU's 15 crystal planes immediately!
            xp = pts @ e1
            yp = pts @ nvec
            s_scale = 0.62
            pxs = cx0 + cw * 0.5 + xp * cw * s_scale
            pys = cy0 + 235 - yp * 360 * s_scale
            for x, y in zip(pxs, pys):
                if cx0 + 8 < x < cx1 - 8 and cy0 + 8 < y < cy1 - 8:
                    draw.rectangle([x, y, x + 2, y + 2], fill=col)

        draw.text((cx0 + 16, cy1 + 14), label.split("\n")[0], font=fnt(FONT_BOLD, 21), fill=col)
        draw.text((cx0 + 16, cy1 + 42), label.split("\n")[1], font=fnt(FONT_REG, 18), fill=MUTED)

        # Mini spectral residual histogram directly below each scatter
        hy0 = cy1 + 88
        hy1 = pb[3] - 58
        draw.rounded_rectangle([cx0, hy0, cx1, hy1], radius=10, fill=(8, 13, 24), outline=GRID, width=1)
        draw.text((cx0 + 12, hy0 + 8), "9u0 - 6u1 + u2 projection", font=fnt(FONT_MONO, 15), fill=MUTED)
        if f"{sname}_proj" in npz:
            proj = npz[f"{sname}_proj"]
            hist, _ = np.histogram(proj, bins=72, range=(-6.0, 10.0))
            hmax = max(float(hist.max()), 1.0)
            bw = (cw - 24) / 72.0
            for b, val in enumerate(hist):
                bh = (val / hmax) * (hy1 - hy0 - 52)
                bx0 = cx0 + 12 + b * bw
                draw.rectangle([bx0, hy1 - 12 - bh, bx0 + max(bw - 1, 1), hy1 - 12], fill=col)

    draw.text((pb[0] + 28, pb[3] - 38), "Edge-on projection onto plane normal n = (9, -6, 1) / sqrt(118). Spikes = forbidden lattice structure.",
              font=fnt(FONT_MONO, 16), fill=MUTED)

    # ---------- PANEL C: Raw vs SHA-256 Whitening Entropy Recovery ----------
    pc = (56, 1200, 1310, 2104)
    draw_panel(draw, pc, "C. Raw vs. SHA-256 Conditioning",
               "Min-entropy H_inf (bits/byte, ideal = 8.0) before vs. after 4:1 SHA-256 whitening")

    pairs = [
        ("linux_rdtscp_jitter_raw", "linux_rdtscp_jitter_whitened", "L: RDTSCP"),
        ("linux_core_race_raw", "linux_core_race_whitened", "L: Race"),
        ("win11_qpc_jitter_raw", "win11_qpc_jitter_whitened", "W: QPC"),
        ("win11_webcam_qrng_nz_raw", "win11_webcam_qrng_whitened", "W: Webcam"),
        ("win11_audio_adc_raw", "win11_audio_adc_whitened", "W: Mic"),
        ("mac_core_race_raw", "mac_core_race_whitened", "M6: Race"),
        ("mac_metal_gpu_race_raw", "mac_metal_gpu_race_whitened", "M6: GPU"),
    ]
    by_name = {s["name"]: s for s in live_rows}
    active_pairs = [(r, w, lbl) for r, w, lbl in pairs if r in by_name and w in by_name]

    gx0, gy0, gx1, gy1 = pc[0] + 92, pc[1] + 144, pc[2] - 40, pc[3] - 110
    for tick in [0, 2, 4, 6, 8]:
        ty = gy1 - (tick / 8.85) * (gy1 - gy0)
        draw.line([(gx0, ty), (gx1, ty)], fill=GRID, width=2)
        draw.text((gx0 - 48, ty - 11), f"{tick}.0", font=fnt(FONT_MONO, 18), fill=MUTED)
    ideal_y = gy1 - (8.0 / 8.85) * (gy1 - gy0)
    draw.line([(gx0, ideal_y), (gx1, ideal_y)], fill=EMERALD, width=2)

    if active_pairs:
        group_w = (gx1 - gx0) / float(len(active_pairs))
        for i, (rk, wk, lbl) in enumerate(active_pairs):
            cx = gx0 + (i + 0.5) * group_w
            bw = min(56, int(group_w * 0.34))
            vr = by_name[rk]["h_inf"]
            vw = by_name[wk]["h_inf"]
            yr = gy1 - (vr / 8.85) * (gy1 - gy0)
            yw = gy1 - (vw / 8.85) * (gy1 - gy0)
            draw.rounded_rectangle([cx - bw - 4, yr, cx - 4, gy1], radius=5, fill=AMBER)
            draw.rounded_rectangle([cx + 4, yw, cx + bw + 4, gy1], radius=5, fill=EMERALD)
            draw.text((cx - bw - 6, yr - 26), f"{vr:.2f}", font=fnt(FONT_MONO, 15), fill=AMBER)
            draw.text((cx + 4, yw - 26), f"{vw:.2f}", font=fnt(FONT_MONO, 15), fill=EMERALD)
            draw.text((cx - 52, gy1 + 16), lbl, font=fnt(FONT_BOLD, 17), fill=TEXT)

    draw.rounded_rectangle([pc[0] + 100, pc[3] - 58, pc[0] + 124, pc[3] - 34], radius=4, fill=AMBER)
    draw.text((pc[0] + 134, pc[3] - 56), "Raw Unconditioned", font=fnt(FONT_REG, 19), fill=TEXT)
    draw.rounded_rectangle([pc[0] + 350, pc[3] - 58, pc[0] + 374, pc[3] - 34], radius=4, fill=EMERALD)
    draw.text((pc[0] + 384, pc[3] - 56), "SHA-256 Whitened", font=fnt(FONT_REG, 19), fill=TEXT)

    # ---------- PANEL D: Harvest Throughput (Log-Scale MB/s) ----------
    pd = (1342, 1200, 2610, 2104)
    draw_panel(draw, pd, "D. Entropy Harvest Throughput (Log Scale)",
               "Measured MB/s across bare-metal CPU TRNG, OS CSPRNG, jitter, and physical sensors")

    ranked = sorted([s for s in live_rows if s.get("mb_per_s", 0) > 0], key=lambda s: s["mb_per_s"], reverse=True)[:15]
    lx0, lx1 = pd[0] + 305, pd[2] - 115
    ly0, ly1 = pd[1] + 126, pd[3] - 78
    lo_exp, hi_exp = -3.0, 4.3  # 0.001 to 20,000 MB/s
    for exp in [-3, -2, -1, 0, 1, 2, 3, 4]:
        tx = lx0 + ((exp - lo_exp) / (hi_exp - lo_exp)) * (lx1 - lx0)
        draw.line([(tx, ly0), (tx, ly1)], fill=GRID, width=2)
        lbl = f"10^{exp}" if exp < 0 or exp >= 3 else str(int(10 ** exp))
        draw.text((tx - 18, ly1 + 12), lbl, font=fnt(FONT_MONO, 16), fill=MUTED)
    draw.text((lx0 + (lx1 - lx0) // 2 - 36, ly1 + 38), "MB / sec (log10)", font=fnt(FONT_REG, 18), fill=MUTED)

    if ranked:
        bh = (ly1 - ly0) / float(len(ranked))
        for i, s in enumerate(ranked):
            y = ly0 + i * bh
            val = max(s["mb_per_s"], 1e-3)
            frac = max(0.02, min(1.0, (math.log10(val) - lo_exp) / (hi_exp - lo_exp)))
            bx1 = lx0 + frac * (lx1 - lx0)
            col = VIOLET if s["kind"].startswith("control") else (CYAN if "trng" in s["kind"] or "csprng" in s["kind"] else (EMERALD if "quantum" in s["kind"] or "sensor" in s["kind"] else AMBER))
            draw.text((pd[0] + 24, y + (bh - 20) // 2), short_name(s["name"]), font=fnt(FONT_MONO, 17), fill=TEXT)
            draw.rounded_rectangle([lx0, y + 6, bx1, y + bh - 6], radius=5, fill=col)
            txt = f"{val:.1f}" if val >= 10 else (f"{val:.2f}" if val >= 0.1 else f"{val:.4f}")
            draw.text((bx1 + 10, y + (bh - 20) // 2), f"{txt} MB/s", font=fnt(FONT_MONO, 16), fill=TEXT)

    # ---------- PANEL E: Autocorrelation Spectrum & Monte Carlo Pi ----------
    pe = (2642, 1200, 3784, 2104)
    draw_panel(draw, pe, "E. Lag Autocorrelation & Monte Carlo Pi",
               "Top: byte correlation r_k (lags 1..16). Bottom: |pi_hat - pi| convergence")

    # Top plot: autocorrelation
    ax0, ay0, ax1, ay1 = pe[0] + 94, pe[1] + 130, pe[2] - 40, pe[1] + 448
    draw.rounded_rectangle([ax0, ay0, ax1, ay1], radius=8, fill=(8, 13, 24), outline=GRID, width=1)
    y_mid = (ay0 + ay1) / 2.0
    ac_max = 0.85
    draw.line([(ax0, y_mid), (ax1, y_mid)], fill=(55, 78, 110), width=2)
    for yv in [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75]:
        ty = y_mid - (yv / ac_max) * ((ay1 - ay0) * 0.46)
        draw.line([(ax0, ty), (ax1, ty)], fill=GRID, width=1)
        draw.text((ax0 - 62, ty - 9), f"{yv:+.2f}", font=fnt(FONT_MONO, 14), fill=MUTED)

    ac_picks = [
        ("linux_rdrand", "RDRAND", CYAN),
        ("mac_metal_gpu_race_raw", "M6 GPU Raw", CORAL),
        ("mac_metal_gpu_race_whitened", "M6 GPU+SHA", EMERALD),
        ("mac_secrandom", "M6 SecRand", VIOLET),
    ]
    ac_picks = [(k, lbl, c) for k, lbl, c in ac_picks if f"{k}_ac" in npz]
    for idx, (k, lbl, col) in enumerate(ac_picks):
        vals = npz[f"{k}_ac"]
        pts = []
        for i, v in enumerate(vals):
            v_clamped = max(-ac_max, min(ac_max, float(v)))
            px = ax0 + 24 + (i / 15.0) * (ax1 - ax0 - 48)
            py = y_mid - (v_clamped / ac_max) * ((ay1 - ay0) * 0.46)
            pts.append((px, py))
        draw.line(pts, fill=col, width=3)
        for px, py in pts:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
        draw.text((ax0 + 16 + idx * 235, ay1 + 8), f"-- {lbl}", font=fnt(FONT_BOLD, 16), fill=col)

    # Bottom plot: Monte Carlo Pi error (log scale)
    mx0, my0, mx1, my1 = pe[0] + 94, pe[1] + 516, pe[2] - 40, pe[3] - 80
    draw.rounded_rectangle([mx0, my0, mx1, my1], radius=8, fill=(8, 13, 24), outline=GRID, width=1)
    draw.text((mx0 + 12, my0 + 8), "Monte Carlo |pi_hat - pi| vs. Sample Pairs N", font=fnt(FONT_MONO, 16), fill=MUTED)
    mc_picks = [
        ("ctrl_randu_lcg", "RANDU", CORAL),
        ("linux_rdrand", "RDRAND", CYAN),
        ("mac_secrandom", "M6 SecRand", VIOLET),
        ("mac_metal_gpu_race_whitened", "M6 GPU+SHA", EMERALD),
    ]
    mc_picks = [(k, lbl, c) for k, lbl, c in mc_picks if k in by_name and by_name[k].get("mc_pi_curve")]
    n_lo, n_hi = math.log10(500), math.log10(16000)
    e_lo, e_hi = -3.8, -0.3
    for ev in [-3, -2, -1]:
        ey = my1 - 18 - ((ev - e_lo) / (e_hi - e_lo)) * (my1 - my0 - 62)
        draw.line([(mx0, ey), (mx1, ey)], fill=GRID, width=1)
        draw.text((mx0 - 66, ey - 9), f"10^{ev}", font=fnt(FONT_MONO, 14), fill=MUTED)

    for idx, (k, lbl, col) in enumerate(mc_picks):
        curve = by_name[k]["mc_pi_curve"]
        pts = []
        for p in curve:
            px = mx0 + 20 + ((math.log10(max(p["n"], 500)) - n_lo) / (n_hi - n_lo)) * (mx1 - mx0 - 40)
            ev = max(e_lo, min(e_hi, math.log10(max(p["err"], 1e-4))))
            py = my1 - 18 - ((ev - e_lo) / (e_hi - e_lo)) * (my1 - my0 - 62)
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=col, width=3)
        for px, py in pts:
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col)
        draw.text((mx0 + 16 + idx * 235, my1 + 12), f"-- {lbl} (err={curve[-1]['err']:.4f})", font=fnt(FONT_BOLD, 15), fill=col)

    # Footer
    draw.text((58, H - 38), "Glacier.ScienceLab  //  Suite #11 PROJECT SHANNON  //  Measured live on Win11 (Ryzen AI 9), Linux (Ryzen AI 9), and macOS (Apple M6 Metal 4).",
              font=fnt(FONT_MONO, 17), fill=MUTED)

    img.save(OUT_PNG, "PNG")
    print(f"[plate] Saved 4K plate -> {OUT_PNG} ({os.path.getsize(OUT_PNG):,} bytes)")


if __name__ == "__main__":
    main()
