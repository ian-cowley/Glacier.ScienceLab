#!/usr/bin/env python3
"""PROJECT GENESIS — EVO-X1 24-Core Gray-Scott Turing Morphogenesis Phase Sweep.

Sweeps 48 x 48 = 2,304 reaction-diffusion worlds across all 24 CPU cores:
  F in [0.010, 0.082], k in [0.042, 0.068]
  48x48 spatial grid x 1,400 PDE steps per world = 3.22 MILLION PDE steps!

Outputs (pure numpy + PIL, zero extra deps):
  turing_phase_atlas_4k.png  (3840x2160 museum poster stitching all 2,304 live worlds!)
  turing_phase_map.json      (compact 48x48 regime metrics + 12 curated landmarks)
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path(__file__).resolve().parent
NX, NY = 48, 48
GRID = 48
STEPS = 1400
F_MIN, F_MAX = 0.010, 0.082
K_MIN, K_MAX = 0.042, 0.068


def sim_one(args):
    iy, ix, F, k, seed = args
    rng = np.random.default_rng(seed)
    U = np.ones((GRID, GRID), dtype=np.float32)
    V = np.zeros((GRID, GRID), dtype=np.float32)
    # Seed central cluster + 3 asymmetric starter spots so rich waves/labyrinths bloom
    c = GRID // 2
    U[c - 4:c + 4, c - 4:c + 4] = 0.50
    V[c - 4:c + 4, c - 4:c + 4] = 0.25
    for _ in range(3):
        px = int(rng.integers(8, GRID - 8))
        py = int(rng.integers(8, GRID - 8))
        U[py - 2:py + 2, px - 2:px + 2] = 0.55
        V[py - 2:py + 2, px - 2:px + 2] = 0.25
    U += rng.uniform(-0.02, 0.02, (GRID, GRID)).astype(np.float32)
    V += rng.uniform(0.0, 0.02, (GRID, GRID)).astype(np.float32)

    Du, Dv = 0.16, 0.08
    for _ in range(STEPS):
        lapU = (np.roll(U, 1, 0) + np.roll(U, -1, 0) + np.roll(U, 1, 1) + np.roll(U, -1, 1) - 4.0 * U)
        lapV = (np.roll(V, 1, 0) + np.roll(V, -1, 0) + np.roll(V, 1, 1) + np.roll(V, -1, 1) - 4.0 * V)
        uvv = U * V * V
        U += Du * lapU - uvv + F * (1.0 - U)
        V += Dv * lapV + uvv - (F + k) * V
        np.clip(U, 0.0, 1.0, out=U)
        np.clip(V, 0.0, 1.0, out=V)

    mean_v = float(V.mean())
    std_v = float(V.std())
    gx = np.abs(np.diff(V, axis=1)).mean()
    gy = np.abs(np.diff(V, axis=0)).mean()
    grad_e = float(gx + gy)
    # Render crisp RGB tile colored by biological regime (cyan-gold-emerald-obsidian)
    vn = np.clip((V - V.min()) / (V.max() - V.min() + 1e-5), 0.0, 1.0)
    if std_v < 0.015:
        tile = np.full((GRID, GRID, 3), [10, 14, 22], dtype=np.uint8)
    else:
        # Palette shifts subtly across (F, k) space so phase transitions pop!
        t_hue = ix / (NX - 1)
        r_c = (40 + 210 * t_hue) * vn + 14 * (1 - vn)
        g_c = (195 + 40 * (1 - t_hue) - 35 * (iy / (NY - 1))) * vn + 22 * (1 - vn)
        b_c = (235 - 125 * t_hue) * vn + 36 * (1 - vn)
        tile = np.stack([r_c, g_c, b_c], axis=-1).clip(0, 255).astype(np.uint8)
    return iy, ix, round(mean_v, 4), round(std_v, 4), round(grad_e, 4), tile


def load_font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def main():
    t0 = time.time()
    ncpu = min(24, mp.cpu_count() or 4)
    print(f"[evox1] Sweeping {NX}x{NY} = {NX*NY:,} Gray-Scott Turing worlds on {ncpu} CPU cores...", flush=True)

    tasks = []
    for iy in range(NY):
        F = float(F_MIN + (F_MAX - F_MIN) * (iy / (NY - 1)))
        for ix in range(NX):
            k = float(K_MIN + (K_MAX - K_MIN) * (ix / (NX - 1)))
            tasks.append((iy, ix, F, k, 10000 + iy * NX + ix))

    # Build 4K poster canvas (3840x2160)
    atlas_w, atlas_h = 3840, 2160
    poster = Image.new("RGB", (atlas_w, atlas_h), (6, 9, 14))
    grid_w, grid_h = 3456, 1728  # Exact 72px wide x 36px high per cell? No, keep square tiles!
    tile_px = 38
    gw, gh = NX * tile_px, NY * tile_px  # 1824 x 1824
    ox = (atlas_w - gw) // 2 - 420
    oy = 210

    means = np.zeros((NY, NX), dtype=np.float32)
    stds = np.zeros((NY, NX), dtype=np.float32)
    grads = np.zeros((NY, NX), dtype=np.float32)
    alive_count = 0

    with mp.Pool(processes=ncpu) as pool:
        for done, (iy, ix, mv, sv, ge, tile) in enumerate(pool.imap_unordered(sim_one, tasks, chunksize=8), 1):
            means[iy, ix] = mv
            stds[iy, ix] = sv
            grads[iy, ix] = ge
            if sv >= 0.015:
                alive_count += 1
            im_t = Image.fromarray(tile).resize((tile_px - 1, tile_px - 1), Image.NEAREST)
            # Plot high F at top
            py = oy + (NY - 1 - iy) * tile_px
            px = ox + ix * tile_px
            poster.paste(im_t, (px, py))
            if done % 384 == 0:
                print(f"  [evox1] {done:4d}/{NX*NY} worlds done ({time.time()-t0:.1f}s)", flush=True)

    dr = ImageDraw.Draw(poster)
    f_t = load_font(54, bold=True)
    f_s = load_font(28, bold=False)
    f_lbl = load_font(26, bold=True)

    dr.text((92, 48), "PROJECT GENESIS  |  TURING MORPHOGENESIS 2,304-WORLD PHASE ATLAS (4K)", fill=(212, 169, 98), font=f_t)
    dr.text((92, 116), f"Computed across {ncpu} EVO-X1 CPU cores  •  {NX*NY*STEPS:,} Gray-Scott PDE steps  •  {alive_count:,} structured living regimes discovered", fill=(154, 166, 186), font=f_s)

    # Frame grid + axes
    dr.rectangle((ox - 3, oy - 3, ox + gw + 2, oy + gh + 2), outline=(212, 169, 98), width=3)
    dr.text((ox, oy + gh + 20), f"Kill Rate  k:  {K_MIN:.3f}  ───────────────────────────────────────►  {K_MAX:.3f}", fill=(210, 218, 232), font=f_lbl)
    dr.text((ox - 295, oy + 40), f"F = {F_MAX:.3f}", fill=(210, 218, 232), font=f_lbl)
    dr.text((ox - 295, oy + gh // 2), "Feed Rate F", fill=(212, 169, 98), font=f_lbl)
    dr.text((ox - 295, oy + gh - 50), f"F = {F_MIN:.3f}", fill=(210, 218, 232), font=f_lbl)

    # Right-side legend & curated landmark zoom cards
    rx = ox + gw + 70
    dr.text((rx, oy + 10), "CURATED BIOLOGICAL LANDMARKS", fill=(212, 169, 98), font=f_lbl)
    landmarks = [
        {"name": "Mitosis (Dividing Cells)", "F": 0.0367, "k": 0.0649},
        {"name": "Coral Growth", "F": 0.0545, "k": 0.0620},
        {"name": "Labyrinth (Brain Coral)", "F": 0.0370, "k": 0.0600},
        {"name": "Solitons (Pulsing Spots)", "F": 0.0300, "k": 0.0620},
        {"name": "Zebra Stripes", "F": 0.0420, "k": 0.0600},
        {"name": "Spiral Chaos", "F": 0.0140, "k": 0.0540},
        {"name": "Fingerprint Maze", "F": 0.0500, "k": 0.0610},
        {"name": "Negative Holes", "F": 0.0620, "k": 0.0610},
        {"name": "U-Skate Worms", "F": 0.0620, "k": 0.0609},
        {"name": "Bubble Foam", "F": 0.0740, "k": 0.0610},
        {"name": "Thunder Waves", "F": 0.0180, "k": 0.0510},
        {"name": "Reef Spots", "F": 0.0260, "k": 0.0610},
    ]
    for i, lm in enumerate(landmarks):
        ly = oy + 64 + i * 52
        dr.text((rx, ly), f"• {lm['name']:26s} F={lm['F']:.4f}  k={lm['k']:.4f}", fill=(224, 232, 244), font=f_s)
        # Plot subtle gold marker dot on phase atlas
        if F_MIN <= lm["F"] <= F_MAX and K_MIN <= lm["k"] <= K_MAX:
            mx = ox + int(((lm["k"] - K_MIN) / (K_MAX - K_MIN)) * (gw - 1))
            my = oy + int((1.0 - (lm["F"] - F_MIN) / (F_MAX - F_MIN)) * (gh - 1))
            dr.ellipse((mx - 7, my - 7, mx + 7, my + 7), outline=(255, 240, 175), width=2)

    # Render variance heatmap thumbnail below legend
    hm_w, hm_h = 620, 620
    hm_y = oy + 720
    norm_s = np.clip(stds / max(float(stds.max()), 1e-4), 0.0, 1.0)
    hm_rgb = np.stack([
        (norm_s ** 0.7 * 250).astype(np.uint8),
        (norm_s ** 1.1 * 185 + 20).astype(np.uint8),
        ((1.0 - norm_s) * 90 + norm_s * 75).astype(np.uint8),
    ], axis=-1)
    hm_img = Image.fromarray(np.flipud(hm_rgb)).resize((hm_w, hm_h), Image.NEAREST)
    dr.text((rx, hm_y - 38), "SPATIAL COMPLEXITY HEATMAP (std V)", fill=(94, 234, 212), font=f_lbl)
    dr.rectangle((rx - 2, hm_y - 2, rx + hm_w + 1, hm_y + hm_h + 1), outline=(94, 234, 212), width=2)
    poster.paste(hm_img, (rx, hm_y))

    atlas_path = OUT_DIR / "turing_phase_atlas_4k.png"
    poster.save(atlas_path)

    payload = {
        "nx": NX, "ny": NY,
        "f_min": F_MIN, "f_max": F_MAX,
        "k_min": K_MIN, "k_max": K_MAX,
        "steps_per_world": STEPS,
        "total_pde_steps": NX * NY * STEPS,
        "alive_count": alive_count,
        "elapsed_s": round(time.time() - t0, 2),
        "std_grid": [[round(float(v), 3) for v in row] for row in stds.tolist()],
        "landmarks": landmarks,
    }
    json_path = OUT_DIR / "turing_phase_map.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[evox1] DONE in {time.time()-t0:.1f}s | alive={alive_count}/{NX*NY} | atlas={atlas_path.stat().st_size:,} B", flush=True)


if __name__ == "__main__":
    main()
