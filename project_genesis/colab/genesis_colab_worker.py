#!/usr/bin/env python3
"""PROJECT GENESIS — Google Colab CUDA GPU Supercompute Worker.

  Exp 1: Real Growing Neural Cellular Automaton (NCA) with Wound-Healing Pool
    - 48x48x12 channels (RGBA visible + 8 hidden signaling channels).
    - Perception: fixed 3x3 Identity + Sobel-X + Sobel-Y (36 features).
    - MLP: Conv2d(36->48, 1x1) + ReLU + Conv2d(48->12, 1x1), fire-rate=0.5, alive mask.
    - Trains 3,200 Adam steps with a 256-state sample pool + half-plane/circular wound slicing!
    - Exports nca_trained_weights.json (compact browser-ready weights) & nca_regeneration_proof.png.

  Exp 2: Batched GPU Continuous Lenia Artificial-Life Discovery (256 parallel 2D-FFT worlds)
    - Evolves multi-ring Gaussian kernel genomes across 10 generations scoring homeostasis,
      motility, structural complexity, and survival.
    - Exports evolved_lenia_species.json, lenia_species_atlas_4k.png, and
      champion_spacetime_vol.npy (64x64x72 3D spacetime volume for physical 3D printing!).

  Exp 3: 4K UHD (3840x2160 @ 30fps, 18.0s = 540 frames) "GENESIS REEF" Ecosystem Film
    - 512x512 3-species coupled Lenia ecosystem on CUDA streamed directly to ffmpeg
      muxed with synthesized 48 kHz stereo deep-sea Just-Intonation ambient score.
    - Exports genesis_reef_4k.mp4, genesis_reef_contact_sheet.png, genesis_colab_summary.json.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
import wave
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import scipy.signal as sig
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/content/genesis_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


# ==============================================================================
# EXPERIMENT 1: Growing Neural Cellular Automaton (Mordvintsev et al. 2020)
# ==============================================================================
def make_bioluminescent_target(size: int = 48) -> np.ndarray:
    """Crisp RGBA deep-sea crystalline jellyfish / snowflake emblem."""
    hi = size * 4
    img = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    cx, cy = hi / 2.0, hi / 2.0

    # Outer 6-fold bioluminescent emerald/cyan ring
    r_out = hi * 0.34
    dr.ellipse((cx - r_out, cy - r_out, cx + r_out, cy + r_out), outline=(45, 226, 230, 255), width=int(hi * 0.045))

    # 6 golden-amber radial petals with glowing tips
    for k in range(6):
        ang = k * math.pi / 3.0 - math.pi / 2.0
        ca, sa = math.cos(ang), math.sin(ang)
        p1 = (cx + hi * 0.09 * ca, cy + hi * 0.09 * sa)
        p2 = (cx + hi * 0.36 * ca, cy + hi * 0.36 * sa)
        dr.line((p1, p2), fill=(248, 198, 84, 255), width=int(hi * 0.068))
        # Side crystalline barbs
        for sign in (-1, 1):
            ba = ang + sign * 0.62
            bx0, by0 = cx + hi * 0.21 * ca, cy + hi * 0.21 * sa
            bx1, by1 = bx0 + hi * 0.11 * math.cos(ba), by0 + hi * 0.11 * math.sin(ba)
            dr.line(((bx0, by0), (bx1, by1)), fill=(94, 234, 212, 255), width=int(hi * 0.042))
        # Glowing pearl node at tip
        tr = hi * 0.052
        dr.ellipse((p2[0] - tr, p2[1] - tr, p2[0] + tr, p2[1] + tr), fill=(255, 240, 185, 255))

    # Warm magenta-coral inner nucleus + bright white-cyan heart
    rn = hi * 0.14
    dr.ellipse((cx - rn, cy - rn, cx + rn, cy + rn), fill=(244, 114, 182, 255))
    rc = hi * 0.075
    dr.ellipse((cx - rc, cy - rc, cx + rc, cy + rc), fill=(230, 252, 255, 255))

    small = img.resize((size, size), Image.LANCZOS)
    arr = np.array(small, dtype=np.float32) / 255.0
    # Premultiply RGB by alpha for clean NCA stability
    arr[..., :3] *= arr[..., 3:4]
    return arr


class GrowingNCA(nn.Module):
    def __init__(self, channels: int = 12, hidden: int = 48):
        super().__init__()
        self.channels = channels
        self.hidden = hidden
        self.fc1 = nn.Conv2d(channels * 3, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)
        # Zero-init final layer so initial behavior is smooth identity!
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

        # Fixed Sobel perception filters
        ident = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
        dx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
        dy = dx.T
        kernel = torch.stack([ident, dx, dy], dim=0)  # (3, 3, 3)
        # Repeat across each channel cleanly for grouped conv
        self.register_buffer("perc_kernel", kernel.repeat(channels, 1, 1).unsqueeze(1))

    def alive_mask(self, x: torch.Tensor) -> torch.Tensor:
        return F.max_pool2d(x[:, 3:4, :, :], kernel_size=3, stride=1, padding=1) > 0.1

    def perceive(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.perc_kernel, padding=1, groups=self.channels)

    def forward(self, x: torch.Tensor, fire_rate: float = 0.5) -> torch.Tensor:
        pre_alive = self.alive_mask(x)
        y = self.perceive(x)
        dx = self.fc2(F.relu(self.fc1(y)))
        if fire_rate < 1.0:
            rand_mask = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) <= fire_rate).to(x.dtype)
            dx = dx * rand_mask
        x = x + dx
        post_alive = self.alive_mask(x)
        alive = (pre_alive & post_alive).to(x.dtype)
        return x * alive


def make_seed(batch: int, channels: int, size: int, device: torch.device) -> torch.Tensor:
    s = torch.zeros(batch, channels, size, size, device=device)
    s[:, 3:, size // 2, size // 2] = 1.0
    return s


def nca_to_rgb(tensor_chw: torch.Tensor) -> np.ndarray:
    arr = tensor_chw[:4].detach().cpu().numpy().transpose(1, 2, 0)
    rgb = np.clip(arr[..., :3], 0.0, 1.0)
    a = np.clip(arr[..., 3:4], 0.0, 1.0)
    bg = np.array([0.03, 0.045, 0.07], dtype=np.float32)
    comp = rgb + bg * (1.0 - a)
    return (np.clip(comp, 0.0, 1.0) * 255).astype(np.uint8)


def run_nca_experiment(device: torch.device):
    print("[genesis] === Exp 1: Training Growing NCA with Wound-Healing Pool ===", flush=True)
    t0 = time.time()
    torch.manual_seed(42)
    size, ch, hidden = 48, 12, 48
    target_np = make_bioluminescent_target(size)
    target = torch.from_numpy(target_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

    model = GrowingNCA(channels=ch, hidden=hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    steps_total = 3200
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[1800, 2600], gamma=0.35)

    pool_size = 256
    batch_size = 8
    pool = make_seed(pool_size, ch, size, device)
    losses = []

    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, size, device=device),
        torch.linspace(-1, 1, size, device=device),
        indexing="ij",
    )

    for step in range(steps_total):
        idxs = np.random.choice(pool_size, batch_size, replace=False)
        x = pool[idxs].clone()

        # Compute loss on batch slots so worst slot always resets to 1-pixel seed
        with torch.no_grad():
            slot_loss = F.mse_loss(x[:, :4], target.expand(batch_size, -1, -1, -1), reduction="none").mean(dim=(1, 2, 3))
            worst = int(torch.argmax(slot_loss).item())
            x[worst] = make_seed(1, ch, size, device)[0]

        # Damage augmentation: slice circular wounds out of 3 slots so it LEARNS regeneration!
        if step >= 150:
            for d_i in range(3):
                if d_i == worst:
                    continue
                cx = float(np.random.uniform(-0.45, 0.45))
                cy = float(np.random.uniform(-0.45, 0.45))
                rad = float(np.random.uniform(0.26, 0.50))
                mask = ((xx - cx) ** 2 + (yy - cy) ** 2) > (rad ** 2)
                x[d_i] = x[d_i] * mask.float()

        n_iter = int(np.random.randint(44, 68))
        for _ in range(n_iter):
            x = model(x, fire_rate=0.5)

        loss = F.mse_loss(x[:, :4], target.expand(batch_size, -1, -1, -1))
        opt.zero_grad()
        loss.backward()
        # Normalize gradients for rock-solid recurrent NCA convergence
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= (p.grad.norm() + 1e-8)
        opt.step()
        sched.step()

        # Overflow guard & write back into live pool
        pool[idxs] = x.detach().clamp(-4.0, 4.0)
        lv = float(loss.item())
        losses.append(lv)
        if step % 400 == 0 or step == steps_total - 1:
            print(f"  [NCA] step {step:4d}/{steps_total} loss={lv:.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    # Run clean regeneration proof filmstrip
    model.eval()
    with torch.no_grad():
        s = make_seed(1, ch, size, device)
        snaps = [("1. Seed (1 px)", nca_to_rgb(s[0]))]
        for k in range(1, 71):
            s = model(s, fire_rate=0.5)
            if k == 24:
                snaps.append(("2. Growing (t=24)", nca_to_rgb(s[0])))
            elif k == 70:
                snaps.append(("3. Mature (t=70)", nca_to_rgb(s[0])))
        mature_mse = float(F.mse_loss(s[:, :4], target).item())

        # Virtual scalpel: slice right half cleanly off!
        slice_mask = torch.ones(size, size, device=device)
        slice_mask[:, int(size * 0.52):] = 0.0
        s = s * slice_mask
        snaps.append(("4. Sliced! (48% cut)", nca_to_rgb(s[0])))
        cut_mse = float(F.mse_loss(s[:, :4], target).item())

        for k in range(1, 81):
            s = model(s, fire_rate=0.5)
            if k == 24:
                snaps.append(("5. Healing (+24)", nca_to_rgb(s[0])))
            elif k == 80:
                snaps.append(("6. Regenerated (+80)", nca_to_rgb(s[0])))
        healed_mse = float(F.mse_loss(s[:, :4], target).item())

    # Save visual proof chart
    fig = plt.figure(figsize=(16, 9), facecolor="#07090e")
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.25, 0.9], hspace=0.28, wspace=0.10)
    for i, (lbl, im) in enumerate(snaps):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(im, interpolation="nearest")
        ax.set_title(lbl, color="#ece7dc", fontsize=10.5, pad=6)
        ax.axis("off")

    ax_t = fig.add_subplot(gs[1, 0:1])
    ax_t.imshow(nca_to_rgb(target[0]), interpolation="nearest")
    ax_t.set_title("Target Organism", color="#5eead4", fontsize=10.5)
    ax_t.axis("off")

    ax_l = fig.add_subplot(gs[1, 1:6], facecolor="#0f131c")
    ax_l.semilogy(losses, color="#d4a962", linewidth=1.2, alpha=0.85)
    ax_l.set_title(f"Training Loss (Mature MSE={mature_mse:.5f} | Cut MSE={cut_mse:.5f} -> Healed MSE={healed_mse:.5f})", color="#ece7dc", fontsize=11)
    ax_l.set_xlabel("Adam Step", color="#9aa4b2")
    ax_l.set_ylabel("RGBA MSE (log)", color="#9aa4b2")
    ax_l.tick_params(colors="#9aa4b2")
    for spn in ax_l.spines.values():
        spn.set_color("#2a3242")
    ax_l.grid(color="#1d2432", alpha=0.8)

    fig.suptitle("PROJECT GENESIS — Self-Regenerating Growing Neural Cellular Automaton (PyTorch CUDA)", color="#d4a962", fontsize=15, fontweight="bold", y=0.97)
    proof_png = OUT_DIR / "nca_regeneration_proof.png"
    fig.savefig(proof_png, dpi=150, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)

    # Export compact browser-ready weights JSON
    def r4(t: torch.Tensor):
        return [[round(float(v), 4) for v in row] for row in t.detach().cpu().numpy()]

    def r4_1d(t: torch.Tensor):
        return [round(float(v), 4) for v in t.detach().cpu().numpy()]

    w_json = {
        "architecture": "GrowingNCA-12ch-48h",
        "grid_size": size,
        "channels": ch,
        "hidden": hidden,
        "fire_rate": 0.5,
        "mature_mse": round(mature_mse, 6),
        "cut_mse": round(cut_mse, 6),
        "healed_mse": round(healed_mse, 6),
        "w1": r4(model.fc1.weight.squeeze(-1).squeeze(-1)),
        "b1": r4_1d(model.fc1.bias),
        "w2": r4(model.fc2.weight.squeeze(-1).squeeze(-1)),
        "b2": r4_1d(model.fc2.bias),
        "target_rgba_u8": (np.clip(target_np, 0, 1) * 255).astype(np.uint8).tolist(),
    }
    w_path = OUT_DIR / "nca_trained_weights.json"
    w_path.write_text(json.dumps(w_json), encoding="utf-8")
    dt = time.time() - t0
    print(f"[genesis] Exp 1 DONE in {dt:.1f}s | mature={mature_mse:.5f} cut={cut_mse:.5f} healed={healed_mse:.5f} | weights={w_path.stat().st_size:,} B", flush=True)
    return {"elapsed_s": round(dt, 2), "mature_mse": round(mature_mse, 6), "cut_mse": round(cut_mse, 6), "healed_mse": round(healed_mse, 6), "weights_bytes": w_path.stat().st_size}


# ==============================================================================
# EXPERIMENT 2: Batched GPU Continuous Lenia Discovery + 4D Spacetime Fossil
# ==============================================================================
def build_lenia_kernels_batch(genomes: list[dict], size: int, device: torch.device) -> torch.Tensor:
    """Builds batched 2D FFT kernels [B, H, W//2+1] for multi-ring continuous Lenia."""
    coords = torch.arange(size, device=device, dtype=torch.float32)
    coords = torch.where(coords > size // 2, coords - size, coords)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)

    kernels = []
    for g in genomes:
        R = float(g["R"])
        betas = g["beta"]
        r_norm = rr / R
        B = len(betas)
        br = r_norm * B
        k = torch.zeros_like(rr)
        for bi, bv in enumerate(betas):
            mask = (br >= bi) & (br < bi + 1)
            local = br - bi
            shell = bv * torch.exp(-((local - 0.5) ** 2) / (2.0 * 0.15 ** 2))
            k = torch.where(mask, shell, k)
        k = k / (k.sum() + 1e-8)
        kernels.append(torch.fft.rfft2(k))
    return torch.stack(kernels, dim=0)


def step_lenia_batch(A: torch.Tensor, fK: torch.Tensor, mus: torch.Tensor, sigmas: torch.Tensor, dt: float = 0.1):
    U = torch.fft.irfft2(torch.fft.rfft2(A) * fK, s=A.shape[-2:])
    G = 2.0 * torch.exp(-((U - mus) ** 2) / (2.0 * sigmas * sigmas)) - 1.0
    return (A + dt * G).clamp(0.0, 1.0)


def make_lenia_init_blob(size: int, device: torch.device, batch: int, seed: int = 101) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    blobs = np.zeros((batch, size, size), dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    cx, cy = size * 0.5, size * 0.5
    for i in range(batch):
        r1 = rng.uniform(5.0, 10.5)
        r2 = rng.uniform(2.5, 6.0)
        ang = rng.uniform(0, 2 * math.pi)
        ring = np.exp(-((np.hypot(xx - cx, yy - cy) - r1) ** 2) / (2 * rng.uniform(1.8, 3.6) ** 2))
        lobe = np.exp(-((xx - (cx + r1 * 0.65 * math.cos(ang))) ** 2 + (yy - (cy + r1 * 0.65 * math.sin(ang))) ** 2) / (2 * r2 ** 2))
        blobs[i] = np.clip(0.82 * ring + 0.65 * lobe, 0.0, 1.0)
    return torch.from_numpy(blobs).to(device)


def run_lenia_discovery(device: torch.device):
    print("[genesis] === Exp 2: Batched GPU Continuous Lenia Discovery (256 worlds x 10 gens) ===", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(2026)
    size = 64
    pop_n = 256
    gens = 8

    # Seed initial population around fertile Lenia neighborhoods (including Orbium!)
    orbium = {"name": "Orbium-Seed", "R": 13.0, "mu": 0.15, "sigma": 0.017, "dt": 0.1, "beta": [1.0]}
    pop = [dict(orbium)]
    for i in range(1, pop_n):
        nb = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20]))
        betas = [round(float(rng.uniform(0.25, 1.0)), 3) for _ in range(nb)]
        betas[0] = 1.0
        pop.append({
            "name": f"Lenia-{i}",
            "R": round(float(rng.uniform(9.5, 17.5)), 2),
            "mu": round(float(rng.uniform(0.11, 0.30)), 4),
            "sigma": round(float(rng.uniform(0.014, 0.055)), 4),
            "dt": 0.1,
            "beta": betas,
        })

    def score_population(genomes: list[dict], seed_i: int):
        fK = build_lenia_kernels_batch(genomes, size, device)
        mus = torch.tensor([g["mu"] for g in genomes], device=device).view(-1, 1, 1)
        sigs = torch.tensor([g["sigma"] for g in genomes], device=device).view(-1, 1, 1)
        A = make_lenia_init_blob(size, device, len(genomes), seed=seed_i)
        # Track center-of-mass early vs late for motility
        yy, xx = torch.meshgrid(torch.arange(size, device=device, dtype=torch.float32), torch.arange(size, device=device, dtype=torch.float32), indexing="ij")
        com0 = None
        for step in range(140):
            A = step_lenia_batch(A, fK, mus, sigs, dt=0.1)
            if step == 40:
                m = A.sum(dim=(1, 2)) + 1e-6
                com0 = ((A * xx).sum(dim=(1, 2)) / m, (A * yy).sum(dim=(1, 2)) / m)
        mass = A.mean(dim=(1, 2))
        m_end = A.sum(dim=(1, 2)) + 1e-6
        cx_end = (A * xx).sum(dim=(1, 2)) / m_end
        cy_end = (A * yy).sum(dim=(1, 2)) / m_end
        dx = torch.abs(cx_end - com0[0]); dx = torch.minimum(dx, size - dx)
        dy = torch.abs(cy_end - com0[1]); dy = torch.minimum(dy, size - dy)
        speed = torch.sqrt(dx * dx + dy * dy)
        gy, gx = torch.gradient(A, dim=(1, 2))
        complexity = torch.sqrt(gx * gx + gy * gy + 1e-8).mean(dim=(1, 2))

        # Score rewards homeostasis (neither extinct nor flooded!), crisp structure, and motility!
        alive = (mass > 0.025) & (mass < 0.42)
        homeo = torch.exp(-((mass - 0.14) / 0.10) ** 2)
        score = alive.float() * (1.2 * homeo + 2.8 * complexity + 0.06 * speed.clamp(max=20.0))
        return score.cpu().numpy(), mass.cpu().numpy(), speed.cpu().numpy(), A.detach().cpu().numpy()

    best_archive = []
    for gen_i in range(gens):
        scores, masses, speeds, final_As = score_population(pop, seed_i=100 + gen_i)
        order = np.argsort(-scores)
        elite_n = 36
        print(f"  [Lenia] gen {gen_i+1}/{gens} top_score={scores[order[0]]:.3f} alive={int((scores>0.1).sum())}/{pop_n} best_R={pop[order[0]]['R']} mu={pop[order[0]]['mu']}", flush=True)

        if gen_i == gens - 1:
            # Select 8 diverse surviving species
            picked = []
            for idx in order:
                if scores[idx] <= 0.15:
                    continue
                g = pop[idx]
                if all(abs(g["mu"] - p["mu"]) + abs(g["R"] - p["R"]) * 0.02 > 0.032 for p in picked):
                    entry = dict(g)
                    entry["name"] = f"Genesis-{len(picked)+1}"
                    entry["score"] = round(float(scores[idx]), 4)
                    entry["mass"] = round(float(masses[idx]), 4)
                    entry["speed"] = round(float(speeds[idx]), 3)
                    picked.append(entry)
                    best_archive.append((entry, final_As[idx]))
                if len(picked) >= 8:
                    break
            break

        elites = [pop[i] for i in order[:elite_n]]
        next_pop = list(elites)
        while len(next_pop) < pop_n:
            p = elites[int(rng.integers(0, elite_n))]
            betas = [round(float(np.clip(b + rng.normal(0, 0.12), 0.1, 1.0)), 3) for b in p["beta"]]
            if rng.random() < 0.15 and len(betas) < 3:
                betas.append(round(float(rng.uniform(0.2, 0.9)), 3))
            next_pop.append({
                "name": f"Lenia-g{gen_i+1}",
                "R": round(float(np.clip(p["R"] + rng.normal(0, 0.8), 8.5, 19.0)), 2),
                "mu": round(float(np.clip(p["mu"] + rng.normal(0, 0.012), 0.09, 0.34)), 4),
                "sigma": round(float(np.clip(p["sigma"] + rng.normal(0, 0.004), 0.012, 0.065)), 4),
                "dt": 0.1,
                "beta": betas,
            })
        pop = next_pop

    if not best_archive:
        best_archive.append((dict(orbium, score=1.0, mass=0.1, speed=1.0), np.zeros((size, size), dtype=np.float32)))

    # Save 4K Museum Taxonomy Atlas
    palettes = [
        (94, 234, 212), (246, 200, 102), (244, 114, 182), (125, 211, 252),
        (167, 139, 250), (110, 231, 183), (251, 146, 60), (253, 224, 71),
    ]
    atlas = Image.new("RGB", (3840, 2160), (6, 9, 14))
    dr = ImageDraw.Draw(atlas)
    f_t = load_font(54, bold=True)
    f_s = load_font(28, bold=False)
    f_c = load_font(24, bold=True)
    dr.text((92, 54), "PROJECT GENESIS  |  EVOLVED CONTINUOUS LENIA TAXONOMY ATLAS (4K)", fill=(212, 169, 98), font=f_t)
    dr.text((92, 122), f"256 parallel 2D-FFT GPU worlds x {gens} evolutionary generations  •  Multi-ring continuous cellular life", fill=(154, 166, 186), font=f_s)

    for idx, (entry, arr) in enumerate(best_archive[:8]):
        col = idx % 4
        row = idx // 4
        tw, th = 820, 820
        tx = 140 + col * (tw + 90)
        ty = 230 + row * (th + 110)
        rgb = np.zeros((size, size, 3), dtype=np.uint8)
        tint = np.array(palettes[idx % len(palettes)], dtype=np.float32)
        v = np.clip(arr, 0, 1) ** 0.72
        for c in range(3):
            rgb[..., c] = np.clip(8 + v * tint[c] + (v ** 3) * 80, 0, 255).astype(np.uint8)
        tile = Image.fromarray(rgb).resize((tw, th - 80), Image.BICUBIC)
        dr.rounded_rectangle((tx, ty, tx + tw, ty + th), radius=18, fill=(12, 16, 24), outline=(45, 56, 76), width=2)
        atlas.paste(tile, (tx, ty))
        dr.text((tx + 20, ty + th - 66), f"{entry['name']}  |  R={entry['R']}  mu={entry['mu']}  sig={entry['sigma']}  beta={entry['beta']}", fill=palettes[idx % len(palettes)], font=f_c)
        dr.text((tx + 20, ty + th - 36), f"Fitness={entry['score']:.3f}   Biomass={entry['mass']:.3f}   Speed={entry['speed']:.2f}", fill=(170, 180, 198), font=f_c)

    atlas_path = OUT_DIR / "lenia_species_atlas_4k.png"
    atlas.save(atlas_path)

    # Record 64x64x72 3D Spacetime Fossil Volume of our #1 Champion Organism!
    champ = best_archive[0][0]
    fK_c = build_lenia_kernels_batch([champ], size, device)
    mu_c = torch.tensor([champ["mu"]], device=device).view(1, 1, 1)
    sig_c = torch.tensor([champ["sigma"]], device=device).view(1, 1, 1)
    A_c = make_lenia_init_blob(size, device, 1, seed=777)
    # Warm-up 45 steps so organism stabilizes cleanly
    for _ in range(45):
        A_c = step_lenia_batch(A_c, fK_c, mu_c, sig_c, dt=0.1)
    slices = []
    for _ in range(72):
        for _ in range(2):
            A_c = step_lenia_batch(A_c, fK_c, mu_c, sig_c, dt=0.1)
        slices.append(A_c[0].detach().cpu().numpy().astype(np.float32))
    vol = np.stack(slices, axis=0)  # (72, 64, 64)
    vol_path = OUT_DIR / "champion_spacetime_vol.npy"
    np.save(vol_path, vol)

    sp_json = OUT_DIR / "evolved_lenia_species.json"
    sp_json.write_text(json.dumps([e for e, _ in best_archive], indent=2), encoding="utf-8")

    dt = time.time() - t0
    print(f"[genesis] Exp 2 DONE in {dt:.1f}s | species={len(best_archive)} | vol={vol.shape} max={vol.max():.3f}", flush=True)
    return {"elapsed_s": round(dt, 2), "species_count": len(best_archive), "champion": champ}


# ==============================================================================
# EXPERIMENT 3: 4K UHD 30fps 18s "GENESIS REEF" Multi-Species Ecosystem Film
# ==============================================================================
def synthesize_reef_score(out_wav: Path, duration: float = 18.0, sr: int = 48_000):
    n_s = int(duration * sr)
    t = np.arange(n_s, dtype=np.float64) / sr
    # Deep abyssal Just-Intonation C-Lydian harmonic swells
    chords = [
        (0.0, 6.8, [65.41, 130.81, 196.22, 246.94]),
        (6.0, 12.8, [82.41, 164.81, 246.94, 329.63]),
        (12.0, 18.0, [65.41, 130.81, 196.22, 293.66, 392.44]),
    ]
    ml = np.zeros(n_s); mr = np.zeros(n_s)
    for t0, t1, fs in chords:
        env = np.clip((t - t0) / 1.4, 0, 1) * np.clip((t1 - t) / 1.6, 0, 1)
        env = env * env * (3 - 2 * env)
        for j, f in enumerate(fs):
            mod = 1.0 + 0.0014 * np.sin(2 * np.pi * (0.18 + 0.05 * j) * t)
            ml += (np.sin(2 * np.pi * f * 0.999 * t * mod) + 0.18 * np.sin(4 * np.pi * f * t)) * env / len(fs)
            mr += (np.sin(2 * np.pi * f * 1.001 * t * mod) + 0.18 * np.sin(4 * np.pi * f * t + 0.4)) * env / len(fs)
    sos = sig.butter(3, 1450.0, btype="low", fs=sr, output="sos")
    ml = sig.sosfilt(sos, ml); mr = sig.sosfilt(sos, mr)
    for ds, g in ((0.19, 0.24), (0.37, 0.15)):
        d = int(ds * sr)
        ml[d:] += mr[:-d] * g; mr[d:] += ml[:-d] * g
    fi, fo = int(0.8 * sr), int(1.6 * sr)
    ge = np.ones(n_s); ge[:fi] = np.linspace(0, 1, fi); ge[-fo:] = np.linspace(1, 0, fo)
    ml *= ge; mr *= ge
    pk = max(float(np.max(np.abs(ml))), float(np.max(np.abs(mr))), 1e-6)
    tgt = 10.0 ** (-1.5 / 20.0)
    inter = np.empty(n_s * 2, dtype=np.int16)
    inter[0::2] = (np.clip(ml / pk * tgt, -1, 1) * 32767).astype(np.int16)
    inter[1::2] = (np.clip(mr / pk * tgt, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2); wf.setsampwidth(2); wf.setframerate(sr); wf.writeframes(inter.tobytes())


def render_genesis_reef_4k(device: torch.device):
    print("[genesis] === Exp 3: Streaming 4K UHD 30fps 18s GENESIS REEF Ecosystem Film ===", flush=True)
    t0 = time.time()
    wav_path = OUT_DIR / "genesis_reef_score.wav"
    synthesize_reef_score(wav_path)

    # 3-channel coupled multi-species Lenia on 512x512 CUDA grid!
    N = 512
    coords = torch.arange(N, device=device, dtype=torch.float32)
    coords = torch.where(coords > N // 2, coords - N, coords)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(xx * xx + yy * yy)

    def make_k(R: float, peak: float = 0.5, width: float = 0.16):
        k = torch.exp(-((rr / R - peak) ** 2) / (2 * width * width)) * (rr < R * 1.15).float()
        return torch.fft.rfft2(k / (k.sum() + 1e-8))

    fK = torch.stack([make_k(18.0, 0.50, 0.16), make_k(26.0, 0.45, 0.18), make_k(13.0, 0.55, 0.15)], dim=0)

    # Seed 28 bioluminescent colonies across the abyssal reef
    rng = np.random.default_rng(2026)
    A = torch.zeros(3, N, N, device=device)
    g_y, g_x = torch.meshgrid(torch.arange(N, device=device, dtype=torch.float32), torch.arange(N, device=device, dtype=torch.float32), indexing="ij")
    for s_i in range(28):
        ch = s_i % 3
        cx = float(rng.uniform(40, N - 40))
        cy = float(rng.uniform(40, N - 40))
        rad = float(rng.uniform(11, 24))
        d = torch.sqrt((g_x - cx) ** 2 + (g_y - cy) ** 2)
        blob = torch.exp(-((d - rad * 0.6) ** 2) / (2 * 6.5 ** 2))
        A[ch] = torch.maximum(A[ch], blob * float(rng.uniform(0.65, 1.0)))

    # 3x3 cross-species interaction parameters (symbiosis + wave competition)
    W_mix = torch.tensor([
        [0.88, 0.20, -0.10],
        [-0.12, 0.86, 0.24],
        [0.24, -0.08, 0.84],
    ], device=device)
    mus = torch.tensor([0.16, 0.18, 0.15], device=device).view(3, 1, 1)
    sigs = torch.tensor([0.042, 0.048, 0.036], device=device).view(3, 1, 1)

    W, H, FPS, TOTAL = 3840, 2160, 30, 540
    out_mp4 = OUT_DIR / "genesis_reef_4k.mp4"
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(out_mp4),
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    # Color LUT tensors for bioluminescent cyan, warm gold, and coral-magenta
    c0 = torch.tensor([48.0, 224.0, 238.0], device=device).view(1, 1, 3)
    c1 = torch.tensor([248.0, 198.0, 96.0], device=device).view(1, 1, 3)
    c2 = torch.tensor([244.0, 102.0, 178.0], device=device).view(1, 1, 3)

    f_lg = load_font(54, bold=True)
    f_sm = load_font(28, bold=False)
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.text((86, 68), "PROJECT GENESIS  —  MULTI-SPECIES LENIA REEF", fill=(212, 169, 98, 225), font=f_lg)
    od.text((86, 134), "512x512 3-species coupled 2D-FFT ecosystem  •  3840x2160 30fps  •  CUDA", fill=(200, 212, 228, 190), font=f_sm)
    ov_np = np.array(overlay, dtype=np.uint8)
    ov_a = (ov_np[..., 3:4].astype(np.float32) / 255.0)
    ov_rgb = ov_np[..., :3].astype(np.float32)

    qa_picks = {45, 135, 225, 315, 420, 520}
    qa_tiles = []

    for f in range(1, TOTAL + 1):
        for _ in range(3):
            U_raw = torch.fft.irfft2(torch.fft.rfft2(A) * fK, s=(N, N))
            U = torch.einsum("ij,jhw->ihw", W_mix, U_raw).clamp(0.0, 1.0)
            G = 2.0 * torch.exp(-((U - mus) ** 2) / (2.0 * sigs * sigs)) - 1.0
            A = (A + 0.12 * G).clamp(0.0, 1.0)

        # Bioluminescent compositing on GPU -> crisp 4K frame
        s0 = (A[0].unsqueeze(-1) ** 0.78) * c0
        s1 = (A[1].unsqueeze(-1) ** 0.78) * c1
        s2 = (A[2].unsqueeze(-1) ** 0.78) * c2
        rgb = (4.0 + s0 + s1 + s2).clamp(0.0, 255.0).byte()
        # Crop cleanly to 16:9 ratio (512x288) and upscale smoothly to 3840x2160
        crop = rgb[112:400, :, :].permute(2, 0, 1).unsqueeze(0).float()
        up = F.interpolate(crop, size=(H, W), mode="bilinear", align_corners=False).squeeze(0).permute(1, 2, 0)
        frame = up.cpu().numpy()
        frame = np.clip(frame * (1.0 - ov_a) + ov_rgb * ov_a, 0, 255).astype(np.uint8)

        if f in qa_picks:
            qa_tiles.append((f, Image.fromarray(frame).resize((640, 360), Image.BILINEAR)))

        assert ff.stdin is not None
        ff.stdin.write(frame.tobytes())
        if f % 90 == 0 or f == 1:
            print(f"  [Reef 4K] frame {f:3d}/{TOTAL} mass={float(A.mean().item()):.3f} elapsed={time.time()-t0:.1f}s", flush=True)

    assert ff.stdin is not None
    ff.stdin.close()
    err = ff.stderr.read().decode("utf-8", errors="ignore") if ff.stderr else ""
    rc = ff.wait(timeout=300)
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed rc={rc}: {err[-400:]}")

    sheet = Image.new("RGB", (640 * 3, 360 * 2), (6, 8, 12))
    sd = ImageDraw.Draw(sheet)
    fl = load_font(22, bold=True)
    for idx, (fn, tile) in enumerate(qa_tiles):
        tx, ty = (idx % 3) * 640, (idx // 3) * 360
        sheet.paste(tile, (tx, ty))
        sd.text((tx + 540, ty + 14), f"F{fn:03d}", fill=(212, 169, 98), font=fl)
    sheet.save(OUT_DIR / "genesis_reef_contact_sheet.png")
    dt = time.time() - t0
    print(f"[genesis] Exp 3 DONE in {dt:.1f}s | mp4={out_mp4.stat().st_size:,} B", flush=True)
    return {"elapsed_s": round(dt, 2), "resolution": "3840x2160", "frames": TOTAL, "mp4_bytes": out_mp4.stat().st_size}


def main():
    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if torch.cuda.is_available() else 0.0
    print(f"[genesis] Device={name} VRAM={vram_gb:.1f} GB", flush=True)

    r1 = run_nca_experiment(dev)
    r2 = run_lenia_discovery(dev)
    r3 = render_genesis_reef_4k(dev)
    summary = {
        "gpu_name": name,
        "vram_gb": round(vram_gb, 2),
        "total_elapsed_s": round(time.time() - t_all, 2),
        "exp1_nca": r1,
        "exp2_lenia_discovery": r2,
        "exp3_genesis_reef_4k": r3,
        "files": {p.name: p.stat().st_size for p in sorted(OUT_DIR.iterdir()) if p.is_file()},
    }
    (OUT_DIR / "genesis_colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("GENESIS_COLAB_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
