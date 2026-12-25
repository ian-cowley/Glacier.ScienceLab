#!/usr/bin/env python3
"""PROJECT PROMETHEUS — Stage 2 Worker (4-Species Ultra-Crisp Growing NCA Zoo on CUDA).

Upgrades to 16 channels / 96 hidden units (48 -> 96 -> 16) with 2,400 Adam steps + wound-healing pool!
Trains 4 iconic organisms on the warm Colab GPU:
  1. Monarch Butterfly
  2. Golden Nautilus
  3. Bioluminescent Jellyfish
  4. Glacier Crystal
Exports nca_zoo_weights.json, nca_zoo_regeneration_4k.png, and stage2_nca_summary.json.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

OUT_DIR = Path("/content/prometheus_stage2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def make_species_target(species: str, size: int = 48) -> np.ndarray:
    hi = size * 4
    img = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    dr = ImageDraw.Draw(img)
    cx, cy = hi / 2.0, hi / 2.0

    if species == "butterfly":
        # Upper & lower orange-amber wings with obsidian rim & glowing ivory spots
        for sx in (-1, 1):
            dr.ellipse((cx + sx * 6 - 38, cy - 58, cx + sx * 68 + 38, cy + 8), fill=(248, 152, 34, 255), outline=(28, 22, 18, 255), width=8)
            dr.ellipse((cx + sx * 4 - 28, cy - 6, cx + sx * 50 + 28, cy + 52), fill=(238, 118, 28, 255), outline=(28, 22, 18, 255), width=7)
            dr.ellipse((cx + sx * 48 - 10, cy - 34, cx + sx * 48 + 10, cy - 14), fill=(255, 244, 200, 255))
            dr.ellipse((cx + sx * 32 - 7, cy + 16, cx + sx * 32 + 7, cy + 30), fill=(255, 244, 200, 255))
        dr.ellipse((cx - 9, cy - 42, cx + 9, cy + 44), fill=(36, 30, 26, 255))
        dr.ellipse((cx - 10, cy - 52, cx + 10, cy - 32), fill=(52, 42, 34, 255))
        dr.line((cx - 4, cy - 48, cx - 22, cy - 72), fill=(240, 208, 128, 255), width=4)
        dr.line((cx + 4, cy - 48, cx + 22, cy - 72), fill=(240, 208, 128, 255), width=4)
    elif species == "nautilus":
        # Golden logarithmic Fibonacci spiral chambered shell
        pts = []
        for i in range(180):
            th = i * 0.085
            rad = 4.0 * math.exp(0.215 * th)
            if rad > hi * 0.40:
                break
            x = cx + rad * math.cos(th)
            y = cy + rad * math.sin(th)
            pts.append((x, y))
            r_dot = max(4.0, rad * 0.28)
            col = (int(215 + 38 * (rad / (hi * 0.4))), int(150 + 68 * (rad / (hi * 0.4))), int(62 + 65 * (rad / (hi * 0.4))), 255)
            dr.ellipse((x - r_dot, y - r_dot, x + r_dot, y + r_dot), fill=col)
            if i % 16 == 0:
                dr.line((cx, cy, x, y), fill=(92, 56, 24, 255), width=4)
        dr.line(pts, fill=(255, 240, 195, 255), width=5)
        dr.ellipse((cx - 12, cy - 12, cx + 12, cy + 12), fill=(255, 248, 224, 255))
    elif species == "jellyfish":
        # Translucent cyan bell + warm coral core + trailing tentacles
        dr.pieslice((cx - 56, cy - 66, cx + 56, cy + 32), start=180, end=360, fill=(48, 224, 238, 255))
        dr.ellipse((cx - 52, cy - 28, cx + 52, cy - 6), fill=(165, 246, 255, 255))
        dr.ellipse((cx - 24, cy - 48, cx + 24, cy - 14), fill=(244, 114, 182, 255))
        for k, ox in enumerate((-38, -19, 0, 19, 38)):
            pts = [(cx + ox + math.sin(t * 0.8 + k) * 9, cy - 14 + t * 14) for t in range(7)]
            col = (244, 114, 182, 255) if k % 2 else (94, 234, 212, 255)
            dr.line(pts, fill=col, width=7)
    else:
        # Crisp 6-fold Glacier icy-cyan & white snowflake crystal
        for k in range(6):
            ang = k * math.pi / 3.0 - math.pi / 2.0
            ca, sa = math.cos(ang), math.sin(ang)
            p2 = (cx + hi * 0.39 * ca, cy + hi * 0.39 * sa)
            dr.line((cx, cy, p2[0], p2[1]), fill=(125, 226, 255, 255), width=11)
            for frac, ln in ((0.45, 22), (0.72, 16)):
                bx, by = cx + hi * 0.39 * frac * ca, cy + hi * 0.39 * frac * sa
                for sgn in (-1, 1):
                    ba = ang + sgn * 0.92
                    dr.line((bx, by, bx + ln * math.cos(ba), by + ln * math.sin(ba)), fill=(232, 248, 255, 255), width=8)
        dr.polygon([(cx + 22 * math.cos(k * math.pi / 3), cy + 22 * math.sin(k * math.pi / 3)) for k in range(6)], fill=(255, 255, 255, 255))
        dr.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=(56, 189, 248, 255))

    small = img.resize((size, size), Image.LANCZOS)
    arr = np.array(small, dtype=np.float32) / 255.0
    arr[..., :3] *= arr[..., 3:4]
    return arr


class GrowingNCA16(nn.Module):
    def __init__(self, channels: int = 16, hidden: int = 96):
        super().__init__()
        self.channels = channels
        self.hidden = hidden
        self.fc1 = nn.Conv2d(channels * 3, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        ident = torch.tensor([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.float32)
        dx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32) / 8.0
        dy = dx.T
        kernel = torch.stack([ident, dx, dy], dim=0)
        self.register_buffer("perc_kernel", kernel.repeat(channels, 1, 1).unsqueeze(1))

    def alive_mask(self, x):
        return F.max_pool2d(x[:, 3:4], 3, 1, 1) > 0.1

    def forward(self, x, fire_rate: float = 0.5):
        pre = self.alive_mask(x)
        y = F.conv2d(x, self.perc_kernel, padding=1, groups=self.channels)
        dx = self.fc2(F.relu(self.fc1(y)))
        if fire_rate < 1.0:
            m = (torch.rand(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) <= fire_rate).to(x.dtype)
            dx = dx * m
        x = x + dx
        post = self.alive_mask(x)
        return x * (pre & post).to(x.dtype)


def nca_rgb(t_chw: torch.Tensor) -> np.ndarray:
    a = t_chw[:4].detach().cpu().numpy().transpose(1, 2, 0)
    rgb = np.clip(a[..., :3], 0, 1)
    al = np.clip(a[..., 3:4], 0, 1)
    bg = np.array([0.025, 0.036, 0.06], dtype=np.float32)
    return (np.clip(rgb + bg * (1 - al), 0, 1) * 255).astype(np.uint8)


def train_one_species(name: str, label: str, device: torch.device, steps_total: int = 2400):
    t0 = time.time()
    torch.manual_seed(hash(name) & 0xFFFF)
    size, ch, hid = 48, 16, 96
    t_np = make_species_target(name, size)
    target = torch.from_numpy(t_np.transpose(2, 0, 1)).unsqueeze(0).to(device)
    model = GrowingNCA16(ch, hid).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2.5e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[1400, 2000], gamma=0.32)

    pool_n, bs = 256, 8
    pool = torch.zeros(pool_n, ch, size, size, device=device)
    pool[:, 3:, size // 2, size // 2] = 1.0
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, size, device=device), torch.linspace(-1, 1, size, device=device), indexing="ij")

    for step in range(steps_total):
        idxs = np.random.choice(pool_n, bs, replace=False)
        x = pool[idxs].clone()
        with torch.no_grad():
            sl = F.mse_loss(x[:, :4], target.expand(bs, -1, -1, -1), reduction="none").mean(dim=(1, 2, 3))
            worst = int(torch.argmax(sl).item())
            x[worst].zero_()
            x[worst, 3:, size // 2, size // 2] = 1.0
        if step >= 150:
            for di in range(3):
                if di == worst:
                    continue
                cx = float(np.random.uniform(-0.45, 0.45))
                cy = float(np.random.uniform(-0.45, 0.45))
                rad = float(np.random.uniform(0.24, 0.48))
                x[di] = x[di] * (((xx - cx) ** 2 + (yy - cy) ** 2) > rad ** 2).float()
        for _ in range(int(np.random.randint(44, 66))):
            x = model(x, fire_rate=0.5)
        loss = F.mse_loss(x[:, :4], target.expand(bs, -1, -1, -1))
        opt.zero_grad(); loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                p.grad /= (p.grad.norm() + 1e-8)
        opt.step(); sched.step()
        pool[idxs] = x.detach().clamp(-4.0, 4.0)
        if step % 800 == 0 or step == steps_total - 1:
            print(f"  [Zoo:{name}] step {step:4d}/{steps_total} loss={float(loss):.5f} ({time.time()-t0:.1f}s)", flush=True)

    # Clean regeneration strip
    model.eval()
    with torch.no_grad():
        s = torch.zeros(1, ch, size, size, device=device)
        s[:, 3:, size // 2, size // 2] = 1.0
        snaps = [nca_rgb(s[0])]
        for k in range(1, 73):
            s = model(s, fire_rate=0.5)
            if k == 24: snaps.append(nca_rgb(s[0]))
            elif k == 72: snaps.append(nca_rgb(s[0]))
        mat_mse = float(F.mse_loss(s[:, :4], target).item())
        mask = torch.ones(size, size, device=device); mask[:, int(size * 0.52):] = 0.0
        s = s * mask
        snaps.append(nca_rgb(s[0]))
        cut_mse = float(F.mse_loss(s[:, :4], target).item())
        for k in range(1, 85):
            s = model(s, fire_rate=0.5)
            if k == 28: snaps.append(nca_rgb(s[0]))
            elif k == 84: snaps.append(nca_rgb(s[0]))
        heal_mse = float(F.mse_loss(s[:, :4], target).item())

    def r3(t): return [[round(float(v), 3) for v in row] for row in t.detach().cpu().numpy()]
    def r3_1d(t): return [round(float(v), 3) for v in t.detach().cpu().numpy()]

    entry = {
        "id": name, "label": label, "grid_size": size, "channels": ch, "hidden": hid,
        "mature_mse": round(mat_mse, 5), "cut_mse": round(cut_mse, 5), "healed_mse": round(heal_mse, 5),
        "w1": r3(model.fc1.weight.squeeze(-1).squeeze(-1)), "b1": r3_1d(model.fc1.bias),
        "w2": r3(model.fc2.weight.squeeze(-1).squeeze(-1)), "b2": r3_1d(model.fc2.bias),
        "target_rgba_u8": (np.clip(t_np, 0, 1) * 255).astype(np.uint8).tolist(),
    }
    return entry, snaps, nca_rgb(target[0]), round(time.time() - t0, 2)


def main():
    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    species_list = [
        ("butterfly", "Monarch Butterfly"),
        ("nautilus", "Golden Nautilus"),
        ("jellyfish", "Bioluminescent Jellyfish"),
        ("crystal", "Glacier Crystal"),
    ]
    zoo_entries = []
    summaries = []

    poster = Image.new("RGB", (3840, 2160), (6, 9, 14))
    dr = ImageDraw.Draw(poster)
    f_t = load_font(54, bold=True)
    f_s = load_font(28, bold=False)
    f_l = load_font(26, bold=True)
    dr.text((92, 52), "PROJECT PROMETHEUS  |  4-SPECIES SELF-REGENERATING NEURAL ZOO (4K)", fill=(217, 178, 111), font=f_t)
    dr.text((92, 118), "16-channel / 96-hidden Growing Neural Cellular Automata trained on CUDA with wound-healing pools", fill=(156, 168, 188), font=f_s)

    col_labels = ["Target", "1-px Seed", "Growing", "Mature", "Sliced 48%", "Healing", "Regenerated"]
    for ri, (sid, slabel) in enumerate(species_list):
        entry, snaps, tgt_rgb, dt = train_one_species(sid, slabel, dev, steps_total=2400)
        zoo_entries.append(entry)
        summaries.append({"id": sid, "label": slabel, "mature_mse": entry["mature_mse"], "cut_mse": entry["cut_mse"], "healed_mse": entry["healed_mse"], "elapsed_s": dt})

        ry = 225 + ri * 475
        dr.text((92, ry - 36), f"{slabel}   •   Mature MSE={entry['mature_mse']:.4f}   Cut={entry['cut_mse']:.4f}   Healed={entry['healed_mse']:.4f}", fill=(94, 234, 212), font=f_l)
        tiles = [tgt_rgb] + snaps
        for ci, tile_arr in enumerate(tiles):
            tx = 92 + ci * 524
            im = Image.fromarray(tile_arr).resize((400, 400), Image.NEAREST)
            poster.paste(im, (tx, ry + 6))
            dr.rectangle((tx - 2, ry + 4, tx + 401, ry + 407), outline=(42, 52, 72), width=2)
            if ri == 0:
                dr.text((tx + 120, ry + 414), col_labels[ci], fill=(217, 178, 111), font=f_s)

    poster_path = OUT_DIR / "nca_zoo_regeneration_4k.png"
    poster.save(poster_path)
    zoo_path = OUT_DIR / "nca_zoo_weights.json"
    zoo_path.write_text(json.dumps({"species": zoo_entries}), encoding="utf-8")
    summary = {"total_elapsed_s": round(time.time() - t_all, 2), "species": summaries, "weights_bytes": zoo_path.stat().st_size, "poster_bytes": poster_path.stat().st_size}
    (OUT_DIR / "stage2_nca_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("PROMETHEUS_STAGE2_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
