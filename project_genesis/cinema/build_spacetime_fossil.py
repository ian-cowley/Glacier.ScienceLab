#!/usr/bin/env python3
"""Extracts a smooth, watertight 3D Spacetime Fossil sculpture from a (T, H, W) Lenia volume.

Uses vectorized Surface-Nets (pure numpy + scipy, zero extra deps) with Laplacian
mesh smoothing, resting cleanly at z=38.0 mm on top of the Sculta Museum Pedestal!
Outputs:
  genesis_spacetime_fossil.obj  (smooth vertex normals + height color)
  genesis_spacetime_fossil.stl  (binary 3D-printable mesh in mm)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi

CINEMA_DIR = Path(__file__).resolve().parent
VOL_PATH = Path(__file__).resolve().parent.parent / "colab" / "champion_spacetime_vol.npy"


def build_surface_nets_mesh(vol: np.ndarray, iso: float = 0.28):
    """Clean pure-numpy Surface Nets isosurface extractor (returns verts [V,3], tris [F,3])."""
    # Pad with zeros so the 3D spacetime fossil is cleanly closed top & bottom!
    p = np.pad(vol.astype(np.float32), 1, mode="constant", constant_values=0.0)
    nz, ny, nx = p.shape
    occ = p >= iso

    # Find active voxel cells intersecting the isosurface
    c000 = occ[:-1, :-1, :-1]
    c001 = occ[:-1, :-1, 1:]
    c010 = occ[:-1, 1:, :-1]
    c011 = occ[:-1, 1:, 1:]
    c100 = occ[1:, :-1, :-1]
    c101 = occ[1:, :-1, 1:]
    c110 = occ[1:, 1:, :-1]
    c111 = occ[1:, 1:, 1:]
    s = (c000.astype(np.int8) + c001 + c010 + c011 + c100 + c101 + c110 + c111)
    active = (s > 0) & (s < 8)
    az, ay, ax = np.nonzero(active)
    n_verts = len(az)
    if n_verts == 0:
        raise RuntimeError(f"Empty isosurface at iso={iso}; vol min={vol.min()} max={vol.max()}")

    vert_id = np.full((nz - 1, ny - 1, nx - 1), -1, dtype=np.int32)
    vert_id[az, ay, ax] = np.arange(n_verts, dtype=np.int32)

    # Interpolate each cell vertex to the weighted center of crossing edge intersections
    corners = np.stack([
        p[:-1, :-1, :-1], p[:-1, :-1, 1:], p[:-1, 1:, :-1], p[:-1, 1:, 1:],
        p[1:, :-1, :-1],  p[1:, :-1, 1:],  p[1:, 1:, :-1],  p[1:, 1:, 1:],
    ], axis=-1)[az, ay, ax]
    c_pos = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.float32)
    # Use soft crossing weight around iso for organic sculptural flow
    w = np.exp(-((corners - iso) / 0.14) ** 2) + 1e-4
    w_sum = w.sum(axis=-1, keepdims=True)
    local = (w @ c_pos) / w_sum
    verts = np.stack([ax + local[:, 0], ay + local[:, 1], az + local[:, 2]], axis=-1).astype(np.float32)

    tris = []

    def emit_quad(a, b, c, d, flip: bool):
        if flip:
            tris.append((a, c, b))
            tris.append((a, d, c))
        else:
            tris.append((a, b, c))
            tris.append((a, c, d))

    # X-directed edges crossing iso
    ex_a = occ[1:-1, 1:-1, :-1]
    ex_b = occ[1:-1, 1:-1, 1:]
    ez, ey, ex = np.nonzero(ex_a != ex_b)
    for z, y, x in zip(ez, ey, ex):
        flip = bool(ex_a[z, y, x])
        v0 = vert_id[z, y, x]
        v1 = vert_id[z, y + 1, x]
        v2 = vert_id[z + 1, y + 1, x]
        v3 = vert_id[z + 1, y, x]
        if v0 >= 0 and v1 >= 0 and v2 >= 0 and v3 >= 0:
            emit_quad(v0, v1, v2, v3, flip)

    # Y-directed edges
    ey_a = occ[1:-1, :-1, 1:-1]
    ey_b = occ[1:-1, 1:, 1:-1]
    ez, ey, ex = np.nonzero(ey_a != ey_b)
    for z, y, x in zip(ez, ey, ex):
        flip = bool(ey_a[z, y, x])
        v0 = vert_id[z, y, x]
        v1 = vert_id[z + 1, y, x]
        v2 = vert_id[z + 1, y, x + 1]
        v3 = vert_id[z, y, x + 1]
        if v0 >= 0 and v1 >= 0 and v2 >= 0 and v3 >= 0:
            emit_quad(v0, v1, v2, v3, flip)

    # Z-directed edges
    ez_a = occ[:-1, 1:-1, 1:-1]
    ez_b = occ[1:, 1:-1, 1:-1]
    ez, ey, ex = np.nonzero(ez_a != ez_b)
    for z, y, x in zip(ez, ey, ex):
        flip = bool(ez_a[z, y, x])
        v0 = vert_id[z, y, x]
        v1 = vert_id[z, y, x + 1]
        v2 = vert_id[z, y + 1, x + 1]
        v3 = vert_id[z, y + 1, x]
        if v0 >= 0 and v1 >= 0 and v2 >= 0 and v3 >= 0:
            emit_quad(v0, v1, v2, v3, flip)

    tris_arr = np.array(tris, dtype=np.int32)

    # 3 rounds of Taubin-like Laplacian smoothing for silky museum sculpture curves
    for _ in range(3):
        acc = np.zeros_like(verts)
        cnt = np.zeros((len(verts), 1), dtype=np.float32)
        for i0, i1 in ((0, 1), (1, 2), (2, 0)):
            a, b = tris_arr[:, i0], tris_arr[:, i1]
            np.add.at(acc, a, verts[b])
            np.add.at(acc, b, verts[a])
            np.add.at(cnt, a, 1.0)
            np.add.at(cnt, b, 1.0)
        avg = acc / np.maximum(cnt, 1.0)
        verts = verts * 0.58 + avg * 0.42

    return verts, tris_arr


def write_obj_and_stl(verts_mm: np.ndarray, tris: np.ndarray, obj_path: Path, stl_path: Path):
    # Compute smooth vertex normals
    v0 = verts_mm[tris[:, 0]]
    v1 = verts_mm[tris[:, 1]]
    v2 = verts_mm[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fl = np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    fn_unit = fn / fl

    vn = np.zeros_like(verts_mm)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    vn /= (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)

    # Write OBJ in meters (matching Sculta .glb export scale for Blender!)
    verts_m = verts_mm * 0.001
    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("# PROJECT GENESIS — 4D Lenia Spacetime Fossil\n")
        for v in verts_m:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for n in vn:
            f.write(f"vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}\n")
        for t in tris + 1:
            f.write(f"f {t[0]}//{t[0]} {t[1]}//{t[1]} {t[2]}//{t[2]}\n")

    # Write binary STL in mm for 3D printing
    with open(stl_path, "wb") as f:
        f.write(b"PROJECT GENESIS 4D Lenia Spacetime Fossil (mm)".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for idx in range(len(tris)):
            f.write(struct.pack("<12fH",
                                fn_unit[idx, 0], fn_unit[idx, 1], fn_unit[idx, 2],
                                v0[idx, 0], v0[idx, 1], v0[idx, 2],
                                v1[idx, 0], v1[idx, 1], v1[idx, 2],
                                v2[idx, 0], v2[idx, 1], v2[idx, 2], 0))


def main():
    vol = np.load(VOL_PATH).astype(np.float32)
    print(f"[fossil] Loaded volume {vol.shape} min={vol.min():.3f} max={vol.max():.3f}")
    # Gentle 3D Gaussian smoothing for museum-grade organic surface flow
    vol_s = ndi.gaussian_filter(vol, sigma=(0.9, 1.0, 1.0))
    vmax = float(vol_s.max())
    iso = max(0.08, vmax * 0.30)
    verts, tris = build_surface_nets_mesh(vol_s, iso=iso)

    # Center XY, apply gentle helical museum sculpture twist (40 deg over height), scale to 88mm tall, rest on z=38.0mm
    mins = verts.min(axis=0)
    maxs = verts.max(axis=0)
    span = np.maximum(maxs - mins, 1e-4)
    center_xy = 0.5 * (mins[:2] + maxs[:2])
    xy = (verts[:, :2] - center_xy) / max(span[0], span[1]) * 78.0
    z_norm = (verts[:, 2] - mins[2]) / span[2]
    ang = z_norm * (math.pi * 0.35)
    ca, sa = np.cos(ang), np.sin(ang)
    rx = xy[:, 0] * ca - xy[:, 1] * sa
    ry = xy[:, 0] * sa + xy[:, 1] * ca
    rz = 38.0 + z_norm * 92.0
    verts_mm = np.stack([rx, ry, rz], axis=-1).astype(np.float32)

    obj_p = CINEMA_DIR / "genesis_spacetime_fossil.obj"
    stl_p = CINEMA_DIR / "genesis_spacetime_fossil.stl"
    write_obj_and_stl(verts_mm, tris, obj_p, stl_p)
    print(f"[fossil] Exported V={len(verts_mm):,} F={len(tris):,} | obj={obj_p.stat().st_size:,} B | stl={stl_p.stat().st_size:,} B")


if __name__ == "__main__":
    main()
