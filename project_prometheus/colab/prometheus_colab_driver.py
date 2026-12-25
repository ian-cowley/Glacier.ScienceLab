#!/usr/bin/env python3
"""Persistent-GPU Colab driver for PROJECT PROMETHEUS (runs on user@linux-host).

Holds ONE winning GPU across BOTH Stage 1 (FNO2d + 4K Turbulence) and Stage 2 (4-Species NCA Zoo),
archives permanently to ./vault/prometheus/, and ALWAYS calls `colab stop` in finally:!
"""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

COLAB_BIN = os.environ.get("COLAB_BIN", "colab")
VAULT_DIR = Path("./vault/prometheus")
SCRIPTS_DIR = VAULT_DIR / "scripts"
S1_DIR = VAULT_DIR / "stage1"
S2_DIR = VAULT_DIR / "stage2"
GPU_PRIORITY = {"A100": 0, "L4": 1, "G4": 2, "T4": 3}

S1_FILES = [
    "prometheus_fno2d.pt",
    "fno_eval_data.npz",
    "prometheus_turbulence_4k.mp4",
    "prometheus_turbulence_contact_sheet.png",
    "vortex_relief_240.npz",
    "stage1_fno_summary.json",
]
S2_FILES = [
    "nca_zoo_weights.json",
    "nca_zoo_regeneration_4k.png",
    "stage2_nca_summary.json",
]


def _base(cfg: Optional[Path]) -> List[str]:
    cmd = [COLAB_BIN]
    if cfg is not None:
        cmd.extend(["--config", str(cfg)])
    return cmd


def run_cmd(cmd: List[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def try_gpu(prefix: str, gpu: str, scratch: Path) -> Tuple[str, Optional[str], Path, str]:
    gu = gpu.upper()
    sess = f"{prefix}-{gu.lower()}"
    cfg = scratch / f"cfg_{gu.lower()}.json"
    cfg.unlink(missing_ok=True)
    cmd = _base(cfg) + ["new", "-s", sess, "--gpu", gu]
    if gu in ("T4", "A100"):
        cmd.append("--high-mem")
    try:
        res = run_cmd(cmd, timeout=180)
        if res.returncode == 0:
            return gu, sess, cfg, "ok"
        msg = (res.stderr or res.stdout or "").strip().replace("\n", " ")[:220]
        return gu, None, cfg, f"rc={res.returncode}: {msg}"
    except Exception as exc:
        return gu, None, cfg, f"exc: {exc}"


def acquire_gpu(prefix: str, gpus: List[str], max_rounds: int = 12, retry_sec: int = 20) -> Tuple[str, str, Path]:
    scratch = VAULT_DIR / "cfg_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    for r in range(1, max_rounds + 1):
        print(f"[prom-driver] Round {r}/{max_rounds} racing GPUs: {gpus}...", flush=True)
        winners = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futs = [pool.submit(try_gpu, prefix, g, scratch) for g in gpus]
            for fut in concurrent.futures.as_completed(futs):
                gu, sess, cfg, info = fut.result()
                if sess is not None:
                    winners.append((GPU_PRIORITY.get(gu, 99), gu, sess, cfg))
                else:
                    print(f"[prom-driver]   {gu}: {info}", flush=True)
        if winners:
            winners.sort(key=lambda t: t[0])
            _, wg, ws, wc = winners[0]
            print(f"[prom-driver] WINNER: {wg} ({ws})", flush=True)
            for _, dg, ds, dc in winners[1:]:
                print(f"[prom-driver] Stopping duplicate {dg} ({ds})...", flush=True)
                run_cmd(_base(dc) + ["stop", "-s", ds], timeout=45)
            return wg, ws, wc
        if r < max_rounds:
            print(f"[prom-driver] All busy; waiting {retry_sec}s...", flush=True)
            time.sleep(retry_sec)
    raise RuntimeError(f"Could not allocate any GPU in {gpus} after {max_rounds} rounds.")


def run_stage(cfg: Path, sess: str, script: Path, remote_dir: str, files: List[str], dest_dir: Path, timeout_s: int):
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[prom-driver] Uploading {script.name}...", flush=True)
    up = run_cmd(_base(cfg) + ["upload", "-s", sess, str(script), f"/content/{script.name}"], timeout=120)
    if up.returncode != 0:
        raise RuntimeError(f"Upload failed: {up.stdout}\n{up.stderr}")
    print(f"[prom-driver] Executing {script.name} (timeout={timeout_s}s)...", flush=True)
    proc = subprocess.Popen(
        _base(cfg) + ["exec", "-s", sess, "--file", str(script), "--timeout", str(timeout_s)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    rc = proc.wait(timeout=timeout_s + 120)
    if rc != 0:
        raise RuntimeError(f"{script.name} failed rc={rc}")
    for fn in files:
        loc = dest_dir / fn
        print(f"[prom-driver] Downloading {fn} -> {loc}...", flush=True)
        dl = run_cmd(_base(cfg) + ["download", "-s", sess, f"{remote_dir}/{fn}", str(loc)], timeout=600)
        if dl.returncode != 0 or not loc.exists() or loc.stat().st_size == 0:
            raise RuntimeError(f"Download failed for {fn}: rc={dl.returncode} {dl.stderr}")
        print(f"[prom-driver]   OK {fn} ({loc.stat().st_size:,} B)", flush=True)


def main() -> int:
    S1_DIR.mkdir(parents=True, exist_ok=True)
    S2_DIR.mkdir(parents=True, exist_ok=True)
    prefix = f"prom-{int(time.time()) % 100000}"
    wg, ws, wc = acquire_gpu(prefix, ["A100", "L4", "G4", "T4"], max_rounds=12, retry_sec=20)
    try:
        run_stage(wc, ws, SCRIPTS_DIR / "prometheus_fno_worker.py", "/content/prometheus_stage1", S1_FILES, S1_DIR, 1500)
        run_stage(wc, ws, SCRIPTS_DIR / "prometheus_nca_zoo_worker.py", "/content/prometheus_stage2", S2_FILES, S2_DIR, 1500)
        print(f"[prom-driver] BOTH STAGES COMPLETE on {wg}!", flush=True)
        return 0
    finally:
        print(f"[prom-driver] Releasing Colab VM {ws}...", flush=True)
        st = run_cmd(_base(wc) + ["stop", "-s", ws], timeout=60)
        print(f"[prom-driver] stop rc={st.returncode}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
