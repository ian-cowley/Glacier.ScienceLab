#!/usr/bin/env python3
"""Parallel-race Colab GPU driver for RESONANCE (runs on user@linux-host).

Mirrors scripts/colab_ds41_driver.py:
  - Races A100, L4, G4, T4 in parallel with isolated --config files.
  - Keeps highest-priority winner, stops lower-priority duplicates immediately.
  - Uploads & executes resonance_colab_worker.py, downloads all outputs.
  - ALWAYS calls `colab stop` in `finally:` so ZERO idle compute units burn!
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import List, Optional, Tuple

COLAB_BIN = os.environ.get("COLAB_BIN", "colab")
BASE_DIR = Path("/tmp/resonance_colab")
WORKER_PATH = BASE_DIR / "resonance_colab_worker.py"
OUT_DIR = BASE_DIR / "out"
GPU_PRIORITY = {"A100": 0, "L4": 1, "G4": 2, "T4": 3}
EXPECTED_FILES = [
    "sand_alchemy_showcase.png",
    "sand_alchemy_plate.stl",
    "exotic_eigenmode_atlas_4k.png",
    "kirchhoff_million_grain_4k.png",
    "colab_run_summary.json",
]


def _base_cmd(cfg: Optional[Path]) -> List[str]:
    cmd = [COLAB_BIN]
    if cfg is not None:
        cmd.extend(["--config", str(cfg)])
    return cmd


def run_cmd(cmd: List[str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def try_gpu(prefix: str, gpu: str, scratch: Path) -> Tuple[str, Optional[str], Path, str]:
    gpu_u = gpu.upper()
    sess = f"{prefix}-{gpu_u.lower()}"
    cfg = scratch / f"cfg_{gpu_u.lower()}.json"
    cfg.unlink(missing_ok=True)
    cmd = _base_cmd(cfg) + ["new", "-s", sess, "--gpu", gpu_u]
    if gpu_u in ("T4", "A100"):
        cmd.append("--high-mem")
    try:
        res = run_cmd(cmd, timeout=180)
        if res.returncode == 0:
            return gpu_u, sess, cfg, "ok"
        msg = (res.stderr or res.stdout or "").strip().replace("\n", " ")[:220]
        return gpu_u, None, cfg, f"rc={res.returncode}: {msg}"
    except Exception as exc:
        return gpu_u, None, cfg, f"exc: {exc}"


def acquire_gpu(prefix: str, gpus: List[str], max_rounds: int = 10, retry_sec: int = 20) -> Tuple[str, str, Path]:
    scratch = BASE_DIR / "cfg_scratch"
    scratch.mkdir(parents=True, exist_ok=True)
    for r in range(1, max_rounds + 1):
        print(f"[res-driver] Round {r}/{max_rounds} racing GPUs: {gpus}...", flush=True)
        winners = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futs = [pool.submit(try_gpu, prefix, g, scratch) for g in gpus]
            for fut in concurrent.futures.as_completed(futs):
                gu, sess, cfg, info = fut.result()
                if sess is not None:
                    winners.append((GPU_PRIORITY.get(gu, 99), gu, sess, cfg))
                else:
                    print(f"[res-driver]   {gu}: {info}", flush=True)
        if winners:
            winners.sort(key=lambda t: t[0])
            _, win_gpu, win_sess, win_cfg = winners[0]
            print(f"[res-driver] WINNER: {win_gpu} ({win_sess})", flush=True)
            for _, dup_g, dup_s, dup_c in winners[1:]:
                print(f"[res-driver] Stopping duplicate {dup_g} ({dup_s})...", flush=True)
                run_cmd(_base_cmd(dup_c) + ["stop", "-s", dup_s], timeout=45)
            return win_gpu, win_sess, win_cfg
        if r < max_rounds:
            print(f"[res-driver] Busy; waiting {retry_sec}s before retry...", flush=True)
            time.sleep(retry_sec)
    raise RuntimeError(f"Could not allocate any GPU in {gpus} after {max_rounds} rounds.")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = f"res-cym-{int(time.time()) % 100000}"
    gpus = ["A100", "L4", "G4", "T4"]

    win_gpu, win_sess, win_cfg = acquire_gpu(prefix, gpus, max_rounds=10, retry_sec=20)
    try:
        print(f"[res-driver] Uploading {WORKER_PATH.name}...", flush=True)
        up = run_cmd(_base_cmd(win_cfg) + ["upload", "-s", win_sess, str(WORKER_PATH), "/content/resonance_colab_worker.py"], timeout=120)
        if up.returncode != 0:
            raise RuntimeError(f"Upload failed: {up.stdout}\n{up.stderr}")

        print("[res-driver] Executing worker on Colab GPU...", flush=True)
        proc = subprocess.Popen(
            _base_cmd(win_cfg) + ["exec", "-s", win_sess, "--file", str(WORKER_PATH), "--timeout", "900"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait(timeout=960)
        if rc != 0:
            raise RuntimeError(f"Worker failed with rc={rc}")

        for fname in EXPECTED_FILES:
            remote = f"/content/resonance_out/{fname}"
            local = OUT_DIR / fname
            print(f"[res-driver] Downloading {fname}...", flush=True)
            dl = run_cmd(_base_cmd(win_cfg) + ["download", "-s", win_sess, remote, str(local)], timeout=300)
            if dl.returncode != 0 or not local.exists() or local.stat().st_size == 0:
                raise RuntimeError(f"Download failed for {fname}: rc={dl.returncode} {dl.stderr}")
            print(f"[res-driver]   OK {fname} ({local.stat().st_size:,} B)", flush=True)

        print(f"[res-driver] ALL DONE on {win_gpu}!", flush=True)
        return 0
    finally:
        print(f"[res-driver] Releasing Colab VM {win_sess}...", flush=True)
        st = run_cmd(_base_cmd(win_cfg) + ["stop", "-s", win_sess], timeout=60)
        print(f"[res-driver] stop rc={st.returncode}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
