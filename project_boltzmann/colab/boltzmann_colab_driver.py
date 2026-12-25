#!/usr/bin/env python3
"""Hardened Colab GPU racing driver for PROJECT BOLTZMANN (runs on user@linux-host)."""

from __future__ import annotations

import concurrent.futures
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

COLAB_BIN = os.environ.get("COLAB_BIN", "colab")
VAULT_DIR = Path("./vault/boltzmann")
SCRIPTS_DIR = VAULT_DIR / "scripts"
GPU_PRIORITY = {"A100": 0, "L4": 1, "G4": 2, "T4": 3}

OUTPUT_FILES = [
    "boltzmann_colab_summary.json",
    "boltzmann_statmech_still_4k.png",
    "boltzmann_statmech_4k.mp4",
    "boltzmann_4k_contact_sheet.png",
    "boltzmann_statmech_score.wav",
    "boltzmann_cnn.pt",
    "boltzmann_eval_data.npz",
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
        print(f"[boltzmann-driver] Round {r}/{max_rounds} racing GPUs: {gpus}...", flush=True)
        winners = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futs = [pool.submit(try_gpu, prefix, g, scratch) for g in gpus]
            for fut in concurrent.futures.as_completed(futs):
                gu, sess, cfg, info = fut.result()
                if sess is not None:
                    winners.append((GPU_PRIORITY.get(gu, 99), gu, sess, cfg))
                else:
                    print(f"[boltzmann-driver]   {gu}: {info}", flush=True)
        if winners:
            winners.sort(key=lambda t: t[0])
            _, wg, ws, wc = winners[0]
            print(f"[boltzmann-driver] WINNER: {wg} ({ws})", flush=True)
            for _, dg, ds, dc in winners[1:]:
                try:
                    run_cmd(_base(dc) + ["stop", "-s", ds], timeout=45)
                except Exception:
                    pass
            return wg, ws, wc
        if r < max_rounds:
            time.sleep(retry_sec)
    raise RuntimeError(f"Could not allocate any GPU in {gpus}.")


def stream_colab_exec(cfg: Path, sess: str, script: Path, idle_timeout_s: float = 240.0, wall_timeout_s: float = 1800.0) -> None:
    cmd = _base(cfg) + ["exec", "-s", sess, "--file", str(script), "--timeout", str(int(wall_timeout_s))]
    print(f"[boltzmann-driver] Executing {script.name}...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert proc.stdout is not None
    fd = proc.stdout.fileno()
    os.set_blocking(fd, False)
    buf = ""
    t_start = t_last = time.monotonic()
    abort_reason: Optional[str] = None
    try:
        while True:
            now = time.monotonic()
            if now - t_start > wall_timeout_s:
                abort_reason = f"Wall timeout ({wall_timeout_s:.0f}s)"
                break
            if now - t_last > idle_timeout_s:
                abort_reason = f"Idle watchdog ({idle_timeout_s:.0f}s)"
                break
            ready, _, _ = select.select([fd], [], [], 10.0)
            if ready:
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    chunk = b""
                if not chunk:
                    if buf:
                        sys.stdout.write(buf + "\n")
                        sys.stdout.flush()
                    break
                t_last = time.monotonic()
                buf += chunk.decode("utf-8", errors="replace")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    sys.stdout.write(line + "\n")
                    sys.stdout.flush()
                    if "RuntimeError: Connection was lost." in line:
                        abort_reason = "WebSocket connection lost"
                        break
                    if "Traceback (most recent call last)" in line:
                        time.sleep(0.5)
                        try:
                            rem = os.read(fd, 65536).decode("utf-8", errors="replace")
                            if rem:
                                sys.stdout.write(rem)
                                sys.stdout.flush()
                        except Exception:
                            pass
                        abort_reason = "Python traceback detected"
                        break
                if abort_reason:
                    break
            elif proc.poll() is not None:
                break
        if abort_reason:
            print(f"[boltzmann-driver] ABORTING: {abort_reason}", flush=True)
            proc.kill()
            proc.wait(timeout=10)
            raise RuntimeError(abort_reason)
        rc = proc.wait(timeout=15)
        if rc != 0:
            raise RuntimeError(f"colab exec rc={rc}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=10)


def run_attempt(attempt: int) -> int:
    prefix = f"bltz-{int(time.time()) % 100000}-a{attempt}"
    wg, ws, wc = acquire_gpu(prefix, ["A100", "L4", "G4", "T4"], max_rounds=12, retry_sec=20)
    try:
        script = SCRIPTS_DIR / "boltzmann_colab_worker.py"
        up = run_cmd(_base(wc) + ["upload", "-s", ws, str(script), f"/content/{script.name}"], timeout=120)
        if up.returncode != 0:
            raise RuntimeError(f"Upload failed: {up.stdout}\n{up.stderr}")
        stream_colab_exec(wc, ws, script)
        for fn in OUTPUT_FILES:
            loc = VAULT_DIR / fn
            dl = run_cmd(_base(wc) + ["download", "-s", ws, f"/content/boltzmann_out/{fn}", str(loc)], timeout=600)
            if dl.returncode != 0 or not loc.exists() or loc.stat().st_size == 0:
                raise RuntimeError(f"Download failed for {fn}: rc={dl.returncode} {dl.stderr}")
            print(f"[boltzmann-driver]   OK {fn} ({loc.stat().st_size:,} B)", flush=True)
        print(f"[boltzmann-driver] PROJECT BOLTZMANN COMPLETE on {wg}!", flush=True)
        return 0
    finally:
        try:
            st = run_cmd(_base(wc) + ["stop", "-s", ws], timeout=60)
            print(f"[boltzmann-driver] stop rc={st.returncode}", flush=True)
        except Exception as exc:
            print(f"[boltzmann-driver] stop warn: {exc}", flush=True)


def main() -> int:
    last_err = None
    for attempt in (1, 2):
        try:
            return run_attempt(attempt)
        except Exception as exc:
            last_err = exc
            print(f"[boltzmann-driver] Attempt {attempt} failed: {exc}", flush=True)
            if attempt < 2:
                time.sleep(10)
    print(f"[boltzmann-driver] Exhausted. Last error: {last_err}", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
