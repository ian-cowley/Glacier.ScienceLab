#!/usr/bin/env python3
"""Stage-1-only Colab rerun driver for PROJECT PROMETHEUS (FNO2d + 4K Turbulence Film)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import prometheus_colab_driver as d

def main():
    d.S1_DIR.mkdir(parents=True, exist_ok=True)
    wg, ws, wc = d.acquire_gpu("prom-s1", ["A100", "L4", "G4", "T4"], max_rounds=12, retry_sec=20)
    try:
        d.run_stage(wc, ws, d.SCRIPTS_DIR / "prometheus_fno_worker.py", "/content/prometheus_stage1", d.S1_FILES, d.S1_DIR, 1500)
        print(f"[prom-s1-driver] STAGE 1 COMPLETE on {wg}!", flush=True)
        return 0
    finally:
        print(f"[prom-s1-driver] Releasing Colab VM {ws}...", flush=True)
        st = d.run_cmd(d._base(wc) + ["stop", "-s", ws], timeout=60)
        print(f"[prom-s1-driver] stop rc={st.returncode}", flush=True)

if __name__ == "__main__":
    raise SystemExit(main())
