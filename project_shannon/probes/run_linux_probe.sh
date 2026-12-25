#!/usr/bin/env bash
set -euo pipefail

WORK=./vault/shannon
RAW="$WORK/raw"
mkdir -p "$RAW"

echo "[1/3] Compiling linux_hw_entropy.c..."
gcc -O2 -mrdrnd -mrdseed -pthread -lm "$WORK/linux_hw_entropy.c" -o "$WORK/linux_hw_entropy"

echo "[2/3] Running hardware & jitter harvests..."
"$WORK/linux_hw_entropy" "$RAW"

echo "[3/3] Attempting optional ALSA microphone capture (graceful skip if unavailable)..."
if command -v arecord >/dev/null 2>&1; then
  if arecord -l >/dev/null 2>&1; then
    timeout 16 arecord -q -D default -f S16_LE -c 2 -r 48000 -d 12 "$RAW/linux_mic_raw.pcm" || true
    if [ -s "$RAW/linux_mic_raw.pcm" ]; then
      python3 - "$RAW" <<'PYEOF'
import hashlib, json, os, struct, sys, time
import numpy as np

raw_dir = sys.argv[1]
pcm_path = os.path.join(raw_dir, "linux_mic_raw.pcm")
meta_path = os.path.join(raw_dir, "linux_harvest_meta.json")
data = open(pcm_path, "rb").read()
samples = np.frombuffer(data, dtype=np.int16)
rms = float(np.sqrt(np.mean(samples.astype(np.float64)**2))) if len(samples) else 0.0
bits = (samples & 1).astype(np.uint8)
n_bytes = min(131072, len(bits) // 8)
if n_bytes >= 32768:
    packed = np.packbits(bits[:n_bytes * 8]).tobytes()
    with open(os.path.join(raw_dir, "linux_audio_adc_raw.bin"), "wb") as f:
        f.write(packed)
    # 2:1 SHA-256 whitening
    w_chunks = []
    for i in range(0, len(packed) - 63, 64):
        w_chunks.append(hashlib.sha256(packed[i:i+64]).digest())
    w_bytes = b"".join(w_chunks)
    with open(os.path.join(raw_dir, "linux_audio_adc_whitened.bin"), "wb") as f:
        f.write(w_bytes)
    meta = json.load(open(meta_path))
    meta["sources"].append({
        "name": "linux_audio_adc_raw",
        "kind": "sensor_audio_adc_raw",
        "supported": True,
        "n_bytes": len(packed),
        "elapsed_ms": 12000.0,
        "mb_per_s": round((len(packed)/1048576.0)/12.0, 5),
        "ns_per_word": round(12e9/len(packed), 2),
        "note": f"ALSA S16_LE 48kHz stereo 1-bit LSB rms={rms:.2f}"
    })
    meta["sources"].append({
        "name": "linux_audio_adc_whitened",
        "kind": "sensor_audio_adc_sha256",
        "supported": True,
        "n_bytes": len(w_bytes),
        "elapsed_ms": 12000.0,
        "mb_per_s": round((len(w_bytes)/1048576.0)/12.0, 5),
        "ns_per_word": round(12e9/len(w_bytes), 2),
        "note": f"SHA-256 2:1 conditioned ALSA 1-bit LSB rms={rms:.2f}"
    })
    json.dump(meta, open(meta_path, "w"), indent=2)
    print(f"[linux] audio_adc OK samples={len(samples)} rms={rms:.2f} raw={len(packed)}B whitened={len(w_bytes)}B")
else:
    print(f"[linux] audio_adc skipped: too few samples ({len(samples)})")
os.remove(pcm_path)
PYEOF
    else
      echo "[linux] audio_adc skipped: empty capture"
    fi
  else
    echo "[linux] audio_adc skipped: no capture devices"
  fi
fi

ls -lh "$RAW"
