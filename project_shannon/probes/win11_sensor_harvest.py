import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
DOTNET_PROJ = os.path.join(ROOT, "probes", "Win11JitterProbe", "Win11JitterProbe.csproj")
TARGET_BYTES = 131072
os.makedirs(RAW, exist_ok=True)


def sha256_whiten(raw: bytes, out_len: int) -> bytes:
    chunk = max(32, (len(raw) * 32) // out_len)
    out = bytearray()
    pos = 0
    while len(out) < out_len and pos + chunk <= len(raw):
        out.extend(hashlib.sha256(raw[pos:pos + chunk]).digest())
        pos += chunk
    return bytes(out[:out_len])


def harvest_webcam() -> list[dict]:
    recs = []
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "dshow", "-video_size", "640x480",
        "-i", "video=ASUS FHD webcam",
        "-frames:v", "36", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=25)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as ex:
        return [{"name": "win11_webcam_qrng_raw", "kind": "quantum_photon_raw", "supported": False,
                 "n_bytes": 0, "elapsed_ms": 0.0, "mb_per_s": 0.0, "ns_per_word": 0.0,
                 "note": f"ffmpeg exception: {ex}"}]

    frame_size = 640 * 480 * 3
    n_frames = len(proc.stdout) // frame_size
    if proc.returncode != 0 or n_frames < 8:
        err = proc.stderr.decode("utf-8", errors="ignore").strip().replace("\n", " ")[:180]
        return [{"name": "win11_webcam_qrng_raw", "kind": "quantum_photon_raw", "supported": False,
                 "n_bytes": 0, "elapsed_ms": round(elapsed_ms, 2), "mb_per_s": 0.0, "ns_per_word": 0.0,
                 "note": f"capture failed rc={proc.returncode} frames={n_frames}: {err}"}]

    arr = np.frombuffer(proc.stdout[:n_frames * frame_size], dtype=np.uint8).reshape(n_frames, 480, 640, 3)
    # Skip first 4 auto-exposure settle frames if enough frames captured
    start = 4 if n_frames >= 12 else 0
    sub = arr[start:].astype(np.int16)
    diffs = sub[1:] - sub[:-1]
    mean_abs_diff = float(np.mean(np.abs(diffs)))
    std_diff = float(np.std(diffs))
    nonzero_frac = float(np.mean(diffs != 0))
    mean_luma = float(np.mean(sub))

    # Extract temporal difference LSBs (raw includes camera ISP zero-clamp)
    bits = (diffs & 1).ravel().astype(np.uint8)
    raw_needed = TARGET_BYTES * 4  # 4:1 SHA-256 whitening -> 131,072 whitened bytes
    avail_bytes = len(bits) // 8
    take_raw = min(avail_bytes, raw_needed)
    packed_all = np.packbits(bits[:take_raw * 8]).tobytes()
    raw_out = packed_all[:TARGET_BYTES]
    with open(os.path.join(RAW, "win11_webcam_qrng_raw.bin"), "wb") as f:
        f.write(raw_out)

    # Also extract sign of nonzero photon/read-noise deltas (+d vs -d)!
    # (abs(d) & 1 collapses both +1 and -1 to 1; sign bit measures symmetric quantum/read fluctuations)
    nz_diffs = diffs[diffs != 0]
    nz_bits = (nz_diffs > 0).astype(np.uint8)
    nz_bytes_avail = len(nz_bits) // 8
    nz_packed_all = np.packbits(nz_bits[:min(nz_bytes_avail, TARGET_BYTES * 4) * 8]).tobytes()
    nz_raw_out = nz_packed_all[:min(TARGET_BYTES, len(nz_packed_all))]
    with open(os.path.join(RAW, "win11_webcam_qrng_nz_raw.bin"), "wb") as f:
        f.write(nz_raw_out)

    # 4:1 SHA-256 conditioning (with 128B input block -> 32B digest) + fallback 2:1 if smaller
    nz_wh_len = min(TARGET_BYTES, (len(nz_packed_all) // 128) * 32)
    nz_wh_out = sha256_whiten(nz_packed_all, nz_wh_len)
    with open(os.path.join(RAW, "win11_webcam_qrng_whitened.bin"), "wb") as f:
        f.write(nz_wh_out)

    sec = elapsed_ms / 1000.0
    note = f"640x480 rgb24 {n_frames-start}f luma={mean_luma:.1f} mad={mean_abs_diff:.2f} std={std_diff:.2f} nz={nonzero_frac:.3f}"
    print(f"[win11] webcam OK {note} raw={len(raw_out)}B nz_raw={len(nz_raw_out)}B nz_whitened={len(nz_wh_out)}B")
    recs.append({
        "name": "win11_webcam_qrng_raw", "kind": "quantum_photon_raw", "supported": True,
        "n_bytes": len(raw_out), "elapsed_ms": round(elapsed_ms, 2),
        "mb_per_s": round((len(raw_out) / 1048576.0) / max(sec, 1e-6), 4),
        "ns_per_word": round((elapsed_ms * 1e6) / max(len(raw_out), 1), 2),
        "note": f"unfiltered (ISP zero-clamp visible) {note}"
    })
    recs.append({
        "name": "win11_webcam_qrng_nz_raw", "kind": "quantum_photon_raw", "supported": True,
        "n_bytes": len(nz_raw_out), "elapsed_ms": round(elapsed_ms, 2),
        "mb_per_s": round((len(nz_raw_out) / 1048576.0) / max(sec, 1e-6), 4),
        "ns_per_word": round((elapsed_ms * 1e6) / max(len(nz_raw_out), 1), 2),
        "note": f"nonzero-diff sign bit (d>0) photon/read noise {note}"
    })
    recs.append({
        "name": "win11_webcam_qrng_whitened", "kind": "quantum_photon_sha256", "supported": True,
        "n_bytes": len(nz_wh_out), "elapsed_ms": round(elapsed_ms, 2),
        "mb_per_s": round((len(nz_wh_out) / 1048576.0) / max(sec, 1e-6), 4),
        "ns_per_word": round((elapsed_ms * 1e6) / max(len(nz_wh_out), 1), 2),
        "note": f"SHA-256 4:1 conditioned sign-bit (d>0) {note}"
    })
    return recs


def harvest_audio() -> list[dict]:
    recs = []
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "dshow", "-i", "audio=Microphone Array (Realtek(R) Audio)",
        "-t", "12", "-f", "s16le", "-ar", "48000", "-ac", "2", "pipe:1"
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=25)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as ex:
        return [{"name": "win11_audio_adc_raw", "kind": "sensor_audio_adc_raw", "supported": False,
                 "n_bytes": 0, "elapsed_ms": 0.0, "mb_per_s": 0.0, "ns_per_word": 0.0,
                 "note": f"ffmpeg exception: {ex}"}]

    if proc.returncode != 0 or len(proc.stdout) < 65536 * 2:
        err = proc.stderr.decode("utf-8", errors="ignore").strip().replace("\n", " ")[:180]
        return [{"name": "win11_audio_adc_raw", "kind": "sensor_audio_adc_raw", "supported": False,
                 "n_bytes": 0, "elapsed_ms": round(elapsed_ms, 2), "mb_per_s": 0.0, "ns_per_word": 0.0,
                 "note": f"capture failed rc={proc.returncode} bytes={len(proc.stdout)}: {err}"}]

    samples = np.frombuffer(proc.stdout, dtype=np.int16)
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    nonzero_frac = float(np.mean(samples != 0))
    bits = (samples & 1).astype(np.uint8)
    n_avail = len(bits) // 8
    raw_len = min(TARGET_BYTES, n_avail)
    raw_out = np.packbits(bits[:raw_len * 8]).tobytes()
    with open(os.path.join(RAW, "win11_audio_adc_raw.bin"), "wb") as f:
        f.write(raw_out)

    wh_len = (len(raw_out) // 64) * 32
    wh_out = sha256_whiten(raw_out, wh_len)
    with open(os.path.join(RAW, "win11_audio_adc_whitened.bin"), "wb") as f:
        f.write(wh_out)

    sec = elapsed_ms / 1000.0
    note = f"48kHz s16le stereo 1-bit LSB samples={len(samples)} rms={rms:.2f} nz={nonzero_frac:.3f}"
    print(f"[win11] audio OK {note} raw={len(raw_out)}B whitened={len(wh_out)}B")
    recs.append({
        "name": "win11_audio_adc_raw", "kind": "sensor_audio_adc_raw", "supported": True,
        "n_bytes": len(raw_out), "elapsed_ms": round(elapsed_ms, 2),
        "mb_per_s": round((len(raw_out) / 1048576.0) / max(sec, 1e-6), 5),
        "ns_per_word": round((elapsed_ms * 1e6) / max(len(raw_out), 1), 2),
        "note": note
    })
    recs.append({
        "name": "win11_audio_adc_whitened", "kind": "sensor_audio_adc_sha256", "supported": True,
        "n_bytes": len(wh_out), "elapsed_ms": round(elapsed_ms, 2),
        "mb_per_s": round((len(wh_out) / 1048576.0) / max(sec, 1e-6), 5),
        "ns_per_word": round((elapsed_ms * 1e6) / max(len(wh_out), 1), 2),
        "note": f"SHA-256 2:1 conditioned {note}"
    })
    return recs


def main():
    if "--webcam-only" in sys.argv:
        out_meta = os.path.join(RAW, "win11_harvest_meta.json")
        meta = json.load(open(out_meta))
        meta["sources"] = [s for s in meta["sources"] if not s["name"].startswith("win11_webcam")]
        meta["sources"].extend(harvest_webcam())
        json.dump(meta, open(out_meta, "w"), indent=2)
        print(f"[win11] Updated webcam records in {out_meta}")
        return
    r = subprocess.run(["dotnet", "run", "-c", "Release", "--project", DOTNET_PROJ, "--", RAW],
                       capture_output=False)
    if r.returncode != 0:
        print(f"[win11] WARNING: dotnet probe returned {r.returncode}")

    sources = []
    jm_path = os.path.join(RAW, "win11_jitter_meta.json")
    jitter_meta = {}
    if os.path.exists(jm_path):
        jitter_meta = json.load(open(jm_path))
        sources.extend(jitter_meta.get("sources", []))

    print("[win11] Harvesting webcam photon shot-noise / CMOS read noise...")
    sources.extend(harvest_webcam())

    print("[win11] Harvesting Realtek microphone ADC thermal/acoustic LSB noise...")
    sources.extend(harvest_audio())

    meta = {
        "platform": "windows_11_x86_64",
        "hostname": jitter_meta.get("hostname", os.environ.get("COMPUTERNAME", "win11")),
        "cpu_threads": jitter_meta.get("cpu_threads", os.cpu_count()),
        "qpc_frequency_hz": jitter_meta.get("qpc_frequency_hz", 0),
        "sources": sources,
    }
    out_meta = os.path.join(RAW, "win11_harvest_meta.json")
    json.dump(meta, open(out_meta, "w"), indent=2)
    print(f"[win11] Saved metadata -> {out_meta}")


if __name__ == "__main__":
    main()
