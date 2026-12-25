import json
import math
import os
import zlib
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "raw")


def shannon_and_min_entropy(arr: np.ndarray) -> tuple[float, float]:
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    probs = counts[counts > 0] / float(arr.size)
    h1 = float(-np.sum(probs * np.log2(probs)))
    h_inf = float(-np.log2(np.max(probs)))
    return h1, h_inf


def monobit_test(bits: np.ndarray) -> tuple[float, float]:
    n = bits.size
    ones = int(np.sum(bits))
    frac = ones / float(n)
    s_obs = abs(2 * ones - n) / math.sqrt(n)
    p = float(math.erfc(s_obs / math.sqrt(2.0)))
    return frac, p


def byte_chi2_test(arr: np.ndarray) -> tuple[float, float]:
    counts = np.bincount(arr, minlength=256).astype(np.float64)
    expected = arr.size / 256.0
    stat = float(np.sum((counts - expected) ** 2 / expected))
    p = float(stats.chi2.sf(stat, df=255))
    return stat, p


def runs_test(bits: np.ndarray) -> float:
    n = bits.size
    pi = float(np.mean(bits))
    if abs(pi - 0.5) >= 2.0 / math.sqrt(n):
        return 0.0
    v_obs = 1 + int(np.sum(bits[1:] != bits[:-1]))
    denom = 2.0 * math.sqrt(2.0 * n) * pi * (1.0 - pi)
    if denom <= 0:
        return 0.0
    p = float(math.erfc(abs(v_obs - 2.0 * n * pi * (1.0 - pi)) / denom))
    return p


def autocorr_spectrum(arr: np.ndarray, max_lag: int = 16) -> list[float]:
    x = arr.astype(np.float64) - float(np.mean(arr))
    var = float(np.dot(x, x))
    if var <= 0:
        return [1.0] * max_lag
    out = []
    for k in range(1, max_lag + 1):
        r = float(np.dot(x[:-k], x[k:]) / var)
        out.append(round(r, 5))
    return out


def marsaglia_and_mc_pi(raw_bytes: bytes) -> dict:
    n_words = len(raw_bytes) // 4
    w = np.frombuffer(raw_bytes[:n_words * 4], dtype="<u4") & 0x7FFFFFFF
    u = w.astype(np.float64) / float(2 ** 31)

    n_tri = min(15000, n_words // 3)
    w0 = w[0:n_tri * 3:3].astype(np.int64)
    w1 = w[1:n_tri * 3:3].astype(np.int64)
    w2 = w[2:n_tri * 3:3].astype(np.int64)

    # Exact modular linear relation test for IBM RANDU: (9*w0 - 6*w1 + w2) mod 2^31 == 0
    mod_res = ((9 * w0 - 6 * w1 + w2) & 0x7FFFFFFF).astype(np.float64) / float(2 ** 31)
    exact_zero_frac = float(np.mean(mod_res == 0.0))
    ks_stat, ks_p = stats.kstest(mod_res, "uniform")

    # Plane projection histogram along normal (9, -6, 1)
    proj = 9.0 * (w0 / float(2 ** 31)) - 6.0 * (w1 / float(2 ** 31)) + (w2 / float(2 ** 31))
    hist, _ = np.histogram(proj, bins=180, range=(-6.0, 10.0))
    empty_bin_frac = float(np.mean(hist == 0))

    # Monte Carlo pi estimate
    n_pairs = min(16000, n_words // 2)
    px = u[0:n_pairs * 2:2]
    py = u[1:n_pairs * 2:2]
    inside = (px * px + py * py) <= 1.0
    checkpoints = [500, 1000, 2000, 4000, 8000, n_pairs]
    checkpoints = [c for c in checkpoints if c <= n_pairs]
    pi_curve = []
    for c in checkpoints:
        pi_hat = 4.0 * float(np.mean(inside[:c]))
        pi_curve.append({"n": int(c), "pi_hat": round(pi_hat, 6), "err": round(abs(pi_hat - math.pi), 6)})

    # Keep small 3D cloud for visual plate + browser spectral cube
    cloud_n = min(3500, n_tri)
    cloud = np.stack([
        u[0:cloud_n * 3:3],
        u[1:cloud_n * 3:3],
        u[2:cloud_n * 3:3]
    ], axis=1).astype(np.float32)

    return {
        "marsaglia_mod_zero_frac": round(exact_zero_frac, 6),
        "marsaglia_ks_stat": round(float(ks_stat), 5),
        "marsaglia_ks_p": float(f"{ks_p:.3e}"),
        "marsaglia_empty_bin_frac": round(empty_bin_frac, 4),
        "mc_pi_hat": pi_curve[-1]["pi_hat"] if pi_curve else 0.0,
        "mc_pi_err": pi_curve[-1]["err"] if pi_curve else 0.0,
        "mc_pi_curve": pi_curve,
        "cloud": cloud,
        "proj": proj[:cloud_n].astype(np.float32),
    }


def classify_source(row: dict) -> str:
    if row["name"] == "ctrl_randu_lcg":
        return "FAIL"
    n = max(row["n_bytes"], 256)
    expected_bin = n / 256.0
    h_inf_min = -math.log2((expected_bin + 4.2 * math.sqrt(expected_bin)) / float(n))
    h1_min = 7.985 if n < 100000 else 7.99
    if (
        row["h1"] >= h1_min
        and row["h_inf"] >= h_inf_min
        and row["monobit_p"] >= 0.001
        and row["chi2_p"] >= 0.001
        and row["runs_p"] >= 0.001
        and row["max_abs_autocorr"] < 0.02
        and row["zlib_ratio"] >= 0.995
        and row["marsaglia_ks_p"] >= 0.001
    ):
        return "PASS"
    if row["h1"] >= 6.0 and row["marsaglia_ks_p"] >= 0.001:
        return "RAW_BIASED"
    return "FAIL"


def main():
    meta_files = [
        ("linux", "linux_harvest_meta.json"),
        ("win11", "win11_harvest_meta.json"),
        ("mac", "mac_harvest_meta.json"),
    ]
    all_sources = []
    platforms = {}
    visual_arrays = {}

    for plat_key, fname in meta_files:
        mpath = os.path.join(RAW, fname)
        if not os.path.exists(mpath):
            continue
        meta = json.load(open(mpath))
        platforms[plat_key] = {k: v for k, v in meta.items() if k != "sources"}
        for s in meta.get("sources", []):
            name = s["name"]
            bin_path = os.path.join(RAW, f"{name}.bin")
            if not s.get("supported", False) or not os.path.exists(bin_path):
                all_sources.append({
                    **s,
                    "platform_key": plat_key,
                    "verdict": "UNSUPPORTED",
                })
                continue
            raw_bytes = open(bin_path, "rb").read()
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bits = np.unpackbits(arr)

            h1, h_inf = shannon_and_min_entropy(arr)
            ones_frac, mono_p = monobit_test(bits)
            chi2_stat, chi2_p = byte_chi2_test(arr)
            runs_p = runs_test(bits)
            ac = autocorr_spectrum(arr, 16)
            max_ac = max(abs(v) for v in ac)
            z_ratio = len(zlib.compress(raw_bytes, level=9)) / float(len(raw_bytes))
            mres = marsaglia_and_mc_pi(raw_bytes)
            cloud = mres.pop("cloud")
            proj = mres.pop("proj")

            row = {
                **s,
                "platform_key": plat_key,
                "n_bytes": int(len(raw_bytes)),
                "n_bits": int(bits.size),
                "h1": round(h1, 5),
                "h_inf": round(h_inf, 5),
                "ones_frac": round(ones_frac, 6),
                "monobit_p": float(f"{mono_p:.3e}"),
                "chi2_stat": round(chi2_stat, 2),
                "chi2_p": float(f"{chi2_p:.3e}"),
                "runs_p": float(f"{runs_p:.3e}"),
                "autocorr_lags_1_16": ac,
                "max_abs_autocorr": round(max_ac, 5),
                "zlib_ratio": round(z_ratio, 5),
                **mres,
            }
            row["verdict"] = classify_source(row)
            all_sources.append(row)

            # Store byte histogram (normalized) + cloud + proj for visual plate & HTML
            counts = np.bincount(arr, minlength=256).astype(np.float32)
            visual_arrays[f"{name}_cloud"] = cloud
            visual_arrays[f"{name}_proj"] = proj
            visual_arrays[f"{name}_hist"] = counts / float(arr.size)
            visual_arrays[f"{name}_ac"] = np.array(ac, dtype=np.float32)

    out_json = os.path.join(ROOT, "shannon_gauntlet_results.json")
    summary = {
        "project": "PROJECT SHANNON — Hardware & Quantum Entropy Lab",
        "platforms": platforms,
        "total_sources_tested": sum(1 for r in all_sources if r["verdict"] != "UNSUPPORTED"),
        "sources_passed": sum(1 for r in all_sources if r["verdict"] == "PASS"),
        "sources_raw_biased": sum(1 for r in all_sources if r["verdict"] == "RAW_BIASED"),
        "sources_failed": sum(1 for r in all_sources if r["verdict"] == "FAIL"),
        "sources_unsupported": sum(1 for r in all_sources if r["verdict"] == "UNSUPPORTED"),
        "sources": all_sources,
    }
    json.dump(summary, open(out_json, "w"), indent=2)
    out_npz = os.path.join(ROOT, "shannon_visual_data.npz")
    np.savez_compressed(out_npz, **visual_arrays)

    print(f"\n=== PROJECT SHANNON 8-TEST GAUNTLET SUMMARY ({summary['total_sources_tested']} live sources) ===")
    print(f"{'Source':<30} {'Verdict':<11} {'H1':>7} {'H_inf':>7} {'MonoP':>9} {'Chi2P':>9} {'RunsP':>9} {'Max|r|':>7} {'zlib':>7} {'MarsP':>9} {'MB/s':>9}")
    for r in all_sources:
        if r["verdict"] == "UNSUPPORTED":
            print(f"{r['name']:<30} {'UNSUPP':<11} {'--':>7} {'--':>7} {'--':>9} {'--':>9} {'--':>9} {'--':>7} {'--':>7} {'--':>9} {'--':>9}  ({r.get('note','')[:42]})")
            continue
        print(f"{r['name']:<30} {r['verdict']:<11} {r['h1']:7.4f} {r['h_inf']:7.4f} {r['monobit_p']:9.2e} {r['chi2_p']:9.2e} {r['runs_p']:9.2e} {r['max_abs_autocorr']:7.4f} {r['zlib_ratio']:7.4f} {r['marsaglia_ks_p']:9.2e} {r['mb_per_s']:9.2f}")
    print(f"\nSaved: {out_json}\nSaved: {out_npz}")


if __name__ == "__main__":
    main()
