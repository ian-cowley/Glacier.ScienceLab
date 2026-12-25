using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text.Json;

const int TargetBytes = 131072;
const int WhitenRatio = 4;

string outDir = args.Length > 0 ? args[0] : Path.Combine(Directory.GetCurrentDirectory(), "raw");
Directory.CreateDirectory(outDir);

var records = new List<Dictionary<string, object>>();

void Emit(string name, string kind, bool supported, int nBytes, double elapsedMs, int wordBytes, string note)
{
    double sec = elapsedMs / 1000.0;
    double mbps = (sec > 0 && nBytes > 0) ? (nBytes / 1048576.0) / sec : 0.0;
    double nsw = (nBytes > 0) ? (elapsedMs * 1e6) / (nBytes / (double)wordBytes) : 0.0;
    records.Add(new Dictionary<string, object>
    {
        ["name"] = name,
        ["kind"] = kind,
        ["supported"] = supported,
        ["n_bytes"] = nBytes,
        ["elapsed_ms"] = Math.Round(elapsedMs, 3),
        ["mb_per_s"] = Math.Round(mbps, 4),
        ["ns_per_word"] = Math.Round(nsw, 2),
        ["note"] = note
    });
    Console.WriteLine($"[win11] {name,-28} supported={supported} bytes={nBytes} time={elapsedMs:F2}ms rate={mbps:F3} MB/s");
}

static byte[] Sha256Whiten(byte[] raw, int outLen)
{
    byte[] output = new byte[outLen];
    int chunk = Math.Max(32, (raw.Length * 32) / outLen);
    int produced = 0, pos = 0;
    Span<byte> digest = stackalloc byte[32];
    while (produced < outLen && pos + chunk <= raw.Length)
    {
        SHA256.HashData(raw.AsSpan(pos, chunk), digest);
        int take = Math.Min(32, outLen - produced);
        digest[..take].CopyTo(output.AsSpan(produced, take));
        produced += take;
        pos += chunk;
    }
    return output;
}

// 1. QPC (QueryPerformanceCounter) microarchitectural jitter
{
    byte[] rawAll = new byte[TargetBytes * WhitenRatio];
    var sw = Stopwatch.StartNew();
    long prev = Stopwatch.GetTimestamp();
    ulong sink = 0;
    for (int i = 0; i < rawAll.Length; i++)
    {
        byte b = 0;
        for (int bit = 0; bit < 8; bit++)
        {
            for (int k = 0; k < 20; k++) sink = unchecked(sink * 6364136223846793005UL + (ulong)k + 1UL);
            long cur = Stopwatch.GetTimestamp();
            long d = cur - prev;
            prev = cur;
            b = (byte)((b << 1) | (byte)((d ^ (d >> 1)) & 1));
        }
        rawAll[i] = b;
    }
    double elRawMs = sw.Elapsed.TotalMilliseconds;
    File.WriteAllBytes(Path.Combine(outDir, "win11_qpc_jitter_raw.bin"), rawAll.AsSpan(0, TargetBytes).ToArray());
    Emit("win11_qpc_jitter_raw", "cpu_jitter_raw", true, TargetBytes, elRawMs / WhitenRatio, 1, $"1-bit LSB Stopwatch/QPC freq={Stopwatch.Frequency}Hz sink={sink & 0xF}");

    var swW = Stopwatch.StartNew();
    byte[] whitened = Sha256Whiten(rawAll, TargetBytes);
    double elWMs = elRawMs + swW.Elapsed.TotalMilliseconds;
    File.WriteAllBytes(Path.Combine(outDir, "win11_qpc_jitter_whitened.bin"), whitened);
    Emit("win11_qpc_jitter_whitened", "cpu_jitter_sha256", true, TargetBytes, elWMs, 1, "SHA-256 4:1 conditioned QPC jitter");
}

// 2. Multi-core thread-race cache-coherency jitter
{
    byte[] rawAll = new byte[TargetBytes * WhitenRatio];
    long sharedCounter = 0;
    int stop = 0;
    void Spinner()
    {
        while (Volatile.Read(ref stop) == 0)
        {
            Volatile.Write(ref sharedCounter, unchecked(Volatile.Read(ref sharedCounter) + 1));
        }
    }
    var t1 = new Thread(Spinner) { IsBackground = true };
    var t2 = new Thread(Spinner) { IsBackground = true };
    t1.Start();
    t2.Start();
    Thread.Sleep(5);

    var sw = Stopwatch.StartNew();
    long prev = Volatile.Read(ref sharedCounter);
    for (int i = 0; i < rawAll.Length; i++)
    {
        byte b = 0;
        for (int bit = 0; bit < 8; bit++)
        {
            int spin = 0;
            for (int k = 0; k < 28; k++) spin = unchecked(spin + k);
            if (spin == -123456) Console.Write(spin);
            long cur = Volatile.Read(ref sharedCounter);
            long d = cur - prev;
            prev = cur;
            b = (byte)((b << 1) | (byte)((d ^ (d >> 1)) & 1));
        }
        rawAll[i] = b;
    }
    double elRawMs = sw.Elapsed.TotalMilliseconds;
    Volatile.Write(ref stop, 1);
    t1.Join();
    t2.Join();

    File.WriteAllBytes(Path.Combine(outDir, "win11_core_race_raw.bin"), rawAll.AsSpan(0, TargetBytes).ToArray());
    Emit("win11_core_race_raw", "multicore_race_raw", true, TargetBytes, elRawMs / WhitenRatio, 1, "2-thread shared counter race LSB (.NET)");

    var swW = Stopwatch.StartNew();
    byte[] whitened = Sha256Whiten(rawAll, TargetBytes);
    double elWMs = elRawMs + swW.Elapsed.TotalMilliseconds;
    File.WriteAllBytes(Path.Combine(outDir, "win11_core_race_whitened.bin"), whitened);
    Emit("win11_core_race_whitened", "multicore_race_sha256", true, TargetBytes, elWMs, 1, "SHA-256 4:1 conditioned 2-thread race");
}

// 3. Windows CNG CSPRNG (BCryptGenRandom via RandomNumberGenerator.Fill)
{
    byte[] buf = new byte[TargetBytes];
    var sw = Stopwatch.StartNew();
    RandomNumberGenerator.Fill(buf);
    double elMs = sw.Elapsed.TotalMilliseconds;
    File.WriteAllBytes(Path.Combine(outDir, "win11_cng_csprng.bin"), buf);
    Emit("win11_cng_csprng", "os_csprng", true, TargetBytes, elMs, 8, "Windows CNG BCryptGenRandom");
}

var meta = new Dictionary<string, object>
{
    ["platform"] = "windows_x86_64_dotnet10",
    ["hostname"] = Environment.MachineName,
    ["cpu_threads"] = Environment.ProcessorCount,
    ["qpc_frequency_hz"] = Stopwatch.Frequency,
    ["sources"] = records
};
File.WriteAllText(Path.Combine(outDir, "win11_jitter_meta.json"), JsonSerializer.Serialize(meta, new JsonSerializerOptions { WriteIndented = true }));
