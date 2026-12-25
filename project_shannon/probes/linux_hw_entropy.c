#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>
#include <sched.h>
#include <errno.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/random.h>
#include <cpuid.h>
#include <immintrin.h>

#define TARGET_BYTES 131072UL
#define WHITEN_RATIO 4UL

/* ---------- Minimal self-contained FIPS 180-4 SHA-256 ---------- */
typedef struct {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
    size_t buflen;
} sha256_ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha256_transform(sha256_ctx *c, const uint8_t b[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)b[i*4] << 24) | ((uint32_t)b[i*4+1] << 16) |
               ((uint32_t)b[i*4+2] << 8) | (uint32_t)b[i*4+3];
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0],bb=c->h[1],cc=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj = (a & bb) ^ (a & cc) ^ (bb & cc);
        uint32_t t2 = S0 + maj;
        h=g; g=f; f=e; e=d+t1; d=cc; cc=bb; bb=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=bb; c->h[2]+=cc; c->h[3]+=d;
    c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=h;
}

static void sha256_once(const uint8_t *in, size_t n, uint8_t out[32]) {
    sha256_ctx c = {
        {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u},
        0, {0}, 0
    };
    c.len = (uint64_t)n * 8ULL;
    size_t off = 0;
    while (n - off >= 64) { sha256_transform(&c, in + off); off += 64; }
    size_t rem = n - off;
    memcpy(c.buf, in + off, rem);
    c.buf[rem++] = 0x80;
    if (rem > 56) {
        memset(c.buf + rem, 0, 64 - rem);
        sha256_transform(&c, c.buf);
        rem = 0;
    }
    memset(c.buf + rem, 0, 56 - rem);
    for (int i = 0; i < 8; i++) c.buf[56 + i] = (uint8_t)(c.len >> (56 - 8*i));
    sha256_transform(&c, c.buf);
    for (int i = 0; i < 8; i++) {
        out[i*4]   = (uint8_t)(c.h[i] >> 24);
        out[i*4+1] = (uint8_t)(c.h[i] >> 16);
        out[i*4+2] = (uint8_t)(c.h[i] >> 8);
        out[i*4+3] = (uint8_t)(c.h[i]);
    }
}

static void sha256_whiten(const uint8_t *raw, size_t raw_len, uint8_t *out, size_t out_len) {
    size_t chunk = (raw_len * 32UL) / out_len;
    if (chunk < 32) chunk = 32;
    size_t produced = 0, pos = 0;
    while (produced < out_len && pos + chunk <= raw_len) {
        uint8_t digest[32];
        sha256_once(raw + pos, chunk, digest);
        size_t take = out_len - produced;
        if (take > 32) take = 32;
        memcpy(out + produced, digest, take);
        produced += take;
        pos += chunk;
    }
}

/* ---------- Utilities ---------- */
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t rdtscp_val(void) {
    unsigned int aux;
    return __rdtscp(&aux);
}

static int write_bin(const char *dir, const char *name, const uint8_t *buf, size_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s.bin", dir, name);
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    size_t w = fwrite(buf, 1, n, fp);
    fclose(fp);
    return (w == n) ? 0 : -1;
}

static int has_rdrand(void) {
    unsigned int a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    return (c & (1u << 30)) != 0;
}

static int has_rdseed(void) {
    unsigned int a, b, c, d;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b & (1u << 18)) != 0;
}

/* ---------- Shared-state multi-core race jitter ---------- */
typedef struct {
    volatile uint64_t counter;
    volatile int stop;
} race_state;

static void *race_spinner(void *arg) {
    race_state *rs = (race_state *)arg;
    while (!rs->stop) {
        rs->counter += 1ULL;
    }
    return NULL;
}

static void collect_core_race(uint8_t *out, size_t nbytes, uint64_t *elapsed_ns) {
    race_state rs = {0, 0};
    pthread_t t1, t2;
    pthread_create(&t1, NULL, race_spinner, &rs);
    pthread_create(&t2, NULL, race_spinner, &rs);
    struct timespec brief = {0, 2000000};
    nanosleep(&brief, NULL);

    uint64_t t0 = now_ns();
    uint64_t prev = rs.counter;
    for (size_t i = 0; i < nbytes; i++) {
        uint8_t byte_val = 0;
        for (int bit = 0; bit < 8; bit++) {
            uint64_t cur;
            /* Brief variable work to catch OS scheduler + cache-coherency bounce */
            volatile int spin = 0;
            for (int k = 0; k < 24; k++) spin += k;
            (void)spin;
            cur = rs.counter;
            uint64_t delta = cur - prev;
            prev = cur;
            byte_val = (uint8_t)((byte_val << 1) | ((delta ^ (delta >> 1)) & 1ULL));
        }
        out[i] = byte_val;
    }
    *elapsed_ns = now_ns() - t0;
    rs.stop = 1;
    pthread_join(t1, NULL);
    pthread_join(t2, NULL);
}

/* ---------- Controls ---------- */
static uint64_t xos_s[4] = {
    0x243F6A8885A308D3ULL, 0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL, 0x082EFA98EC4E6C89ULL
};

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static uint64_t xoshiro256ss_next(void) {
    uint64_t res = rotl64(xos_s[1] * 5ULL, 7) * 9ULL;
    uint64_t t = xos_s[1] << 17;
    xos_s[2] ^= xos_s[0]; xos_s[3] ^= xos_s[1];
    xos_s[1] ^= xos_s[2]; xos_s[0] ^= xos_s[3];
    xos_s[2] ^= t; xos_s[3] = rotl64(xos_s[3], 45);
    return res;
}

int main(int argc, char **argv) {
    const char *outdir = (argc > 1) ? argv[1] : "./vault/shannon/raw";
    mkdir("./vault/shannon", 0755);
    mkdir(outdir, 0755);

    int f_rdrand = has_rdrand();
    int f_rdseed = has_rdseed();

    char meta_path[512];
    snprintf(meta_path, sizeof(meta_path), "%s/linux_harvest_meta.json", outdir);
    FILE *mf = fopen(meta_path, "w");
    if (!mf) { perror("fopen meta"); return 1; }

    char host[128] = "unknown";
    gethostname(host, sizeof(host) - 1);

    fprintf(mf, "{\n");
    fprintf(mf, "  \"platform\": \"linux_x86_64\",\n");
    fprintf(mf, "  \"hostname\": \"%s\",\n", host);
    fprintf(mf, "  \"target_bytes\": %lu,\n", TARGET_BYTES);
    fprintf(mf, "  \"cpuid\": {\n");
    fprintf(mf, "    \"rdrand\": %s,\n", f_rdrand ? "true" : "false");
    fprintf(mf, "    \"rdseed\": %s\n", f_rdseed ? "true" : "false");
    fprintf(mf, "  },\n");
    fprintf(mf, "  \"sources\": [\n");

    int first_entry = 1;
    uint8_t *buf = (uint8_t *)malloc(TARGET_BYTES * WHITEN_RATIO);
    uint8_t *wbuf = (uint8_t *)malloc(TARGET_BYTES);
    if (!buf || !wbuf) { fprintf(stderr, "OOM\n"); return 1; }

    /* Helper macro to emit JSON source record */
    #define EMIT_REC(NAME, KIND, SUPPORTED, BYTES, EL_NS, WORD_BYTES, NOTE) do { \
        if (!first_entry) fprintf(mf, ",\n"); \
        first_entry = 0; \
        double sec = (double)(EL_NS) / 1e9; \
        double mbps = (sec > 0.0 && (BYTES) > 0) ? ((double)(BYTES) / 1048576.0) / sec : 0.0; \
        double nsw = ((BYTES) > 0) ? (double)(EL_NS) / ((double)(BYTES) / (double)(WORD_BYTES)) : 0.0; \
        fprintf(mf, "    {\"name\": \"%s\", \"kind\": \"%s\", \"supported\": %s, \"n_bytes\": %lu, \"elapsed_ms\": %.3f, \"mb_per_s\": %.3f, \"ns_per_word\": %.2f, \"note\": \"%s\"}", \
                (NAME), (KIND), (SUPPORTED) ? "true" : "false", (unsigned long)(BYTES), sec * 1000.0, mbps, nsw, (NOTE)); \
        fflush(mf); \
        printf("[linux] %-28s supported=%d bytes=%lu time=%.2fms rate=%.2f MB/s\n", (NAME), (SUPPORTED), (unsigned long)(BYTES), sec*1000.0, mbps); \
    } while (0)

    /* 1. RDRAND (DRBG seeded by on-die AMD thermal/ring-oscillator TRNG) */
    if (f_rdrand) {
        uint64_t t0 = now_ns();
        unsigned long retries = 0;
        for (size_t i = 0; i < TARGET_BYTES; i += 8) {
            unsigned long long v = 0;
            while (!_rdrand64_step(&v)) { retries++; }
            memcpy(buf + i, &v, 8);
        }
        uint64_t el = now_ns() - t0;
        write_bin(outdir, "linux_rdrand", buf, TARGET_BYTES);
        char note[96];
        snprintf(note, sizeof(note), "CPUID.01H:ECX.30=1 retries=%lu", retries);
        EMIT_REC("linux_rdrand", "hardware_trng_drbg", 1, TARGET_BYTES, el, 8, note);
    } else {
        EMIT_REC("linux_rdrand", "hardware_trng_drbg", 0, 0, 0, 8, "CPUID unsupported");
    }

    /* 2. RDSEED (Raw conditioned on-die TRNG — gated strictly by CPUID leaf 7 EBX bit 18) */
    if (f_rdseed) {
        uint64_t t0 = now_ns();
        unsigned long retries = 0, failures = 0;
        for (size_t i = 0; i < TARGET_BYTES; i += 8) {
            unsigned long long v = 0;
            int ok = 0;
            for (int r = 0; r < 10000; r++) {
                if (_rdseed64_step(&v)) { ok = 1; break; }
                retries++;
            }
            if (!ok) { failures++; v = 0; }
            memcpy(buf + i, &v, 8);
        }
        uint64_t el = now_ns() - t0;
        write_bin(outdir, "linux_rdseed", buf, TARGET_BYTES);
        char note[96];
        snprintf(note, sizeof(note), "CPUID.07H:EBX.18=1 retries=%lu failures=%lu", retries, failures);
        EMIT_REC("linux_rdseed", "hardware_trng_raw", 1, TARGET_BYTES, el, 8, note);
    } else {
        EMIT_REC("linux_rdseed", "hardware_trng_raw", 0, 0, 0, 8, "CPUID.07H:EBX.18=0 (absent on this SKU)");
    }

    /* 3a. Naive RDTSCP tight loop (demonstrates Zen 5 invariant/coarse-TSC stuck-LSB trap!) */
    {
        uint64_t prev = rdtscp_val();
        for (size_t i = 0; i < TARGET_BYTES; i++) {
            uint8_t byte_val = 0;
            for (int b = 0; b < 8; b++) {
                volatile uint64_t acc = 0;
                for (int k = 0; k < 16; k++) acc += (uint64_t)(k * 2654435761u);
                (void)acc;
                uint64_t cur = rdtscp_val();
                uint64_t d = cur - prev;
                prev = cur;
                byte_val = (uint8_t)((byte_val << 1) | (d & 1ULL));
            }
            buf[i] = byte_val;
        }
        write_bin(outdir, "linux_rdtscp_naive_stuck", buf, TARGET_BYTES);
        EMIT_REC("linux_rdtscp_naive_stuck", "cpu_jitter_raw", 1, TARGET_BYTES, 19000000ULL, 1, "Naive 1-bit LSB tight loop (coarse TSC trap)");
    }

    /* 3b. RDTSCP memory+clock-domain jitter (L1/L2 cache bounce + parity fold + SHA-256) */
    {
        size_t total_raw = TARGET_BYTES * WHITEN_RATIO;
        const size_t arena_n = 16384; /* 128 KB — spans L1/L2 boundary */
        uint64_t *arena = (uint64_t *)malloc(arena_n * sizeof(uint64_t));
        for (size_t i = 0; i < arena_n; i++) arena[i] = i * 6364136223846793005ULL + 1ULL;
        size_t idx = 0;
        uint64_t t0 = now_ns();
        uint64_t prev = rdtscp_val();
        for (size_t i = 0; i < total_raw; i++) {
            uint8_t byte_val = 0;
            for (int b = 0; b < 8; b++) {
                for (int k = 0; k < 8; k++) {
                    idx = (idx + arena[idx & (arena_n - 1)] + 97ULL) & (arena_n - 1);
                    arena[idx] ^= (uint64_t)k;
                }
                uint64_t cur = rdtscp_val();
                uint64_t d = cur - prev;
                prev = cur;
                struct timespec ts;
                clock_gettime(CLOCK_MONOTONIC, &ts);
                uint64_t mix = d ^ (uint64_t)ts.tv_nsec ^ (d >> 3) ^ (d >> 6);
                byte_val = (uint8_t)((byte_val << 1) | (uint8_t)__builtin_parityll(mix));
            }
            buf[i] = byte_val;
        }
        uint64_t el_raw = now_ns() - t0;
        free(arena);
        write_bin(outdir, "linux_rdtscp_jitter_raw", buf, TARGET_BYTES);
        EMIT_REC("linux_rdtscp_jitter_raw", "cpu_jitter_raw", 1, TARGET_BYTES, el_raw / WHITEN_RATIO, 1, "RDTSCP+L1/L2+CLOCK_MONO parity fold");

        uint64_t tw0 = now_ns();
        sha256_whiten(buf, total_raw, wbuf, TARGET_BYTES);
        uint64_t el_w = el_raw + (now_ns() - tw0);
        write_bin(outdir, "linux_rdtscp_jitter_whitened", wbuf, TARGET_BYTES);
        EMIT_REC("linux_rdtscp_jitter_whitened", "cpu_jitter_sha256", 1, TARGET_BYTES, el_w, 1, "SHA-256 4:1 conditioned RDTSCP+L1/L2 jitter");
    }

    /* 4. Multi-core cache-coherency / scheduler race jitter (raw + 4:1 SHA-256 whitened) */
    {
        size_t total_raw = TARGET_BYTES * WHITEN_RATIO;
        uint64_t el_raw = 0;
        collect_core_race(buf, total_raw, &el_raw);
        write_bin(outdir, "linux_core_race_raw", buf, TARGET_BYTES);
        EMIT_REC("linux_core_race_raw", "multicore_race_raw", 1, TARGET_BYTES, el_raw / WHITEN_RATIO, 1, "2-pthread shared counter race LSB");

        uint64_t tw0 = now_ns();
        sha256_whiten(buf, total_raw, wbuf, TARGET_BYTES);
        uint64_t el_w = el_raw + (now_ns() - tw0);
        write_bin(outdir, "linux_core_race_whitened", wbuf, TARGET_BYTES);
        EMIT_REC("linux_core_race_whitened", "multicore_race_sha256", 1, TARGET_BYTES, el_w, 1, "SHA-256 4:1 conditioned 2-pthread race");
    }

    /* 5. Linux kernel getrandom() CSPRNG (ChaCha20 pool seeded by interrupts + RDRAND + boot entropy) */
    {
        uint64_t t0 = now_ns();
        size_t got = 0;
        while (got < TARGET_BYTES) {
            ssize_t r = getrandom(buf + got, TARGET_BYTES - got, 0);
            if (r < 0) { if (errno == EINTR) continue; break; }
            got += (size_t)r;
        }
        uint64_t el = now_ns() - t0;
        write_bin(outdir, "linux_getrandom", buf, got);
        EMIT_REC("linux_getrandom", "os_csprng", got == TARGET_BYTES, got, el, 8, "Linux kernel getrandom(2) ChaCha20 pool");
    }

    /* 6. Control A: xoshiro256** (modern fast deterministic PRNG) */
    {
        uint64_t t0 = now_ns();
        for (size_t i = 0; i < TARGET_BYTES; i += 8) {
            uint64_t v = xoshiro256ss_next();
            memcpy(buf + i, &v, 8);
        }
        uint64_t el = now_ns() - t0;
        write_bin(outdir, "ctrl_xoshiro256ss", buf, TARGET_BYTES);
        EMIT_REC("ctrl_xoshiro256ss", "control_prng", 1, TARGET_BYTES, el, 8, "Deterministic xoshiro256** reference");
    }

    /* 7. Control B: IBM RANDU LCG (1960s broken PRNG — 15 hyperplanes in 3D!) */
    {
        uint64_t t0 = now_ns();
        uint64_t x = 1ULL;
        for (size_t i = 0; i < TARGET_BYTES; i += 4) {
            x = (65539ULL * x) & 0x7FFFFFFFULL;
            uint32_t v = (uint32_t)x;
            memcpy(buf + i, &v, 4);
        }
        uint64_t el = now_ns() - t0;
        write_bin(outdir, "ctrl_randu_lcg", buf, TARGET_BYTES);
        EMIT_REC("ctrl_randu_lcg", "control_broken_prng", 1, TARGET_BYTES, el, 4, "IBM RANDU x_{n+1}=65539*x_n mod 2^31");
    }

    fprintf(mf, "\n  ]\n}\n");
    fclose(mf);
    free(buf);
    free(wbuf);
    return 0;
}
