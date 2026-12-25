/*
 * PROJECT SHANNON — Native Apple Silicon (M-series / M6) Quantum & Hardware Entropy Probe
 * Compiles with: clang -O2 -framework Security -pthread -lm mac_quantum_entropy.c -o mac_quantum_entropy
 * Zero external dependencies. Strictly gates ARM64 FEAT_RNG (RNDR / RNDRRS) via sysctlbyname.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <mach/mach_time.h>
#include <Security/Security.h>

#define TARGET_BYTES 131072UL
#define WHITEN_RATIO 4UL

/* ---------- Minimal self-contained FIPS 180-4 SHA-256 ---------- */
typedef struct {
    uint32_t h[8];
    uint64_t len;
    uint8_t buf[64];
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
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)b[i*4]<<24)|((uint32_t)b[i*4+1]<<16)|((uint32_t)b[i*4+2]<<8)|b[i*4+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i-15],7)^rotr32(w[i-15],18)^(w[i-15]>>3);
        uint32_t s1 = rotr32(w[i-2],17)^rotr32(w[i-2],19)^(w[i-2]>>10);
        w[i] = w[i-16]+s0+w[i-7]+s1;
    }
    uint32_t a=c->h[0],bb=c->h[1],cc=c->h[2],d=c->h[3],e=c->h[4],f=c->h[5],g=c->h[6],h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e,6)^rotr32(e,11)^rotr32(e,25);
        uint32_t ch = (e&f)^((~e)&g);
        uint32_t t1 = h+S1+ch+SHA256_K[i]+w[i];
        uint32_t S0 = rotr32(a,2)^rotr32(a,13)^rotr32(a,22);
        uint32_t maj = (a&bb)^(a&cc)^(bb&cc);
        uint32_t t2 = S0+maj;
        h=g; g=f; f=e; e=d+t1; d=cc; cc=bb; bb=a; a=t1+t2;
    }
    c->h[0]+=a; c->h[1]+=bb; c->h[2]+=cc; c->h[3]+=d;
    c->h[4]+=e; c->h[5]+=f; c->h[6]+=g; c->h[7]+=h;
}

static void sha256_once(const uint8_t *in, size_t n, uint8_t out[32]) {
    sha256_ctx c = {
        {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u},
        (uint64_t)n * 8ULL, {0}
    };
    size_t off = 0;
    while (n - off >= 64) { sha256_transform(&c, in + off); off += 64; }
    size_t rem = n - off;
    memcpy(c.buf, in + off, rem);
    c.buf[rem++] = 0x80;
    if (rem > 56) { memset(c.buf + rem, 0, 64 - rem); sha256_transform(&c, c.buf); rem = 0; }
    memset(c.buf + rem, 0, 56 - rem);
    for (int i = 0; i < 8; i++) c.buf[56+i] = (uint8_t)(c.len >> (56 - 8*i));
    sha256_transform(&c, c.buf);
    for (int i = 0; i < 8; i++) {
        out[i*4]=(uint8_t)(c.h[i]>>24); out[i*4+1]=(uint8_t)(c.h[i]>>16);
        out[i*4+2]=(uint8_t)(c.h[i]>>8); out[i*4+3]=(uint8_t)c.h[i];
    }
}

static void sha256_whiten(const uint8_t *raw, size_t raw_len, uint8_t *out, size_t out_len) {
    size_t chunk = (raw_len * 32UL) / out_len;
    if (chunk < 32) chunk = 32;
    size_t produced = 0, pos = 0;
    while (produced < out_len && pos + chunk <= raw_len) {
        uint8_t d[32];
        sha256_once(raw + pos, chunk, d);
        size_t take = out_len - produced;
        if (take > 32) take = 32;
        memcpy(out + produced, d, take);
        produced += take;
        pos += chunk;
    }
}

static mach_timebase_info_data_t g_tb;
static uint64_t now_ns(void) {
    return (mach_absolute_time() * g_tb.numer) / g_tb.denom;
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

#if defined(__aarch64__)
static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline int arm_rndr(uint64_t *out) {
    uint64_t v;
    uint32_t ok;
    __asm__ __volatile__(
        "mrs %0, s3_3_c2_c4_0\n\t"
        "cset %w1, ne"
        : "=r"(v), "=r"(ok) :: "cc"
    );
    *out = v;
    return (int)ok;
}

static inline int arm_rndrrs(uint64_t *out) {
    uint64_t v;
    uint32_t ok;
    __asm__ __volatile__(
        "mrs %0, s3_3_c2_c4_1\n\t"
        "cset %w1, ne"
        : "=r"(v), "=r"(ok) :: "cc"
    );
    *out = v;
    return (int)ok;
}
#else
static inline uint64_t read_cntvct(void) { return mach_absolute_time(); }
static inline int arm_rndr(uint64_t *out) { (void)out; return 0; }
static inline int arm_rndrrs(uint64_t *out) { (void)out; return 0; }
#endif

static int has_arm_feat_rng(void) {
    int val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname("hw.optional.arm.FEAT_RNG", &val, &len, NULL, 0) == 0) return val != 0;
    return 0;
}

typedef struct { volatile uint64_t counter; volatile int stop; } race_state;
static void *race_spinner(void *arg) {
    race_state *rs = (race_state *)arg;
    while (!rs->stop) rs->counter += 1ULL;
    return NULL;
}

int main(int argc, char **argv) {
    mach_timebase_info(&g_tb);
    const char *outdir = (argc > 1) ? argv[1] : "./raw_mac";
    mkdir(outdir, 0755);

    int feat_rng = has_arm_feat_rng();
    char chip[128] = "unknown";
    size_t clen = sizeof(chip);
    sysctlbyname("machdep.cpu.brand_string", chip, &clen, NULL, 0);
    char host[128] = "mac";
    gethostname(host, sizeof(host) - 1);

    char meta_path[512];
    snprintf(meta_path, sizeof(meta_path), "%s/mac_harvest_meta.json", outdir);
    FILE *mf = fopen(meta_path, "w");
    if (!mf) { perror("fopen meta"); return 1; }

    fprintf(mf, "{\n  \"platform\": \"macos_arm64\",\n  \"hostname\": \"%s\",\n  \"chip\": \"%s\",\n  \"feat_rng\": %s,\n  \"target_bytes\": %lu,\n  \"sources\": [\n",
            host, chip, feat_rng ? "true" : "false", TARGET_BYTES);

    uint8_t *buf = (uint8_t *)malloc(TARGET_BYTES * WHITEN_RATIO);
    uint8_t *wbuf = (uint8_t *)malloc(TARGET_BYTES);
    int first = 1;

    #define EMIT_MAC(NAME, KIND, SUP, BYTES, EL_NS, WBYTES, NOTE) do { \
        if (!first) fprintf(mf, ",\n"); first = 0; \
        double sec = (double)(EL_NS) / 1e9; \
        double mbps = (sec > 0.0 && (BYTES) > 0) ? ((double)(BYTES)/1048576.0)/sec : 0.0; \
        double nsw = ((BYTES) > 0) ? (double)(EL_NS)/((double)(BYTES)/(double)(WBYTES)) : 0.0; \
        fprintf(mf, "    {\"name\": \"%s\", \"kind\": \"%s\", \"supported\": %s, \"n_bytes\": %lu, \"elapsed_ms\": %.3f, \"mb_per_s\": %.3f, \"ns_per_word\": %.2f, \"note\": \"%s\"}", \
                (NAME), (KIND), (SUP)?"true":"false", (unsigned long)(BYTES), sec*1000.0, mbps, nsw, (NOTE)); \
        printf("[mac] %-28s supported=%d bytes=%lu time=%.2fms rate=%.2f MB/s\n", (NAME), (SUP), (unsigned long)(BYTES), sec*1000.0, mbps); \
    } while (0)

    /* 1. ARM64 FEAT_RNG RNDR & RNDRRS (Apple Silicon TRNG if exposed to EL0) */
    if (feat_rng) {
        uint64_t t0 = now_ns();
        unsigned long retries = 0;
        for (size_t i = 0; i < TARGET_BYTES; i += 8) {
            uint64_t v = 0;
            while (!arm_rndr(&v)) retries++;
            memcpy(buf + i, &v, 8);
        }
        uint64_t el = now_ns() - t0;
        write_bin(outdir, "mac_arm_rndr", buf, TARGET_BYTES);
        char note[96]; snprintf(note, sizeof(note), "FEAT_RNG=1 s3_3_c2_c4_0 retries=%lu", retries);
        EMIT_MAC("mac_arm_rndr", "hardware_trng_drbg", 1, TARGET_BYTES, el, 8, note);

        t0 = now_ns(); retries = 0;
        for (size_t i = 0; i < TARGET_BYTES; i += 8) {
            uint64_t v = 0;
            while (!arm_rndrrs(&v)) retries++;
            memcpy(buf + i, &v, 8);
        }
        el = now_ns() - t0;
        write_bin(outdir, "mac_arm_rndrrs", buf, TARGET_BYTES);
        snprintf(note, sizeof(note), "FEAT_RNG=1 s3_3_c2_c4_1 retries=%lu", retries);
        EMIT_MAC("mac_arm_rndrrs", "hardware_trng_raw", 1, TARGET_BYTES, el, 8, note);
    } else {
        EMIT_MAC("mac_arm_rndr", "hardware_trng_drbg", 0, 0, 0, 8, "hw.optional.arm.FEAT_RNG=0 on this silicon");
        EMIT_MAC("mac_arm_rndrrs", "hardware_trng_raw", 0, 0, 0, 8, "hw.optional.arm.FEAT_RNG=0 on this silicon");
    }

    /* 2. SecRandomCopyBytes (Apple Secure Enclave / corecrypto Fortuna CSPRNG) */
    {
        uint64_t t0 = now_ns();
        int rc = SecRandomCopyBytes(kSecRandomDefault, TARGET_BYTES, buf);
        uint64_t el = now_ns() - t0;
        if (rc == errSecSuccess) {
            write_bin(outdir, "mac_secrandom", buf, TARGET_BYTES);
            EMIT_MAC("mac_secrandom", "os_csprng", 1, TARGET_BYTES, el, 8, "SecRandomCopyBytes (corecrypto/SEP)");
        } else {
            EMIT_MAC("mac_secrandom", "os_csprng", 0, 0, 0, 8, "SecRandomCopyBytes failed");
        }
    }

    /* 3. CNTVCT_EL0 pure-timing jitter over 128KB L1/L2 cache-bounce workload (no PRNG/data bits mixed in) */
    {
        size_t total_raw = TARGET_BYTES * WHITEN_RATIO;
        const size_t arena_n = 16384; /* 128 KB — spans L1/L2 boundary */
        uint64_t *arena = (uint64_t *)malloc(arena_n * sizeof(uint64_t));
        for (size_t i = 0; i < arena_n; i++) arena[i] = i * 6364136223846793005ULL + 1ULL;
        size_t idx = 0;
        uint64_t t0 = now_ns();
        uint64_t prev = read_cntvct();
        for (size_t i = 0; i < total_raw; i++) {
            uint8_t byte_val = 0;
            for (int b = 0; b < 8; b++) {
                for (int k = 0; k < 32; k++) {
                    idx = (idx + arena[idx & (arena_n - 1)] + 97ULL) & (arena_n - 1);
                    arena[idx] ^= (uint64_t)k;
                }
                uint64_t cur = read_cntvct();
                uint64_t d = cur - prev;
                prev = cur;
                uint64_t mix = d ^ (d >> 1) ^ (d >> 2) ^ (d >> 3) ^ (d >> 5);
                byte_val = (uint8_t)((byte_val << 1) | (uint8_t)__builtin_parityll(mix));
            }
            buf[i] = byte_val;
        }
        uint64_t el_raw = now_ns() - t0;
        free(arena);
        write_bin(outdir, "mac_cntvct_jitter_raw", buf, TARGET_BYTES);
        EMIT_MAC("mac_cntvct_jitter_raw", "cpu_jitter_raw", 1, TARGET_BYTES, el_raw / WHITEN_RATIO, 1, "Pure CNTVCT_EL0 timing delta parity (32-step L1/L2 load)");

        uint64_t tw0 = now_ns();
        sha256_whiten(buf, total_raw, wbuf, TARGET_BYTES);
        uint64_t el_w = el_raw + (now_ns() - tw0);
        write_bin(outdir, "mac_cntvct_jitter_whitened", wbuf, TARGET_BYTES);
        EMIT_MAC("mac_cntvct_jitter_whitened", "cpu_jitter_sha256", 1, TARGET_BYTES, el_w, 1, "SHA-256 4:1 conditioned pure CNTVCT_EL0 jitter");
    }

    /* 4. Multi-core Apple Silicon atomic/cache-coherency race jitter */
    {
        size_t total_raw = TARGET_BYTES * WHITEN_RATIO;
        race_state rs = {0, 0};
        pthread_t t1, t2;
        pthread_create(&t1, NULL, race_spinner, &rs);
        pthread_create(&t2, NULL, race_spinner, &rs);
        usleep(2000);
        uint64_t t0 = now_ns();
        uint64_t prev = rs.counter;
        for (size_t i = 0; i < total_raw; i++) {
            uint8_t byte_val = 0;
            for (int b = 0; b < 8; b++) {
                volatile int spin = 0;
                for (int k = 0; k < 28; k++) spin += k;
                (void)spin;
                uint64_t cur = rs.counter;
                uint64_t d = cur - prev;
                prev = cur;
                byte_val = (uint8_t)((byte_val << 1) | ((d ^ (d >> 1)) & 1ULL));
            }
            buf[i] = byte_val;
        }
        uint64_t el_raw = now_ns() - t0;
        rs.stop = 1; pthread_join(t1, NULL); pthread_join(t2, NULL);
        write_bin(outdir, "mac_core_race_raw", buf, TARGET_BYTES);
        EMIT_MAC("mac_core_race_raw", "multicore_race_raw", 1, TARGET_BYTES, el_raw / WHITEN_RATIO, 1, "2-pthread shared counter race LSB");

        uint64_t tw0 = now_ns();
        sha256_whiten(buf, total_raw, wbuf, TARGET_BYTES);
        uint64_t el_w = el_raw + (now_ns() - tw0);
        write_bin(outdir, "mac_core_race_whitened", wbuf, TARGET_BYTES);
        EMIT_MAC("mac_core_race_whitened", "multicore_race_sha256", 1, TARGET_BYTES, el_w, 1, "SHA-256 4:1 conditioned 2-pthread race");
    }

    fprintf(mf, "\n  ]\n}\n");
    fclose(mf);
    free(buf);
    free(wbuf);
    return 0;
}
