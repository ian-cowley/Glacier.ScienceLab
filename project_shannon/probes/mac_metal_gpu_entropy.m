/*
 * PROJECT SHANNON — Apple Silicon M6 Metal 4 Zero-Seed Inter-Core Threadgroup Race Entropy Probe
 * Compiles with: clang -O2 -fobjc-arc -framework Metal -framework Foundation mac_metal_gpu_entropy.m -o mac_metal_gpu_entropy
 *
 * ZERO SIMD-COALESCING / ZERO SEED:
 * Dispatches 512 independent threadgroups x 1 thread per threadgroup (TPB=1) racing asynchronously
 * across Apple M6's 12 separate GPU cores. Counter is ALWAYS reset to 0 before every dispatch,
 * and NO round_id or PRNG seed is passed into the shader.
 * Each threadgroup runs 16 rounds of scattered read-only UMA scratch accesses and records its
 * physical arrival slot parity: arrival_bits[slot] = (uchar)(tgid & 1u).
 *
 * 512 threadgroups x 16 iterations = 8,192 bits = 1,024 bytes per dispatch.
 * 512 dispatches = 524,288 raw bytes -> writes 128 KB raw + 128 KB 4:1 SHA-256 whitened.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>

#define TARGET_BYTES 131072UL
#define WHITEN_RATIO 4UL
#define GROUPS 512U
#define TPB 1U
#define ITERS 16U
#define BITS_PER_DISPATCH (GROUPS * ITERS)          /* 8,192 bits */
#define BYTES_PER_DISPATCH (BITS_PER_DISPATCH / 8U) /* 1,024 bytes */
#define DISPATCHES 512U                             /* 512 * 1,024 = 524,288 raw bytes */
#define SCRATCH_LEN 4096U

static mach_timebase_info_data_t g_tb;
static uint64_t now_ns(void) {
    return (mach_absolute_time() * g_tb.numer) / g_tb.denom;
}

static void sha256_whiten(const uint8_t *raw, size_t raw_len, uint8_t *out, size_t out_len) {
    size_t chunk = (raw_len * 32UL) / out_len;
    if (chunk < 32) chunk = 32;
    size_t produced = 0, pos = 0;
    while (produced < out_len && pos + chunk <= raw_len) {
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256(raw + pos, (CC_LONG)chunk, digest);
        size_t take = out_len - produced;
        if (take > 32) take = 32;
        memcpy(out + produced, digest, take);
        produced += take;
        pos += chunk;
    }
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

static NSString *const kRaceShaderSource = @
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void intercore_arrival_race(\n"
    "    device atomic_uint *counter [[buffer(0)]],\n"
    "    device uchar *arrival_bits [[buffer(1)]],\n"
    "    const device uint *scratch [[buffer(2)]],\n"
    "    uint tgid [[threadgroup_position_in_grid]])\n"
    "{\n"
    "    uint idx = tgid & 4095u;\n"
    "    uint acc = 0u;\n"
    "    for (uint r = 0u; r < 16u; r++) {\n"
    "        // Scattered read-only UMA traffic creates real cross-core cache/fabric contention\n"
    "        idx = (idx * 2246822519u + scratch[idx & 4095u] + r) & 4095u;\n"
    "        acc ^= scratch[idx];\n"
    "        uint slot = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);\n"
    "        arrival_bits[slot] = (uchar)((tgid ^ (acc & 0u)) & 1u);\n"
    "    }\n"
    "}\n";

static void append_meta(const char *outdir, NSArray<NSDictionary *> *newRecs) {
    NSString *metaPath = [NSString stringWithFormat:@"%s/mac_harvest_meta.json", outdir];
    NSData *raw = [NSData dataWithContentsOfFile:metaPath];
    if (!raw) return;
    NSError *err = nil;
    NSMutableDictionary *meta = [NSJSONSerialization JSONObjectWithData:raw
                                                              options:NSJSONReadingMutableContainers
                                                                error:&err];
    if (!meta || err) return;
    NSMutableArray *sources = [meta[@"sources"] mutableCopy];
    if (!sources) sources = [NSMutableArray array];
    [sources addObjectsFromArray:newRecs];
    meta[@"sources"] = sources;
    NSData *out = [NSJSONSerialization dataWithJSONObject:meta
                                                  options:NSJSONWritingPrettyPrinted
                                                    error:&err];
    if (out && !err) [out writeToFile:metaPath atomically:YES];
}

int main(int argc, char **argv) {
    @autoreleasepool {
        mach_timebase_info(&g_tb);
        const char *outdir = (argc > 1) ? argv[1] : "./raw_mac";

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "[mac-metal] No Metal device available; skipping GPU race probe.\n");
            append_meta(outdir, @[@{
                @"name": @"mac_metal_gpu_race_raw",
                @"kind": @"gpu_atomic_race_raw",
                @"supported": @NO,
                @"n_bytes": @0,
                @"elapsed_ms": @0.0,
                @"mb_per_s": @0.0,
                @"ns_per_word": @0.0,
                @"note": @"MTLCreateSystemDefaultDevice() returned nil"
            }]);
            return 0;
        }

        NSString *devName = [device name];
        printf("[mac-metal] Device: %s (unified=%d, zero-seed TPB=1 GROUPS=%u ITERS=%u)\n",
               [devName UTF8String], [device hasUnifiedMemory], GROUPS, ITERS);

        NSError *err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kRaceShaderSource options:nil error:&err];
        if (!lib || err) {
            const char *msg = err ? [[err localizedDescription] UTF8String] : "unknown compile error";
            fprintf(stderr, "[mac-metal] Shader compile failed: %s\n", msg);
            return 0;
        }

        id<MTLFunction> fn = [lib newFunctionWithName:@"intercore_arrival_race"];
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso || err) {
            const char *msg = err ? [[err localizedDescription] UTF8String] : "pipeline error";
            fprintf(stderr, "[mac-metal] Pipeline creation failed: %s\n", msg);
            return 0;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> counterBuf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bitsBuf = [device newBufferWithLength:BITS_PER_DISPATCH options:MTLResourceStorageModeShared];
        id<MTLBuffer> scratchBuf = [device newBufferWithLength:SCRATCH_LEN * sizeof(uint32_t) options:MTLResourceStorageModeShared];

        uint32_t *sc = (uint32_t *)[scratchBuf contents];
        uint32_t sv = 0x9E3779B9u;
        for (uint32_t i = 0; i < SCRATCH_LEN; i++) {
            sv = sv * 1664525u + 1013904223u;
            sc[i] = sv;
        }

        uint8_t *rawAll = (uint8_t *)malloc(TARGET_BYTES * WHITEN_RATIO);
        uint8_t *whitened = (uint8_t *)malloc(TARGET_BYTES);
        uint8_t *d0bits = (uint8_t *)malloc(BITS_PER_DISPATCH);
        uint8_t *d1bits = (uint8_t *)malloc(BITS_PER_DISPATCH);
        if (!rawAll || !whitened || !d0bits || !d1bits) return 1;

        /* Warmup dispatch */
        {
            *(uint32_t *)[counterBuf contents] = 0u;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:counterBuf offset:0 atIndex:0];
            [enc setBuffer:bitsBuf offset:0 atIndex:1];
            [enc setBuffer:scratchBuf offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(TPB, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        uint64_t t0 = now_ns();
        for (uint32_t d = 0; d < DISPATCHES; d++) {
            @autoreleasepool {
                *(uint32_t *)[counterBuf contents] = 0u; /* ALWAYS reset to 0 — zero seed */
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:counterBuf offset:0 atIndex:0];
                [enc setBuffer:bitsBuf offset:0 atIndex:1];
                [enc setBuffer:scratchBuf offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(GROUPS, 1, 1) threadsPerThreadgroup:MTLSizeMake(TPB, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];

                const uint8_t *bptr = (const uint8_t *)[bitsBuf contents];
                if (d == 0) memcpy(d0bits, bptr, BITS_PER_DISPATCH);
                if (d == 1) memcpy(d1bits, bptr, BITS_PER_DISPATCH);

                size_t byteOff = (size_t)d * BYTES_PER_DISPATCH;
                for (uint32_t i = 0; i < BYTES_PER_DISPATCH; i++) {
                    uint8_t bv = 0;
                    for (int bit = 0; bit < 8; bit++) {
                        bv = (uint8_t)((bv << 1) | (bptr[i * 8 + bit] & 1u));
                    }
                    rawAll[byteOff + i] = bv;
                }
            }
        }
        uint64_t elRaw = now_ns() - t0;

        unsigned long diffBits = 0;
        for (uint32_t i = 0; i < BITS_PER_DISPATCH; i++) {
            if ((d0bits[i] & 1u) != (d1bits[i] & 1u)) diffBits++;
        }
        double diffFrac = (double)diffBits / (double)BITS_PER_DISPATCH;
        printf("[mac-metal] dispatch0_vs_1_bit_diff = %.4f (%lu / %u bits)\n",
               diffFrac, diffBits, BITS_PER_DISPATCH);

        write_bin(outdir, "mac_metal_gpu_race_raw", rawAll, TARGET_BYTES);
        double secRaw = ((double)elRaw / (double)WHITEN_RATIO) / 1e9;
        double mbpsRaw = ((double)TARGET_BYTES / 1048576.0) / (secRaw > 0 ? secRaw : 1e-9);
        double nswRaw = ((double)elRaw / (double)WHITEN_RATIO) / (double)TARGET_BYTES;
        printf("[mac-metal] %-28s supported=1 bytes=%lu time=%.2fms rate=%.2f MB/s\n",
               "mac_metal_gpu_race_raw", TARGET_BYTES, secRaw * 1000.0, mbpsRaw);

        uint64_t tw0 = now_ns();
        sha256_whiten(rawAll, TARGET_BYTES * WHITEN_RATIO, whitened, TARGET_BYTES);
        uint64_t elW = elRaw + (now_ns() - tw0);
        write_bin(outdir, "mac_metal_gpu_race_whitened", whitened, TARGET_BYTES);
        double secW = (double)elW / 1e9;
        double mbpsW = ((double)TARGET_BYTES / 1048576.0) / (secW > 0 ? secW : 1e-9);
        double nswW = (double)elW / (double)TARGET_BYTES;
        printf("[mac-metal] %-28s supported=1 bytes=%lu time=%.2fms rate=%.2f MB/s\n",
               "mac_metal_gpu_race_whitened", TARGET_BYTES, secW * 1000.0, mbpsW);

        append_meta(outdir, @[
            @{
                @"name": @"mac_metal_gpu_race_raw",
                @"kind": @"gpu_atomic_race_raw",
                @"supported": @YES,
                @"n_bytes": @(TARGET_BYTES),
                @"elapsed_ms": @(round(secRaw * 1e6) / 1000.0),
                @"mb_per_s": @(round(mbpsRaw * 1000.0) / 1000.0),
                @"ns_per_word": @(round(nswRaw * 100.0) / 100.0),
                @"note": [NSString stringWithFormat:@"%@ zero-seed 512x1 inter-core arrival race d0vs1_diff=%.4f", devName, diffFrac]
            },
            @{
                @"name": @"mac_metal_gpu_race_whitened",
                @"kind": @"gpu_atomic_race_sha256",
                @"supported": @YES,
                @"n_bytes": @(TARGET_BYTES),
                @"elapsed_ms": @(round(secW * 1e6) / 1000.0),
                @"mb_per_s": @(round(mbpsW * 1000.0) / 1000.0),
                @"ns_per_word": @(round(nswW * 100.0) / 100.0),
                @"note": [NSString stringWithFormat:@"SHA-256 4:1 conditioned %@ zero-seed arrival race d0vs1_diff=%.4f", devName, diffFrac]
            }
        ]);

        free(rawAll);
        free(whitened);
        free(d0bits);
        free(d1bits);
    }
    return 0;
}
