#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$DIR/../raw_mac}"
mkdir -p "$OUT"

echo "[mac] Compiling mac_quantum_entropy.c for $(uname -m)..."
clang -O2 -Wall -Wextra -framework Security -pthread -lm "$DIR/mac_quantum_entropy.c" -o "$DIR/mac_quantum_entropy"

echo "[mac] Running Apple Silicon CPU & CSPRNG entropy harvest..."
"$DIR/mac_quantum_entropy" "$OUT"

echo "[mac] Compiling mac_metal_gpu_entropy.m (Metal 4 UMA GPU atomic race)..."
clang -O2 -fobjc-arc -Wall -Wextra -framework Metal -framework Foundation "$DIR/mac_metal_gpu_entropy.m" -o "$DIR/mac_metal_gpu_entropy"

echo "[mac] Running Apple M6 Metal GPU atomic-race entropy harvest..."
"$DIR/mac_metal_gpu_entropy" "$OUT"

echo "[mac] Done. Files written to: $OUT"
ls -lh "$OUT"
