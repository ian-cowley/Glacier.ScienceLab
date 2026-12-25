#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$DIR/../raw_mac}"
mkdir -p "$OUT"

echo "[mac] Compiling mac_quantum_entropy.c for $(uname -m)..."
clang -O2 -Wall -Wextra -framework Security -pthread -lm "$DIR/mac_quantum_entropy.c" -o "$DIR/mac_quantum_entropy"

echo "[mac] Running Apple Silicon hardware & jitter entropy harvest..."
"$DIR/mac_quantum_entropy" "$OUT"

echo "[mac] Done. Files written to: $OUT"
ls -lh "$OUT"
echo "[mac] Next: copy $OUT/*.bin and $OUT/mac_harvest_meta.json into project_shannon/raw/ and re-run shannon_gauntlet.py"
