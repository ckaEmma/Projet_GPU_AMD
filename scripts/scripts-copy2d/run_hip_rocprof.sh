#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "$0")/../common_rocprof.sh"

check_env

VARIANTS="${VARIANTS:-hip_v1_baseline hip_v2_uncoalesced hip_v3_vec4}"
BIN="${BIN:-build/Copy2d_hip.exe}"
SIZES="${SIZES:-1024 4096 8192 16384}"

for variant in $VARIANTS; do
    for n in $SIZES; do
        M=$n; N=$n
        bytes=$((2 * n * n * 4))
        echo "Mesure : taille=${M}x${N}..."
        profile_case copy2d "$variant" "${M}x${N}" "$bytes" 0 "$BIN" "$M" "$N" "$variant"
    done
done

echo "Done ! Results saved in $OUT_ROOT"