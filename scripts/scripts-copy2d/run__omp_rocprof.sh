#!/usr/bin/env bash

set -euo pipefail

source "($dirname "$0")/../common_rocprof.sh"

check_env

export OMP_TARGET_OFFLOAD="${OMP_TARGET_OFFLOAD:-MANDATORY}"

VARIANTS="${VARIANTS:-omp_v1_strided omp_v2_collapse omp_v3_data}"
BIN="${BIN:-build/Copy2d_omp.exe}"
SIZES="${SIZES:-1024 4096 8192 16384}"

for variant in $VARIANTS; do
    for n in $SIZES; do
        M=$n; N=$N
        bytes=$((2 * n * n *4))
        echo "Mesure : taille=${M}x{N}..."
        prifile_case copy2d "$variant""${M}x${N}" "$byte" 0 "$BIN" "$M" "$N" "$variant"
    done
done

echo "Done ! Results saved in $OUT_ROOT"