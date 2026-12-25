#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "$0")/../common_ratelprof.sh"

check_ratelprof_env

BIN="${BIN:-build/Copy2d_omp.exe}"
VARIANTS="${VARIANTS:-omp_v1_strided omp_v2_collapse omp_v3_data}"
SIZES="${SIZES:-1024 4096 8192 16384}"

for variant in $VARIANTS; do
    for n in $SIZES; do
        profile_ratelprof_case copy2d "$variant" "${n}x${n}" "$BIN" "$n" "$n" "$variant"
    done
done

echo "Done ! Results saved in $OUT_ROOT"