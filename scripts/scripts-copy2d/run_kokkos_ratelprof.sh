#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "$0")/../common_ratelprof.sh"

check_ratelprof_env

BIN="${BIN:-build/Copy2d_kokkos.exe}"
VARIANTS="${VARIANTS:-kokkos_v1_baseline kokkos_v2_uncoalesced kokkos_v3_flat}"
SIZES="${SIZES:-1024 4096 8192 16384}"

for variant in $VARIANTS; do
    for n in $SIZES; do
        profile_ratelprof_case copy2d "$variant" "${n}x${n}" "$BIN" "$n" "$n" "$variant"
    done
done

echo "Done ! Results saved in $OUT_ROOT"