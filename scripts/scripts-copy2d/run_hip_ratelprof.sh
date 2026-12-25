#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "$0")/../common_ratelprof.sh"

check_ratelprof_env

BIN="${BIN:-build/Copy2d_hip.exe}"
VARIANTS="${VARIANTS:-hip_v1_baseline hip_v2_uncoalesced hip_v3_vec4}"
SIZES="${SIZES:-1024 4096 8192 16384}"

for variant in $VARIANTS; do
    for n in $SIZES; do
        profile_ratelprof_case copy2d "$variant" "${n}x${n}" "$BIN" "$n" "$n" "$variant"
    done
done

echo "Done ! Results saved in $OUT_ROOT"