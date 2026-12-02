#!/usr/bin/env bash

set -euo pipefail

source "$(dirname "$0")/common.sh"

check_env

VARIANT="${VARIANT:-hip_v1}"
BIN="${BIN:-.build/Copy2d.exe}"
SIZES="${SIZES:-1024}"


for n in $SIZES; do
    M=$n; N=$n
    bytes=$((2 * n * n * 4))
    echo "Mesure : taille=${M}x${N}..."
    profile_case copy2d "$VARIANT" "${M}x${N}" "$bytes" 0 "$BIN" "$M" "$N"
done

echo "Done ! Results saved in $OUT_ROOT"