#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CSV_FILE="${SCRIPT_DIR}/scripts-copy2d/results_copy2d.csv"

echo "Size,Bytes,AverageNs,BW_GBs" > "$CSV_FILE"

for n in 2048 4096 8192 16384 32768 ; do
    echo "Mesure : taille=${n}x${n}..."

    rocprof --stats -o /tmp/roc_out.csv \
        "${PROJECT_DIR}/build/Copy2d.exe" gpu "$n" "$n" > /dev/null

    # TODO: Je dois penser à vérifier que AverageNs est à la 5e colonne (head -n 2 /tmp/roc_out.stats.csv)
    avg_ns=$(awk -F',' '/copy2d/ {print $5; exit}' /tmp/roc_out.stats.csv)
    bytes=$((2 * n * n * 4))
    bw=$(awk -v b="$bytes" -v t="$avg_ns" 'BEGIN {printf "%.2f", b / t}')

    echo "$n,$bytes,$avg_ns,$bw" >> "$CSV_FILE"
done

echo "Done ! Results saved in $CSV_FILE"