#!/usr/bin/env bash

set -euo pipefail

export PATH="$PATH:/opt/rocm/bin"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"

OUT_ROOT="${OUT_ROOT:-results}"
REPEAT="${REPEAT:-5}"
PEAK_BW_GBS="${PEAK_BW_GBS:-0}"
PEAK_GFLOPS="${PEAK_GFLOPS:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

COUNTER_GROUPS=(
    "GRBM_GUI_ACTIVE GRBM_COUNT" #taux d'utilisation global du GPU
    "SQ_WAVES SQ_WAVE_CYCLES"   #mesure de l'occupation et des blocage
    "FETCH_SIZE WRITE_SIZE" #volume réel lu et écrit en mémoire VRAM
    "TCC_MISS" #défauts de cache L2
)

log() { echo "[$(date +%H:%M:%S)] $*" >&2; } #Pour suivre l'avancement du job en temps réél dans les logs SLURM

check_env() {
    command -v rocprofv3 >/dev/null || { echo "rocprofv3 introuvable" >&2; exit 1; }
    command -v rocpd >/dev/null || { echo "rocpd introuvable" >&2; exit 1; }
}

save_context() {
    local dir="$1"
    mkdir -p "$dir"
    {
        echo "date: $(date -Is)"
        echo "host: $(hostname)"
        echo "rocm: $(cat /opt/rocm/.info/version 2>/dev/null || echo unknown)"
        echo "rocprofv3: $(command -v rocprofv3)"
    } > "$dir/context.txt"
    rocminfo > "$dir/rocminfo.txt" 2>&1 || true
    rocprofv3 --list-avail > "$dir/counters_available.txt" 2>&1 || true
}

convert_db() {
    #local dir="$1" convert_db
    while IFS= read -r db; do
        (cd "$(dirname "$db")" && rocpd convert -i "$db" --output-format csv) >&2
    done < <(find "$dir" -name '*_results.db')
}

#Chonométrage de l'exécution du binaire sans profileur
run_baseline() {
    local dir="$1"; shift 2
    mkdir -p "$dir"
    rm -f "$dir/wall_us.txt"
    for _ in $(seq 1 "$REPEAT"); do
        local t0 t1
        t0=$(date +%s%N)
        "$@" > /dev/null
        t1=$(date +%s%N)
        echo $((t1 - t0)) >> "$dir/wall_ns.txt"
    done    
}

run_trace() {
    local dir="$1"; shift 2
    mkdir -p "$dir"
    for i in $(seq 1 "$REPEAT"); do
        local rdir="$dir/run_$i"
        mkdir -p "$rdir"
        rocprofv3 --kernel-trace --memory-copy-trace --hip-runtime-trace \
            -S --summary-output-file summary \
            --output-format rocpd -d "$rdir" -o trace -- "$@" > /dev/null
    done
    convert_db "$dir"
}

run_counters() {
    local dir="$1"; shift 2
    local g n=0
    for g in "${COUNTER_GROUPS[@]}"; do
        n=$((n + 1))
        local gdir="$dir/pmc_$n"
        mkdir -p "$gdir"
        echo "$g" > "$gdir/group.txt"
        # shellcheck disable=SC2086
        rocprofv3 --pmc $g --output-format rocpd -d "$gdir" -o pmc -- "$@" > /dev/null \
            || log "groupe '$g' refusé (compteur absent ou trop de compteurs)"
    done
    convert_db "$dir"
}

profile_case() {
    local app="$1" variant="$2" cfg="$3" bytes="$4" flops="$5"; shift 5
    local dir="$OUT_ROOT/$app/$variant/$cfg"
    log "== $app [$variant] / $cfg (octets=$bytes, flops=$flops) =="
    save_context "$dir"
    echo "bytes=$bytes flops=$flops" > "$dir/meta.txt"
    run_baseline "$dir/baseline" -- "$@"
    run_trace "$dir/trace" -- "$@"
    run_counters "$dir/counters" -- "$@"
}