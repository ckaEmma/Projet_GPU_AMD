#!/usr/bin/env bash

export PATH="$HOME/.local/lua51/bin:$HOME/.local/ratelprof/bin:$PATH"
export OMP_TARGET_OFFLOAD="${OMP_TARGET_OFFLOAD:-MANDATORY}"

OUT_ROOT="${OUT_ROOT:-results_ratelprof}"
REPEAT="${REPEAT:-5}"

log() { echo "[$(date +%H:%M:%S)] $*" >&2; }

check_ratelprof_env() {
    command -v ratelprof >/dev/null || { log "ERREUR : ratelprof introuvable"; exit 1; }
    mkdir -p "$OUT_ROOT"
}

profile_ratelprof_case() {
    local app="$1" variant="$2" label="$3" bin="$4"
    shift 4
    local abs_bin dir rdir rep t0 t1
    abs_bin="$(realpath "$bin")"
    dir="$OUT_ROOT/$app/$variant/$label"
    mkdir -p "$dir" && rm -f "$dir/ratelprof_wall_ns.txt"

    log "== RATELProf $app [$variant] / $label =="
    for i in $(seq 1 "$REPEAT"); do
        rdir="$dir/run_$i"
        mkdir -p "$rdir" && rm -f "$rdir"/*.rprof-rep

        t0=$(date +%s%N)
        (cd "$rdir" && ratelprof profile -o profile.rprof-rep -- "$abs_bin" "$@") \
            > "$rdir/app.log" 2> "$rdir/ratelprof.err"
        t1=$(date +%s%N)
        echo $((t1 - t0)) >> "$dir/ratelprof_wall_ns.txt"

        rep=$(find "$rdir" -maxdepth 1 -name "*.rprof-rep" | head -n 1 || true)
        [[ -n "$rep" ]] && ratelprof summarize "$rep" > "$rdir/summarize.txt" 2>&1 \
            || log "ATTENTION : rapport absent ou summarize échoué ($rdir)"
    done
}