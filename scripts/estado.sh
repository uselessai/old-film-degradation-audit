#!/usr/bin/env bash
# One-screen status of whatever the machine is currently doing.
#
#   bash scripts/estado.sh          # print once
#   bash scripts/estado.sh -w       # refresh every 30 s until interrupted
#
# Reads only; starts nothing and stops nothing.
set -uo pipefail

FAIR=/home/laura/02ImproveData/metricas/fair_eval
PAPER=/home/laura/02ImproveData/paper

estado() {
    printf '\n\033[1m== %s ==\033[0m\n' "$(date '+%H:%M:%S')"

    # -- GPU ---------------------------------------------------------------
    local util mem procs
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader 2>/dev/null)
    mem=$(nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null)
    procs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    if [ "${procs:-0}" -eq 0 ]; then
        printf 'GPU        \033[33mlibre\033[0m — nada corriendo\n'
    else
        printf 'GPU        %s  |  %s  |  %s proceso(s)\n' "$util" "$mem" "$procs"
    fi

    # -- whichever evaluation is live --------------------------------------
    local S
    # Only a staging directory whose process is still alive counts as live: a
    # crashed run leaves its staging behind, and reporting that as "in progress"
    # is exactly the kind of plausible-but-wrong status this project distrusts.
    S=""
    for d in $(ls -dt "$FAIR"/.*staging-* 2>/dev/null); do
        pid="${d##*staging-}"
        if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then S="$d"; break; fi
    done
    if [ -n "${S:-}" ] && [ -d "$S" ]; then
        local n done_arms
        n=$(ls "$S/inference" 2>/dev/null | wc -l)
        printf 'Evaluación %s\n' "$(basename "$S" | sed 's/^\.//; s/\.staging-.*//')"
        printf '           brazos con inferencia: %s/6\n' "$n"
        for a in $(ls "$S/inference" 2>/dev/null); do
            local f
            f=$(find "$S/inference/$a" -name '*.png' 2>/dev/null | wc -l)
            printf '             %-26s %6s frames\n' "$a" "$f"
        done
        local last
        last=$(grep -aviE 'warn|deprecat|^ *$' "$S"/*driver.log 2>/dev/null | tail -1 | cut -c1-96)
        [ -n "$last" ] && printf '           última línea: %s\n' "$last"
    else
        printf 'Evaluación no hay ninguna en curso\n'
    fi

    # -- finished result sets ---------------------------------------------
    for d in "$FAIR"/e19_prefix_vs_window "$FAIR"/e19_prefix_vs_window_strict_v1; do
        if [ -f "$d/e19_descriptive_summary.csv" ]; then
            printf 'Resultado  \033[32m%s\033[0m listo\n' "$(basename "$d")"
        fi
    done

    # -- the manuscript ----------------------------------------------------
    local pdf
    pdf="$PAPER/elsarticle/articulo.pdf"
    if [ -f "$pdf" ]; then
        printf 'Manuscrito %s pp  (compilado %s)\n' \
            "$(pdfinfo "$pdf" 2>/dev/null | awk '/^Pages/{print $2}')" \
            "$(date -r "$pdf" '+%d/%m %H:%M')"
    fi
}

if [ "${1:-}" = "-w" ]; then
    while true; do estado; sleep 30; done
else
    estado
fi
