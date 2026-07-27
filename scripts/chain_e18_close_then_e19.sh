#!/usr/bin/env bash
# Wait for the last E18 evaluation to finish, close E18, then start E19.
#
# The two must not overlap: cudnn.benchmark makes kernel selection sensitive to
# device contention, and the E19 pre-specification requires one run per GPU.
# So this waits for the device to go quiet rather than racing for it.
#
#   nohup bash scripts/chain_e18_close_then_e19.sh > logs/chain.log 2>&1 &
set -euo pipefail

PAPER=/home/laura/02ImproveData/paper
PY=/home/laura/miniconda3/envs/rrtn/bin/python
LOG="$PAPER/logs/chain_e18_e19.log"
cd "$PAPER"

say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "chain started; waiting for the E18 evaluation to release the GPU"

# --- 1. wait for the device to go quiet -------------------------------------
quiet=0
while true; do
    busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    if [ "$busy" -eq 0 ]; then
        quiet=$((quiet + 1))
        # Two consecutive quiet minutes: a single sample can land between the
        # evaluation of one cell and the next.
        [ "$quiet" -ge 2 ] && break
    else
        [ "$quiet" -gt 0 ] && say "GPU busy again ($busy proc); resetting the quiet counter"
        quiet=0
    fi
    sleep 60
done
say "GPU quiet for 2 minutes — closing E18"

# --- 2. close E18 -----------------------------------------------------------
if $PY scripts/batch_matrix_seeds.py --analyze >>"$LOG" 2>&1; then
    say "batch_matrix_seeds --analyze rc=0"
else
    rc=$?
    say "ABORT: batch_matrix_seeds --analyze rc=$rc"
    exit "$rc"
fi

test -s data/AL_matriz_semillas.csv
cells=$(tail -n +2 data/AL_matriz_semillas.csv | cut -d, -f1-3 | sort -u | wc -l)
say "matrix now holds $cells architecture x generator x seed cells"

# Freeze the inputs the manuscript quotes, so the tables cannot drift from them.
test -s data/AL_matriz_semillas_resumen.csv
sha256sum data/AL_matriz_semillas.csv data/AL_matriz_semillas_resumen.csv \
    > data/AL_matriz_semillas.sha256
cat data/AL_matriz_semillas.sha256 >>"$LOG"

# --- 3. regenerate the table from the frozen file ---------------------------
$PY scripts/make_noisefloor_table.py --write >>"$LOG" 2>&1
say "tab:noisefloor and generated macros regenerated from the CSV"
$PY scripts/make_noisefloor_table.py --check >>"$LOG" 2>&1
$PY scripts/make_noisefloor_table.py --json > data/noisefloor.json 2>>"$LOG"

(cd elsarticle && latexmk -pdf -interaction=nonstopmode articulo.tex >>"$LOG" 2>&1)
say "manuscript recompiled: $(pdfinfo elsarticle/articulo.pdf 2>/dev/null | grep -o 'Pages:.*')"

# --- 4. start E19 -----------------------------------------------------------
if [ "$cells" -lt 27 ]; then
    say "REFUSING to start E19: only $cells/27 cells present, so E18 is not closed."
    exit 1
fi
say "starting E19 (3 seeds x 2 arms). Each arm is certified before it trains."
if $PY scripts/e19_prefix_vs_window.py --run --seeds 2021 7 424242 >>"$LOG" 2>&1; then
    say "E19 training launcher finished rc=0; evaluation and closeout remain separate"
else
    rc=$?
    say "E19 training launcher failed rc=$rc"
    exit "$rc"
fi
