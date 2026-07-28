#!/usr/bin/env bash
# Read-only, fail-closed preflight for the final reproducibility release.
# It never builds, deletes, copies, evaluates, or launches CUDA work.
set -euo pipefail

BASE=${BASE:-/home/laura/02ImproveData}
PAPER=$BASE/paper
RTN=$BASE/zBringing-Old-Films-Back-to-Life
PYTHON=${PYTHON:-/home/laura/miniconda3/envs/rrtn/bin/python}
MODE=${1:---final}

case "$MODE" in
  --static|--final) ;;
  *)
    echo "Usage: $0 [--static|--final]" >&2
    exit 64
    ;;
esac

failures=0

fail() {
  printf '[FAIL] %s\n' "$*" >&2
  failures=$((failures + 1))
}

pass() {
  printf '[PASS] %s\n' "$*"
}

require_file() {
  local path=$1
  if [ -s "$path" ]; then
    pass "file ${path#"$BASE/"}"
  else
    fail "missing or empty file: $path"
  fi
}

require_dir() {
  local path=$1
  if [ -d "$path" ]; then
    pass "directory ${path#"$BASE/"}"
  else
    fail "missing directory: $path"
  fi
}

require_log_marker() {
  local path=$1
  local marker='Reached target iteration 20000. Stopping training.'
  require_file "$path"
  if [ -s "$path" ] && grep -Fq "$marker" "$path"; then
    pass "completion marker ${path#"$BASE/"}"
  else
    fail "training log lacks completion marker: $path"
  fi
}

echo "== Static scientific artefacts =="
for path in \
  "$PAPER/data/AL_matriz_semillas.csv" \
  "$PAPER/data/AL_matriz_semillas_resumen.csv" \
  "$PAPER/data/AL_matriz_semillas.sha256" \
  "$PAPER/data/noisefloor.json" \
  "$PAPER/data/AM_procedencia_peliculas.csv" \
  "$PAPER/data/AM_clip_provenance.csv" \
  "$PAPER/data/literature_search_20260726.md" \
  "$PAPER/elsarticle/generated_numbers.tex" \
  "$PAPER/archive/withdrawn_analyses/README.md"; do
  require_file "$path"
done

echo "== Manuscript =="
for path in \
  "$PAPER/elsarticle/articulo.tex" \
  "$PAPER/elsarticle/articulo.pdf" \
  "$PAPER/elsarticle/supplementary.tex" \
  "$PAPER/elsarticle/supplementary.pdf" \
  "$PAPER/elsarticle/articulo_completo.tex" \
  "$PAPER/elsarticle/articulo_completo.pdf" \
  "$PAPER/elsarticle/graphical_abstract.tex" \
  "$PAPER/elsarticle/graphical_abstract.pdf" \
  "$PAPER/elsarticle/highlights.txt" \
  "$PAPER/elsarticle/refs.bib"; do
  require_file "$path"
done

echo "== treatment_identity 1.0.2 =="
for path in \
  "$PAPER/treatment_identity/pyproject.toml" \
  "$PAPER/treatment_identity/LICENSE" \
  "$PAPER/treatment_identity/README.md" \
  "$PAPER/treatment_identity/selftest.py" \
  "$PAPER/treatment_identity/tests/test_certificate.py" \
  "$PAPER/treatment_identity/tests/test_wheel_install.sh" \
  "$PAPER/treatment_identity/treatment_identity/_version.py" \
  "$PAPER/treatment_identity/treatment_identity/schemas/treatment-certificate-1.0.schema.json"; do
  require_file "$path"
done
certificate_count=$(find "$PAPER/treatment_identity/examples" -type f -name '*.json' | wc -l)
if [ "$certificate_count" -eq 9 ]; then
  pass "9 example certificates"
else
  fail "expected 9 example certificates, found $certificate_count"
fi
if grep -Eq '__version__[[:space:]]*=[[:space:]]*[\"'\'']1\.0\.2[\"'\'']' \
     "$PAPER/treatment_identity/treatment_identity/_version.py"; then
  pass "package version 1.0.2"
else
  fail "treatment_identity source version is not 1.0.2"
fi

echo "== Audited repositories =="
for repo in \
  "$BASE/zBringing-Old-Films-Back-to-Life" \
  "$BASE/zRRTN-old-film-restoration" \
  "$BASE/zMambaOFR" \
  "$BASE/zMgfrOFR"; do
  require_dir "$repo/.git"
  if [ -d "$repo/.git" ]; then
    commit=$(git -C "$repo" rev-parse HEAD 2>/dev/null || true)
    if [[ "$commit" =~ ^[0-9a-f]{40}$ ]]; then
      pass "$(basename "$repo") commit $commit"
    else
      fail "cannot resolve commit for $repo"
    fi
  fi
done

echo "== Release blockers independent of E19 =="
if grep -Eq 'TODO_confirmar_item|TODO_archivo_fuente_no_conservado|TODO_timecode_no_recuperable' \
     "$PAPER/data/AM_procedencia_peliculas.csv" \
     "$PAPER/data/AM_clip_provenance.csv"; then
  fail "archival provenance still contains explicit TODO fields"
else
  pass "archival provenance has no TODO fields"
fi

if [ "$MODE" = "--static" ]; then
  if [ "$failures" -eq 0 ]; then
    echo "[READY-STATIC] static release inputs passed."
    exit 0
  fi
  echo "[NOT-READY-STATIC] $failures failure(s)." >&2
  exit 2
fi

echo "== E19 final campaign =="
if pgrep -fa '[e]19_prefix_vs_window.py --run' >/dev/null; then
  fail "E19 launcher is still running"
else
  pass "E19 launcher is not running"
fi

for seed in 2021 7 424242; do
  for arm in legacy window; do
    name=e19_${arm}_s${seed}
    require_file "$RTN/configs/${name}.yaml"
    require_file "$PAPER/data/e19_certificates/${name}.json"
    require_file "$RTN/OUTPUT/${name}/models/net_G_20000.pth"
    require_log_marker "$PAPER/logs/${name}.log"
  done
done
require_file "$PAPER/data/e19_manifests/gt.json"
require_file "$PAPER/data/e19_manifests/lq.json"

# The strict pass is authoritative: it verifies the weights each arm loaded.
# The earlier non-strict directory was renamed _preliminary_ and must not be
# what a release check validates.
e19_out=$BASE/metricas/fair_eval/e19_prefix_vs_window_strict_v1
for path in \
  "$e19_out/e19_cell_means.csv" \
  "$e19_out/e19_paired_deltas_by_seed.csv" \
  "$e19_out/e19_descriptive_summary.csv" \
  "$e19_out/e19_evaluation_provenance.json" \
  "$e19_out/SHA256SUMS"; do
  require_file "$path"
done

if [ -x "$PYTHON" ] && [ -s "$PAPER/scripts/e19_evaluate.py" ]; then
  if "$PYTHON" "$PAPER/scripts/e19_evaluate.py" --check; then
    pass "E19 deep read-only preflight"
  else
    fail "E19 deep read-only preflight"
  fi
else
  fail "E19 evaluator or Python interpreter unavailable"
fi

if [ "$failures" -eq 0 ]; then
  echo "[READY-FINAL] final release inputs passed."
  exit 0
fi
echo "[NOT-READY-FINAL] $failures failure(s)." >&2
exit 2
