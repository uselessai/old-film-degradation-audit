#!/usr/bin/env bash
# Read-only, fail-closed preflight for the complete LOCAL monorepo.
# It never builds, deletes, copies, evaluates, or launches CUDA work. Public
# clones must use --public (or ../verify_public_release.sh): --static and
# --final deliberately require manuscript and local-only campaign artefacts.
set -euo pipefail

RELEASE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BASE=${BASE:-/home/laura/02ImproveData}
PAPER=$BASE/paper
RTN=$BASE/zBringing-Old-Films-Back-to-Life
PYTHON=${PYTHON:-/home/laura/miniconda3/envs/rrtn/bin/python}
MODE=${1:---final}

case "$MODE" in
  --static|--final) ;;
  --public)
    if [ -f "$RELEASE_ROOT/verify_public_release.sh" ]; then
      exec bash "$RELEASE_ROOT/verify_public_release.sh"
    fi
    PUBLIC_RELEASE=${PUBLIC_RELEASE:-$BASE/github/old-film-degradation-audit}
    if [ -f "$PUBLIC_RELEASE/verify_public_release.sh" ]; then
      exec bash "$PUBLIC_RELEASE/verify_public_release.sh"
    fi
    echo "Public verifier not found beside this tree or in $PUBLIC_RELEASE" >&2
    exit 66
    ;;
  *)
    echo "Usage: $0 [--public|--static|--final]" >&2
    exit 64
    ;;
esac

echo "[SCOPE] local monorepo check: $MODE"
echo "[SCOPE] use --public for the self-contained deposited subset"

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

# One source of truth: supplementary.tex and articulo_completo.tex were merged
# into articulo.tex and retired to archivo_v2_20260726/fuentes_obsoletas/ (see
# elsarticle/FUENTES.md). Requiring them made this preflight fail for the
# absence of files whose absence is correct.
echo "== Manuscript =="
for path in \
  "$PAPER/elsarticle/articulo.tex" \
  "$PAPER/elsarticle/articulo.pdf" \
  "$PAPER/elsarticle/FUENTES.md" \
  "$PAPER/elsarticle/refs.bib"; do
  require_file "$path"
done
for path in \
  "$PAPER/elsarticle/supplementary.tex" \
  "$PAPER/elsarticle/articulo_completo.tex"; do
  if [ -e "$path" ]; then
    fail "retired source is back in the build directory: $path"
  else
    pass "retired source absent: $(basename "$path")"
  fi
done
if grep -aq "TODO" "$PAPER/elsarticle/articulo.tex"; then
  fail "articulo.tex still contains a TODO (the version DOI is the usual one)"
else
  pass "no TODO in the manuscript source"
fi

echo "== treatment_identity 1.1.1 =="
for path in \
  "$PAPER/treatment_identity/pyproject.toml" \
  "$PAPER/treatment_identity/LICENSE" \
  "$PAPER/treatment_identity/README.md" \
  "$PAPER/treatment_identity/selftest.py" \
  "$PAPER/treatment_identity/tests/test_certificate.py" \
  "$PAPER/treatment_identity/tests/test_wheel_install.sh" \
  "$PAPER/treatment_identity/treatment_identity/_version.py" \
  "$PAPER/treatment_identity/treatment_identity/schemas/treatment-certificate-1.1.schema.json"; do
  require_file "$path"
done
certificate_count=$(find "$PAPER/treatment_identity/examples" -type f -name '*.json' | wc -l)
if [ "$certificate_count" -eq 9 ]; then
  pass "9 example certificates"
else
  fail "expected 9 example certificates, found $certificate_count"
fi
if grep -Eq '__version__[[:space:]]*=[[:space:]]*[\"'\'']1\.1\.1[\"'\'']' \
     "$PAPER/treatment_identity/treatment_identity/_version.py"; then
  pass "package version 1.1.1"
else
  fail "treatment_identity source version is not 1.1.1"
fi
if grep -q 'treatment-certificate/1\.1' \
     "$PAPER/treatment_identity/treatment_identity/certificate.py"; then
  pass "certificate schema 1.1"
else
  fail "certificate schema is not 1.1"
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

# == Authoritative regeneration and validation chain ==
#
# This block exists because an earlier preflight printed a single failure and
# would have printed READY the moment that failure was fixed --- while never
# running the checkers that catch the defects this article is about. It listed
# files. It did not verify that the numbers in those files are the numbers the
# manuscript prints, nor that the historical result still validates. A release
# gate that green-lights on file existence is exactly the class of instrument
# the article warns about, so the gate now runs the checkers themselves.
#
# CPU only, seconds, no CUDA, no training, no evaluation.
run_check() {
  local label=$1
  shift
  if "$@" >/dev/null 2>&1; then
    pass "$label"
  else
    fail "$label (rerun without --quiet to see why: $*)"
  fi
}

# A checker that must FAIL. Without this the snapshot check proves nothing: a
# validator that accepted everything would pass the line above too.
run_check_expect_failure() {
  local label=$1
  shift
  if "$@" >/dev/null 2>&1; then
    fail "$label -- it succeeded, so it is not discriminating"
  else
    pass "$label"
  fi
}

echo "== Authoritative regeneration and validation chain =="
if [ -x "$PYTHON" ]; then
  run_check "E18 macros regenerate from the frozen CSV" \
    "$PYTHON" "$PAPER/scripts/make_noisefloor_table.py" --check
  run_check "E19 table is current and each column matches its seed label" \
    "$PYTHON" "$PAPER/scripts/make_e19_table.py" --check
  run_check "highlights file matches the embedded highlights, all within 85 characters" \
    "$PYTHON" "$PAPER/scripts/check_highlights.py" --strict
  run_check "standalone graphical abstract matches the embedded one" \
    "$PYTHON" "$PAPER/scripts/make_graphical_abstract.py" --check
  # The geometry sensitivity CSVs are the evidence for the strongest claim added
  # in the final round. They are checked for presence and non-emptiness only:
  # re-scoring 10,080 (E19) and 54,000 (E18) frame pairs is a GPU job of the
  # order of an hour, which does not belong in a preflight. Each script carries
  # its own control --- it refuses to write a cell whose legacy column does not
  # reproduce the released per-clip file --- so the artefact existing at all
  # means that control passed.
  for geo in e19_geometry_sensitivity.csv e18_geometry_sensitivity.csv \
             e19_resampler_sensitivity.csv; do
    if [ -s "$PAPER/data/$geo" ]; then
      pass "geometry sensitivity artefact $geo"
    else
      fail "missing or empty geometry sensitivity artefact: $geo"
    fi
  done
  # The resampler table, unlike the scoring behind it, is pure arithmetic over a
  # frozen CSV, so staleness is cheap to catch and belongs here.
  run_check "resampler-sensitivity table matches its CSV" \
    "$PYTHON" "$PAPER/scripts/make_resampler_table.py" --check
  run_check "strict E19 result revalidates against the archived 1.0.2 snapshot" \
    "$PYTHON" "$PAPER/scripts/e19_validate_strict.py" \
      --result-dir "$BASE/metricas/fair_eval/e19_prefix_vs_window_strict_v1" \
      --snapshot-root "$PAPER/archive/e19_protocol_snapshot_1.0.2"
  run_check_expect_failure \
    "strict validator still refuses the current 1.1.1 tree as frozen input" \
    "$PYTHON" "$PAPER/scripts/e19_validate_strict.py" \
      --result-dir "$BASE/metricas/fair_eval/e19_prefix_vs_window_strict_v1"
  run_check "protocol self-test discriminates injected failures" \
    "$PYTHON" "$PAPER/treatment_identity/selftest.py"
  # Run from inside the package: unittest discovery resolves imports against
  # the working directory, and from the repository root the package is not on
  # the path. The audit hit this and correctly read it as a harness artefact
  # rather than a broken package.
  run_check "protocol unit tests" \
    env -C "$PAPER/treatment_identity" "$PYTHON" -m unittest discover -s tests
else
  fail "Python interpreter unavailable: none of the authoritative checks ran"
fi

if grep -Fq 'TODO' "$PAPER/elsarticle/generated_e19.tex" 2>/dev/null; then
  fail "generated_e19.tex contains a TODO"
else
  pass "no TODO in generated_e19.tex"
fi

# Any TODO reaching the typeset page is a release blocker, whatever it is about.
# The count is taken into a variable rather than piped into `grep -q`: under
# `set -o pipefail`, grep -q exits at the first match, pdftotext dies of SIGPIPE,
# and the pipeline reports failure --- so the check silently passed on a PDF
# that did print the placeholder. Found by the check disagreeing with grep.
if [ -s "$PAPER/elsarticle/articulo.pdf" ] && command -v pdftotext >/dev/null 2>&1; then
  pdf_todos=$(pdftotext "$PAPER/elsarticle/articulo.pdf" - 2>/dev/null | grep -c 'TODO' || true)
  if [ "${pdf_todos:-0}" -gt 0 ]; then
    fail "the typeset PDF still prints $pdf_todos TODO placeholder(s)"
  else
    pass "the typeset PDF prints no TODO placeholder"
  fi
fi

# Both submission PDFs must carry no unresolved cross-reference.
#
# articulo_main.tex resolves its appendix references against articulo.aux
# through xr-hyper. Building it without the integral PDF yields a 17-page file
# that looks finished and prints "??" thirteen times --- and it is the file
# uploaded as the main manuscript. articulo.tex now refuses to build in that
# order at all, so this is the second layer: it also catches a stale articulo.aux,
# which the build guard cannot see because the file exists.
if command -v pdftotext >/dev/null 2>&1; then
  for pdf in articulo.pdf articulo_main.pdf; do
    path=$PAPER/elsarticle/$pdf
    if [ ! -s "$path" ]; then
      fail "missing submission PDF: $pdf"
      continue
    fi
    marks=$(pdftotext "$path" - 2>/dev/null | grep -o '??' | wc -l || true)
    if [ "${marks:-0}" -gt 0 ]; then
      fail "$pdf prints $marks unresolved cross-reference(s); rebuild articulo.tex, then articulo_main.tex"
    else
      pass "$pdf resolves every cross-reference"
    fi
  done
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
