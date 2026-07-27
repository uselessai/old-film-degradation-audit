#!/usr/bin/env bash
# Empaqueta paper/repro_bundle/ — el contenido del repositorio anónimo de
# reproducibilidad que las 3 revisiones (2026-07-17) piden tener EN la sumisión.
# Idempotente: borra y regenera el bundle. Laura solo tiene que subirlo
# (Anonymous GitHub / Zenodo restringido) y poner la URL en Data availability.
set -euo pipefail
BASE=/home/laura/02ImproveData
OUT=$BASE/paper/repro_bundle
rm -rf "$OUT"
mkdir -p "$OUT"/{patches,data,scripts,configs,recipes}

# 1) Parches de los switches (diff exacto vs el commit oficial clonado)
declare -A REPOS=(
  [rtn]=zBringing-Old-Films-Back-to-Life
  [rrtn]=zRRTN-old-film-restoration
  [mamba]=zMambaOFR
)
{
  echo "# Official repositories and audited commits"
  for k in rtn rrtn mamba; do
    r=${REPOS[$k]}
    c=$(git -C "$BASE/$r" rev-parse HEAD)
    u=$(git -C "$BASE/$r" remote get-url origin 2>/dev/null || echo "?")
    echo "$k  $u  commit $c"
    # SOLO código: fuera __pycache__ (binarios), configs con rutas locales y
    # requirements de entorno — el entorno real va en environment_pip_freeze.txt
    git -C "$BASE/$r" diff -- . \
        ':(exclude)*__pycache__*' ':(exclude)configs/*' \
        ':(exclude)requirements.txt' ':(exclude)OUTPUT*' \
        > "$OUT/patches/${k}_switches.patch"
  done
  if [ -d "$BASE/zDeepRemaster/.git" ]; then
    dc=$(git -C "$BASE/zDeepRemaster" rev-parse HEAD)
    echo "deepremaster  https://github.com/satoshiiizuka/siggraphasia2019_remastering  commit $dc  (inference-only; audited for provenance of the shared noise_data bank)"
  fi
} > "$OUT/patches/COMMITS.txt"

# 2) Tablas por clip y estadística (todas las CSV del paper)
cp "$BASE"/paper/data/*.csv "$OUT/data/"

# 2b) Tablas POR CLIP de cada experimento (per_cell_*/per_scene_*), con la
#     estructura de carpetas de fair_eval; fuera material del artículo B
while IFS= read -r -d '' f; do
  rel=${f#"$BASE/metricas/fair_eval/"}
  d="$OUT/data/per_clip/$(dirname "$rel")"
  mkdir -p "$d" && cp "$f" "$d/"
done < <(find "$BASE/metricas/fair_eval" -mindepth 2 \
           \( -name 'per_cell_*.csv' -o -name 'per_scene_*.csv' \) \
           ! -path '*autosearch*' -print0)

# 2c) Lockfile del entorno único de ejecución + motor de métricas importado
"$BASE"/../miniconda3/envs/rrtn/bin/pip freeze > "$OUT/environment_pip_freeze.txt" 2>/dev/null \
  || /home/laura/miniconda3/envs/rrtn/bin/pip freeze > "$OUT/environment_pip_freeze.txt"
cp "$BASE/herramientas/metrics_engine.py" "$OUT/scripts/metrics_engine.py" 2>/dev/null || true

# 3) Scripts de análisis y del protocolo
cp "$BASE"/paper/scripts/*.py "$OUT/scripts/" 2>/dev/null || true
for f in build_fair_testset.py eval_fair_testset.py eval_fair_cross_arch.py \
         cross_train_all_architectures.py; do
  [ -f "$BASE/herramientas/$f" ] && cp "$BASE/herramientas/$f" "$OUT/recipes/"
done

# 4) Configs congelados de entrenamiento (SOLO los del artículo A: ablaciones,
#    semillas, celdas de la matriz y base; fuera autosearch/* — material ajeno)
for k in rtn rrtn mamba; do
  r=${REPOS[$k]}
  mkdir -p "$OUT/configs/$k"
  find "$BASE/$r" -maxdepth 2 -name "*.yaml" -path "*config*" \
       \( -name "abl_*" -o -name "ct_*" -o -name "*reds_320x180*" \) \
       ! -name "autosearch*" \
       -exec cp {} "$OUT/configs/$k/" \; 2>/dev/null || true
done

# 4b) Anonimizar rutas personales en todo texto del bundle
grep -rl "/home/laura" "$OUT" --include="*.patch" --include="*.yaml" \
     --include="*.py" --include="*.md" --include="*.txt" 2>/dev/null | while read -r f; do
  sed -i 's#/home/laura/CycleGAN/00Databases#<DATA_ROOT>#g; s#/home/laura/02ImproveData#<PROJECT_ROOT>#g; s#/home/laura#<HOME>#g' "$f"
done

# 5) Listado de películas/clips del benchmark real
if [ -d "$BASE/dataset/cine_real_20clips" ]; then
  (cd "$BASE/dataset/cine_real_20clips" && ls -d */ 2>/dev/null | sed 's#/##') \
    > "$OUT/data/real_film_clips.txt" || true
fi

# 6) README (anónimo: sin nombres ni rutas personales)
cat > "$OUT/README.md" <<'EOF'
# Reproducibility bundle — "Declared vs. Executed: Auditing and Ablating Synthetic Degradation Pipelines for Historical Film Restoration"

Anonymous supplementary repository for review. Contents:

- `patches/` — the exact environment-variable switches added around the three
  official repositories (unified diffs against the audited commits listed in
  `COMMITS.txt`). All switch defaults leave the inherited call path unchanged
  (code-file identity is verified by checksum; stochastic generation outputs
  are not byte-reproducible across reruns — the library RNG is outside the
  global seeds); each ablation is enabled by a single environment variable
  (`*_GT_SHARPEN`, `RRTN_OVERLAY_MODE`, `RRTN_DISABLE_OPS`, `MAMBA_DEG_LIST`, ...).
- `data/` — aggregated result tables and all statistical outputs (Wilcoxon/BH
  q-values, effect sizes, hierarchical bootstrap, seed-replication tables `W_*`,
  variance decomposition `AE_*`/`AG_*`, metric-correlation family `AF_*`), the
  list of public-domain films/clips of the real benchmark
  (`real_film_clips.txt`) and their provenance (`AM_procedencia_peliculas.csv`).
- `data/per_clip/` — the raw per-clip metric tables (`per_cell_*.csv`,
  `per_scene_*.csv`) of every experiment, organised by evaluation campaign,
  underlying every table, test, and figure of the paper.
- `scripts/` — analysis scripts (statistics, figures, seed campaign, variance
  decomposition), plus `metrics_engine.py` (the CDC/no-reference metric
  implementation they import). CPU-only; each script names its inputs from
  `data/`.
- `recipes/` — the neutral/v2/v3 test-set generation script
  (`build_fair_testset.py`, deterministic per-clip seeds) and the frozen
  evaluation/cross-training drivers.
- `configs/` — frozen training configurations (including per-seed ablation
  configs) for the three architectures.
- `environment_pip_freeze.txt` — full lockfile of the single environment under
  which every training and evaluation ran (PyTorch 2.1.2, Albumentations 2.0.8,
  ...). Note the dependency-semantics finding declared in the paper: under
  Albumentations 2.x the inherited `always_apply=True` of the colour-jitter
  call is ignored and the operator fires with p=0.5; the repositories pin
  1.0.0/1.4.14, where the flag forces every call. All experimental arms share
  the executed semantics.

Clean training data (REDS) is available from its original source; the real
archival footage is public domain (Internet Archive). The official repositories
of the audited architectures are publicly available from their respective
authors; `patches/COMMITS.txt` pins the audited commits.

Checksums of every file in this bundle: `sha256sums.txt`.
EOF

# 7) Manifest de integridad
(cd "$OUT" && find . -type f ! -name sha256sums.txt -print0 | sort -z | \
  xargs -0 sha256sum > sha256sums.txt)

echo "Bundle en $OUT:"
du -sh "$OUT"
find "$OUT" -maxdepth 1 -type d | sed 's/^/  /'
wc -l "$OUT/sha256sums.txt"
