#!/usr/bin/env bash
# Empaqueta paper/repro_bundle/ — el contenido del repositorio suplementario de
# reproducibilidad. No promete anonimato: conserva metadatos de autoría y los
# registros de procedencia que no pueden reescribirse sin romper sus hashes.
# Idempotente: borra y regenera el bundle.
set -euo pipefail
BASE=${BASE:-/home/laura/02ImproveData}
PUBLIC_SOURCE=${PUBLIC_SOURCE:-$BASE/github/old-film-degradation-audit}
OUT=${OUT:-$BASE/paper/repro_bundle}
if [ -z "$OUT" ] || [ "$OUT" = "/" ] || [ "$OUT" = "$BASE" ] || [ "$OUT" = "$PUBLIC_SOURCE" ]; then
  echo "Refusing unsafe OUT target: $OUT" >&2
  exit 64
fi
if [ ! -f "$PUBLIC_SOURCE/verify_public_release.sh" ]; then
  echo "Missing v0.1.2 public-release source: $PUBLIC_SOURCE" >&2
  exit 66
fi
rm -rf "$OUT"
mkdir -p "$OUT"/{patches,data,scripts,configs,recipes,certificates,docs,archive}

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
cp "$PUBLIC_SOURCE/data/AL_matriz_semillas.sha256" \
   "$PUBLIC_SOURCE/data/noisefloor.json" "$OUT/data/"

# 2a) E19 public subset. This is deliberately not the complete strict result:
#     checkpoints, test trees, inference images, per-frame tables and logs stay
#     outside the public package. The inventory records those omitted files.
cp -a "$PUBLIC_SOURCE/data/e19" "$OUT/data/"
cp -a "$PUBLIC_SOURCE/data/e19_certificates" "$OUT/data/"
cp -a "$PUBLIC_SOURCE/data/e19_manifests" "$OUT/data/"
cp -a "$PUBLIC_SOURCE/certificates/e19_certificates" "$OUT/certificates/"
cp -a "$PUBLIC_SOURCE/archive/e19_protocol_snapshot_1.0.2" "$OUT/archive/"
cp -a "$PUBLIC_SOURCE/archive/e19_campaign_source" "$OUT/archive/"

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

# 3) Scripts de análisis y del protocolo. Use the public-release copies so that
#    the package and its verifier cannot drift from one another.
cp "$PUBLIC_SOURCE"/scripts/*.py "$OUT/scripts/" 2>/dev/null || true
cp "$PUBLIC_SOURCE/verify_public_release.sh" "$OUT/"
chmod +x "$OUT/verify_public_release.sh"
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
cp "$PUBLIC_SOURCE"/configs/e19_*.yaml "$OUT/configs/"

# 4b) Sustituir rutas locales incidentales; preservar registros firmados
grep -rl "/home/laura" "$OUT" --include="*.patch" --include="*.yaml" \
     --include="*.py" --include="*.md" --include="*.txt" 2>/dev/null | while read -r f; do
  # E19 certificates sign the exact YAML bytes. These six files are provenance
  # records, and the campaign-source archive preserves exact executed bytes.
  # Replacing paths in either would invalidate the public verifier.
  case "$f" in
    "$OUT"/configs/e19_*.yaml) continue ;;
    "$OUT"/archive/e19_campaign_source/*) continue ;;
  esac
  sed -i 's#/home/laura/CycleGAN/00Databases#<DATA_ROOT>#g; s#/home/laura/02ImproveData#<PROJECT_ROOT>#g; s#/home/laura#<HOME>#g' "$f"
done

# 5) Listado de películas/clips del benchmark real
if [ -d "$BASE/dataset/cine_real_20clips" ]; then
  (cd "$BASE/dataset/cine_real_20clips" && ls -d */ 2>/dev/null | sed 's#/##') \
    > "$OUT/data/real_film_clips.txt" || true
fi

# 6) Release metadata and README
cp "$PUBLIC_SOURCE/CITATION.cff" "$PUBLIC_SOURCE/LICENSE" \
   "$PUBLIC_SOURCE/LICENSE-DATA" "$PUBLIC_SOURCE/CHANGELOG.md" "$OUT/"
cp "$PUBLIC_SOURCE/docs/what-is-not-here.md" "$OUT/docs/"
cat > "$OUT/README.md" <<'EOF'
# Reproducibility bundle — "From Declared Pipelines to Delivered Tensors: Auditing Treatment Identity in Historical Film Restoration"

Supplementary reproducibility package prepared as the v0.1.2 release candidate.
It is not an anonymised package: citation metadata identify the authors and
some signed configuration records retain absolute paths for provenance. The DOI
10.5281/zenodo.21647577 identifies v0.1.1 and does not cover this candidate
until a new Zenodo version is published.

Start with:

```bash
./verify_public_release.sh
```

That CPU-only command checks the E18 derivation, the 11-file E19 public subset,
E19 table arithmetic, certificates/config records, manifest records and the
historical protocol and campaign-source snapshots using only files in this
bundle.

Contents:

- `patches/` — the exact environment-variable switches added around the three
  official repositories (unified diffs against the audited commits listed in
  `COMMITS.txt`). All switch defaults leave the inherited call path unchanged
  (code-file identity is verified by checksum; stochastic generation outputs
  are not byte-reproducible across reruns — the library RNG is outside the
  global seeds); each ablation is enabled by a single environment variable
  (`*_GT_SHARPEN`, `RRTN_OVERLAY_MODE`, `RRTN_DISABLE_OPS`, `MAMBA_DEG_LIST`, ...).
- `data/` — deposited aggregate and per-clip tables, including tables from
  analyses explicitly marked withdrawn. Their presence preserves the record; it
  does not make every table retained evidence or give every manuscript number an
  automated regeneration check. `data/e19/` is the 11-file public subset plus a
  metadata inventory of the complete local strict result.
- `data/per_clip/` — the raw per-clip metric tables (`per_cell_*.csv`,
  `per_scene_*.csv`) included in the release, organised by evaluation campaign.
- `scripts/` — analysis and campaign-record scripts. The public verifier uses
  only Python's standard library and the deposited data; other scripts may need
  the omitted monorepo, dependencies or third-party inputs.
- `recipes/` — the neutral/v2/v3 test-set generation script
  (`build_fair_testset.py`, deterministic per-clip seeds) and the frozen
  evaluation/cross-training drivers.
- `configs/` — frozen training-configuration records. They retain absolute paths
  for provenance and are not a turnkey, byte-identical training package.
- `environment_pip_freeze.txt` — full lockfile of the single environment under
  which every training and evaluation ran (PyTorch 2.1.2, Albumentations 2.0.8,
  ...). Note the dependency-semantics finding declared in the paper: under
  Albumentations 2.x the inherited `always_apply=True` of the colour-jitter
  call is ignored and the operator fires with p=0.5; the repositories pin
  1.0.0/1.4.14, where the flag forces every call. All experimental arms share
  the executed semantics.

Source datasets, archival footage, the artefact bank, frozen test trees,
checkpoints and inference images are not redistributed. Rights status of the
archival works varies by film and jurisdiction; Internet Archive availability is
not a worldwide public-domain determination. See `LICENSE-DATA` and
`docs/what-is-not-here.md`.

The complete strict E19 result was validated locally. This package permits
verification of its deposited tabular/provenance subset, not re-inference or
validation of omitted bytes.

Checksums of every file in this bundle: `sha256sums.txt`.
EOF

# 7) Manifest de integridad
(cd "$OUT" && find . -type f ! -name sha256sums.txt -print0 | sort -z | \
  xargs -0 sha256sum > sha256sums.txt)

echo "Bundle en $OUT:"
du -sh "$OUT"
find "$OUT" -maxdepth 1 -type d | sed 's/^/  /'
wc -l "$OUT/sha256sums.txt"
