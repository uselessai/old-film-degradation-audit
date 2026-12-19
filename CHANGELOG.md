# Changelog

## v1.3.2 — stricter E19 sensitivity scripts

- `scripts/e19_geometry_sensitivity.py` and `scripts/e19_resampler_sensitivity.py`
  now require exact clip and frame pairing and the expected image sizes
  (output 640x368, reference 320x180) instead of skipping what is missing,
  take the experiment's location as `--project-root`, and offer
  `--manifest-only` to check the pairing without scoring. The geometry script's
  description no longer claims that resampling undoes the squeeze exactly
  (640/320 is 2, 368/180 is about 2.044). On the deposited E19 outputs both
  pair all 10,080 frames, so the published tables do not change.
- `scripts/figura_ventana_temporal.py`, which only drew a manuscript figure, is
  removed.
- Configuration comments are in English.

## v1.3.1 — public tree tidied

- The four publications of `documentary_audit/` and their extracted text are no
  longer redistributed. `corpus/SOURCES.md` identifies each one (authors,
  venue, DOI); `SHA256SUMS` keeps the hash of the inspected copies, and the
  verifier checks whichever copies are put back.
- Comments, docstrings and messages of `recipes/cross_train_all_architectures.py`,
  `recipes/build_fair_testset.py`, `scripts/batch_matrix_seeds.py` and the three
  patches are in English. The code is unchanged: the parsed syntax tree of each
  file, and of the code each patch produces, differs only in those texts.
  Files whose bytes are pinned by the E19 provenance (`eval_fair_testset.py`,
  `scripts/eval_fair_cross_arch.py`) and their byte copies are left as they ran.
- Absolute paths of the study machine in `scripts/` are written `<PROJECT_ROOT>`,
  `<DATA_ROOT>` and `<HOME>`, as in `recipes/`.
- Scripts that only served the manuscript's local build (`estado.sh`,
  `preflight_repro_release.sh`, `empaquetar_repro_bundle.sh`,
  `chain_e18_close_then_e19.sh`, `check_highlights.py`,
  `make_graphical_abstract.py`) are removed.

## v1.2.1 — metadata says what the release is

Content-identical to v1.2.0. It exists because v1.2.0 was published while
`CITATION.cff` still declared `0.1.2` and the README still described those
changes as an unpublished working-tree candidate: a deposit that contradicted
its own state. Corrected here rather than by moving a published tag.

- `CITATION.cff` declares `1.2.1`.
- The release status records the real tag/version/DOI history, including that
  `v1.2.0` shipped with stale self-description.
- `verify_public_release.sh` reads the expected version from a single
  `RELEASE_VERSION` constant, so the gate that is meant to fail on a version
  bump now fails on all of it at once instead of on one file.
- From this release the git tag carries the version.

## v0.1.2 — superseded by v1.2.0; shipped inside it

Published as tag `v1.2.0` on 10 August 2026
([doi:10.5281/zenodo.21876583](https://doi.org/10.5281/zenodo.21876583)), under
a tag name that did not match the version recorded in this file. The entry is
kept as written for provenance; the corrections it lists are real and are in
that deposit.

- Replaces unsupported pre-registration and pre-specified-timing language with
  the documented status: E19 has a released design record and a retrospective
  descriptive analysis, but no dated pre-registration.
- Separates the 11-file E19 public subset from the complete local strict result.
- Adds `verify_public_release.sh`, which validates the deposited scope without
  a monorepo, GPU, checkpoints or omitted image trees.
- Preserves the exact E19 launcher/evaluator bytes under
  `archive/e19_campaign_source/`; the active scripts fix unsupported chronology
  language without rewriting the provenance of the historical result.
- Corrects reconstruction, checkpoint-availability and worldwide
  public-domain overclaims.
- Marks `preflight_repro_release.sh --static/--final` and
  `e19_validate_strict.py` as local-only checks.

The DOI `10.5281/zenodo.21647577` identifies v0.1.1. These changes are only in a
working-tree candidate until v0.1.2 is committed, tagged and deposited as a new
Zenodo version.
