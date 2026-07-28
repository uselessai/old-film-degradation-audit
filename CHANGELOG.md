# Changelog

## v0.1.2 — prepared, not yet published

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
