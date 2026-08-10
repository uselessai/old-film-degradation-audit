# Changelog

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
