# E19 — paired `legacy_prefix` vs `correct_window`

Six trainings and three paired seeds. The launcher is designed to certify each
arm before training; the released certificates record the gate outcomes, but do
not independently timestamp that chronology. Evaluation ran twice. The strict
pass additionally digested the weights each arm loaded and hashed the frozen
test trees, perceptual-metric weights and environment before inferring. Both
passes agree on all twelve paired differences bit-identically.

This directory contains the strict pass's **public tabular/provenance subset**,
not its complete output.

## Two checksum files, and why

| File | Covers | Use |
|---|---|---|
| `SHA256SUMS.release` | the 11 released result files listed in it | run `sha256sum -c SHA256SUMS.release` from this directory |
| `SHA256SUMS.full-internal-inventory` | all 10,113 files the evaluation produced locally | metadata inventory of the complete local result, **not** a publicly verifiable checksum set |

The second is kept because it records what the run produced, including the
10,080 inference frames. Those frames are not redistributed: they are derived
images of archival footage whose international rights status varies by film (see
`../AM_procedencia_peliculas.csv`). The checkpoints and frozen test trees are
also not released. The inventory therefore records hashes and names but cannot
reconstruct or verify the omitted bytes. Running it as a checksum manifest here
would report 10,102 missing files.

## What is here

- `e19_paired_deltas_by_seed.csv` — the twelve paired differences
- `e19_descriptive_summary.csv` — per-metric mean, median, spread, direction
- `e19_cell_means.csv` — per-arm means
- `per_cell_rtn__E19_*.csv` — per-clip metrics for each of the six arms
- `e19_preflight_provenance.json` — hashes of code, data trees, metric weights
  and environment, taken before inference
- `e19_evaluation_provenance.json` — the same taken after, plus the command run

Run `../../verify_public_release.sh` from this directory, or
`./verify_public_release.sh` from the repository root, to verify the hashes and
arithmetic that the public subset can actually support. Full strict validation
requires the omitted local result, test trees and checkpoints.

## No decision rule

The retrospective analysis plan treats the multi-seed range as context rather
than a decision threshold and does not convert the pattern into a binary
effect/no-effect call. An earlier revision applied such a rule and incorrectly
described it as prior; it was written after the runs finished and has been
removed. The release contains no dated pre-registration. These files carry the
differences, not a verdict.
