# E19 — paired `legacy_prefix` vs `correct_window`

Six trainings, three paired seeds, each arm certified before it was allowed to
train. Evaluated twice; the strict pass released here additionally digests the
weights each arm loads and hashes the frozen test trees, perceptual-metric
weights and environment before inferring. Both passes agree on all twelve paired
differences bit-identically.

## Two checksum files, and why

| File | Covers | Use |
|---|---|---|
| `SHA256SUMS.release` | the 11 files in this directory | `sha256sum -c` here; it verifies |
| `SHA256SUMS.full-internal-inventory` | all 10,113 files the evaluation produced locally | inventory of the complete local result, **not** verifiable against this directory |

The second is kept because it records what the run produced, including the
10,080 inference frames. Those frames are not redistributed: they are derived
images of archival footage whose international rights status varies by film (see
`../AM_procedencia_peliculas.csv`), and they are reconstructible from the
released checkpoints and the frozen test set. Verifying it here would report
10,102 missing files, which is why it is named as an inventory rather than left
where it would look like a failed checksum.

## What is here

- `e19_paired_deltas_by_seed.csv` — the twelve paired differences
- `e19_descriptive_summary.csv` — per-metric mean, median, spread, direction
- `e19_cell_means.csv` — per-arm means
- `per_cell_rtn__E19_*.csv` — per-clip metrics for each of the six arms
- `e19_preflight_provenance.json` — hashes of code, data trees, metric weights
  and environment, taken before inference
- `e19_evaluation_provenance.json` — the same taken after, plus the command run

## No decision rule

The pre-registration states that the multi-seed range is context and not a
decision threshold, and that the pattern must not become a binary
effect/no-effect call. An earlier revision applied such a rule anyway and
described it as pre-specified; it was written after the runs finished and has
been removed. These files carry the differences, not a verdict.
