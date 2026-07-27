# old-film-degradation-audit

Experiments, measurements and analysis code for an audit of the synthetic
degradation pipelines used by a lineage of old-film restoration models —
RTN (CVPR 2022), RRTN (WACV 2024), MambaOFR (CVPR 2025) and MgfrOFR (2026).

The short version of what we found: **the three pipelines presented as distinct
are one pipeline**, and in most of them the treatment the paper declares is not
the tensor the loader delivers. The protocol that establishes this is released
separately, as an installable package:
**[treatment-identity](https://github.com/uselessai/treatment-identity)**.

This repository holds the study — what we ran, what we measured, and what the
numbers were — so that the tool repository can stay small enough to install and
read.

## Layout

| Path | What is in it |
|---|---|
| `data/` | Per-clip and per-cell metric tables, the multi-seed matrix, provenance records, file manifests, and the frozen checksums the manuscript quotes |
| `certificates/` | Treatment certificates: `certificates_released/` for the published repositories, `certificates_working/` for the copies this study trained with, `e19_certificates/` per arm and seed |
| `scripts/` | The campaign launchers and the analysis that turns their output into the tables in the article |
| `configs/` | Resolved training configurations, kept as the record of each arm |
| `docs/` | Notes on reproduction and on what is and is not included here |

## What the scripts do

- `batch_matrix_seeds.py` — the 3×3 cross-training matrix, replicated over three
  seeds (27 trainings). `--list` shows progress; `--analyze` writes the frozen
  metric table.
- `e19_prefix_vs_window.py` — the paired experiment isolating one divergence:
  the released temporal indexing (`legacy_prefix`) against the frame the sampler
  actually selected (`correct_window`), with byte-identical data in both arms.
  Every arm is certified before it is allowed to train.
- `e19_evaluate.py` — scores the finished arms. Deliberately a separate program
  from the one that launches them.
- `make_noisefloor_table.py` — regenerates the run-to-run variability table, and
  the LaTeX macros the manuscript quotes, from the frozen CSV. The manuscript
  cannot disagree with the data file, because both come from here.
- `chain_e18_close_then_e19.sh` — waits for the GPU, closes the matrix campaign,
  refuses to continue if fewer than 27 cells are present, then starts the paired
  experiment.

## Reproducing

The measurements here can be re-derived without a GPU: `make_noisefloor_table.py`
recomputes every figure in the manuscript's variability table from
`data/AL_matriz_semillas.csv`, whose SHA-256 is recorded alongside it.

Re-running the trainings needs the source datasets, which are not redistributed
here — see `LICENSE-DATA`. `data/AM_procedencia_peliculas.csv` records the
provenance of every archival clip so that the evaluation set can be rebuilt from
its original sources.

To audit the repositories themselves, install
[treatment-identity](https://github.com/uselessai/treatment-identity) and run its
`audit_vp_lineage.py` against your own clones. It takes seconds on CPU and needs
no data from this repository.

## Status

The multi-seed matrix is closed: 27 cells, frozen with checksums. The paired
experiment (`E19`) is running at the time of writing; its certificates are here,
its results are not yet. This README will say so until they are.

## Licences

Code: MIT (`LICENSE`). Derived measurements: CC BY 4.0. Source datasets,
archival footage, the artefact template bank and the audited repositories belong
to others and are not redistributed — the details, and how to obtain each, are
in `LICENSE-DATA`.
