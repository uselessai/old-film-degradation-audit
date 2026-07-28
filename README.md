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

Both campaigns are closed.

**Multi-seed matrix (E18)** — 27 cells (9 architecture x generator combinations
x 3 seeds), frozen with checksums in `data/AL_matriz_semillas.sha256`.

**Paired prefix-vs-window experiment (E19)** — 6 trainings, 3 paired seeds, each
arm certified before it was allowed to train. Mean paired delta
(`correct_window` minus `legacy_prefix`):

| Metric | Mean delta | Range over seeds | Better direction |
|---|---:|---|---|
| PSNR | +0.5346 | -0.1011 … +0.9827 | higher |
| SSIM | +0.0248 | +0.0041 … +0.0630 | higher |
| LPIPS | -0.0159 | -0.0433 … -0.0014 | lower |
| DISTS | -0.0065 | -0.0212 … +0.0056 | lower |

What was fixed before any arm trained: the primary endpoint (LPIPS), the unit of
replication (the paired run, not the clip), the execution order, and the
exclusion rule. What was **not** fixed, and is therefore not applied, is a
decision rule. The pre-registration states that the multi-seed range is context
rather than a decision threshold, that no justified smallest effect of interest
exists for this contrast, and that the pattern must not be converted into a
significance, equivalence or binary effect/no-effect call.

So the result is reported as it stands: on the primary endpoint,
`correct_window` gave lower LPIPS in all three observed pairs, with heterogeneous
magnitudes dominated by seed 424242. **No significance, equivalence or bound
claim is made**, and none can be with three run-level pairs.

> An earlier revision of this README, and of the article, applied a binary
> resolved/unresolved rule and attributed it to the pre-registration. That rule
> was written after the six runs finished and contradicts what the
> pre-registration actually says. It has been removed. The correction is recorded
> here rather than silently applied, because a project that audits the gap
> between declared and executed protocols does not get to close its own quietly.

The evaluation was run twice: a preliminary pass
(`data/e19/`, retained as `e19_prefix_vs_window_preliminary_20260727` upstream)
and a strict pass that additionally digests the weights each arm loads and hashes
the frozen test trees, metric weights and environment before inferring. The two
agree on all twelve paired deltas bit-identically; the strict pass is the one
released here.

## Licences

Code: MIT (`LICENSE`). Derived measurements: CC BY 4.0. Source datasets,
archival footage, the artefact template bank and the audited repositories belong
to others and are not redistributed — the details, and how to obtain each, are
in `LICENSE-DATA`.
