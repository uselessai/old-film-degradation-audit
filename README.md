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
| `data/` | Per-clip and per-cell metric tables, the multi-seed matrix, provenance records, file manifests, and the frozen checksums the manuscript quotes. `data/per_clip/` holds the raw per-clip tables of every evaluation campaign, underlying each table, test and figure |
| `certificates/` | Treatment certificates: `certificates_released/` for the published repositories, `certificates_working/` for the copies this study trained with, `e19_certificates/` per arm and seed |
| `scripts/` | The campaign launchers and the analysis that turns their output into the tables in the article |
| `configs/` | Resolved training configurations, kept as the record of each arm. The six E19 files retain their absolute paths on purpose: their digests are what the certificates signed, so anonymising them would break the record they exist to be |
| `patches/` | The exact environment-variable switches added around the three official repositories, as unified diffs against the audited commits pinned in `COMMITS.txt`. Every switch default leaves the inherited call path unchanged |
| `recipes/` | The test-set generation script with its deterministic per-clip seeds, and the frozen evaluation and cross-training drivers |
| `environment_pip_freeze.txt` | Lockfile of the single environment every training and evaluation ran under |
| `docs/` | Notes on reproduction and on what is and is not included here |
| `archive/e19_protocol_snapshot_1.0.2/` | The complete source tree of the protocol version that certified E19, all 29 files with digests — the instrument changed afterwards, and both states are kept |
| `archive/superseded/` | Code that was replaced, with the reason. Nothing is deleted; nothing here should be run |
| `archive/withdrawn_analyses/` | Analyses withdrawn after the treatment audit, indexed with the reason each fails |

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
- `make_e19_table.py` — regenerates the E19 table and every E19 figure the
  article quotes. `--check` does two things, and the second exists because the
  first was not enough: it compares the generated file against what the script
  would emit now, then re-parses that file and verifies each printed cell against
  the CSV *under the label its own header carries*. An earlier version ordered
  columns with `sorted()` over seeds read as strings, so columns two and three
  carried each other's seed for a full revision while the staleness check
  reported the file as current. A generator agreeing with itself is not evidence.
- `e19_validate_strict.py` — revalidates the released strict result against the
  files its provenance record froze. `--snapshot-root archive/e19_protocol_snapshot_1.0.2`
  points it at the historical protocol; without that flag it reads the current
  tree and correctly refuses, because those are not the bytes that produced the
  result.
- `check_highlights.py`, `make_graphical_abstract.py` — keep the separately
  submitted deliverables from drifting away from the manuscript.
- `preflight_repro_release.sh` — the release gate. It runs every checker above,
  including one that must *fail*, and reports READY only if all of them agree.
- `chain_e18_close_then_e19.sh` — waits for the GPU, closes the matrix campaign,
  refuses to continue if fewer than 27 cells are present, then starts the paired
  experiment.

## Reproducing

The measurements here can be re-derived without a GPU: `make_noisefloor_table.py`
recomputes every figure in the manuscript's variability table from
`data/AL_matriz_semillas.csv`, whose SHA-256 is recorded alongside it.

`make_e19_table.py` regenerates the article's E19 macros from `data/e19/`, in a
fresh clone, with no configuration: the digest it prints is the one the
manuscript's generated file records.

Re-running the trainings needs the source datasets, which are not redistributed
here — see `LICENSE-DATA`. `data/AM_procedencia_peliculas.csv` and
`data/AM_clip_provenance.csv` record, for every archival clip, the Internet
Archive item, the SHA-256 of the source video as downloaded, the start offset and
the basis of that offset. That is enough to identify what each clip came from and
to verify that you hold the same source file. It is **not** enough for
byte-identical reconstruction, which would also need the exact frame rate,
interval end, extraction command and resampling recipe. We state the weaker
property because it is the one the released metadata supports.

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

What is provably fixed before any reported arm trained, because it is written
into `e19_prefix_vs_window.py` and the six generated configurations: the two
arms, the three paired seeds, the alternating execution order, and the frozen
bank both arms consume. What is **not** in those files: the primary endpoint, the
unit of replication and the exclusion rule. Those were our intent and we hold no
dated artefact that puts them before the first reported run, so we do not call
this a pre-registration or claim that standing for them. The analysis is a
retrospective descriptive closeout.

No decision rule is applied. The multi-seed range is context rather than a
threshold, no justified smallest effect of interest exists for this contrast, and
the pattern is not converted into a significance, equivalence or binary
effect/no-effect call.

So the result is reported as it stands: on the primary endpoint,
`correct_window` gave lower LPIPS in all three observed pairs, with heterogeneous
magnitudes dominated by seed 424242. **No significance, equivalence or bound
claim is made**, and none can be with three run-level pairs.

> Two corrections are recorded here rather than silently applied, because a
> project that audits the gap between declared and executed protocols does not get
> to close its own quietly.
>
> An earlier revision of this README, and of the article, applied a binary
> resolved/unresolved rule and described it as prior. It was written after the six
> runs finished. It has been removed and the code that carried it is in
> `archive/superseded/`.
>
> An earlier revision also reported the per-seed values under the wrong seed
> labels, and one sentence named seed 7 as the dominant observation. The dominant
> seed is 424242, at roughly 91% of the favourable LPIPS sum. Means, medians,
> standard deviations and sign counts are invariant to column order and were never
> affected — which is exactly why it survived. `make_e19_table.py --check` now
> catches it.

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
