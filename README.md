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

## Release status

This tree is **v1.3.2**. Its data are those of v1.3.0, which added the
executable documentary corpus behind the four `UNDECL` decisions. v1.3.1 no
longer redistributes the four publications of that corpus (they are identified
by DOI and hash in `documentary_audit/corpus/SOURCES.md`), writes comments in
English and study-machine paths as placeholders, and removes the scripts that
only served the manuscript's local build. v1.3.2 adds the stricter E19
sensitivity scripts (exact clip and frame pairing, expected image sizes,
`--project-root`, `--manifest-only`); on the deposited E19 outputs they pair
all 10,080 frames, so the published tables do not change.
From v1.2.1 onward the git tag carries the version and published tags are not
rewritten.

The history before that does not, and the honest version is short. Tags `v0.1.0`
and `v0.1.1` predate the change. Tag **`v1.2.0`**, deposited at
[doi:10.5281/zenodo.21876583](https://doi.org/10.5281/zenodo.21876583), shipped
with its metadata still declaring `0.1.2` and with this section still saying the
corrections were an unpublished working-tree candidate --- so a published
deposit described itself as unpublished. Nothing in the *data* of that release
is wrong; what was wrong is what it said about itself. v1.2.1 changes only that,
and it is a separate release rather than a rewritten tag, because rewriting a
published tag is worse than correcting it in the open.

| Version | Tag | DOI | What it is |
|---|---|---|---|
| 0.1.1 | `v0.1.1` | [10.5281/zenodo.21647577](https://doi.org/10.5281/zenodo.21647577) | Superseded |
| 1.2.0 | `v1.2.0` | [10.5281/zenodo.21876583](https://doi.org/10.5281/zenodo.21876583) | The corrections, with stale self-description |
| 1.2.1 | `v1.2.1` | *release metadata correction* | Superseded by the corpus release |
| 1.3.0 | `v1.3.0` | [10.5281/zenodo.21896314](https://doi.org/10.5281/zenodo.21896314) | Adds `documentary_audit/`, with the publications |
| 1.3.1 | `v1.3.1` | [10.5281/zenodo.25421223](https://doi.org/10.5281/zenodo.25421223) | The publications identified by DOI, not redistributed |
| **1.3.2** | **`v1.3.2`** | [10.5281/zenodo.25422713](https://doi.org/10.5281/zenodo.25422713) | **Current; stricter E19 sensitivity scripts** |

Do not confuse this deposit with
[doi:10.5281/zenodo.21876590](https://doi.org/10.5281/zenodo.21876590), which
was minted the same day under an identical tag name and is the
`treatment-identity` package --- the instrument. This repository is the
experimental record.

## Layout

| Path | What is in it |
|---|---|
| `data/` | Released per-clip and per-cell metric tables, the multi-seed matrix, provenance records, file manifests, and frozen checksums. `data/per_clip/` contains the deposited per-clip tables; the presence of a table does not by itself mean that every manuscript number has an automated regeneration check |
| `certificates/` | Treatment certificates: `certificates_released/` for the published repositories, `certificates_working/` for the copies this study trained with, `e19_certificates/` per arm and seed |
| `scripts/` | The campaign launchers and the analysis that turns their output into the tables in the article |
| `configs/` | Resolved training configurations, kept as the record of each arm. The six E19 files retain their absolute paths on purpose: their digests are what the certificates signed, so anonymising them would break the record they exist to be |
| `patches/` | The exact environment-variable switches added around the three official repositories, as unified diffs against the audited commits pinned in `COMMITS.txt`. Every switch default leaves the inherited call path unchanged |
| `recipes/` | The test-set generation script with its deterministic per-clip seeds, and the frozen evaluation and cross-training drivers |
| `environment_pip_freeze.txt` | Lockfile of the single environment every training and evaluation ran under |
| `docs/` | Notes on reproduction and on what is and is not included here |
| `documentary_audit/` | README corpus and publication record (authors, DOI, SHA-256 of the inspected PDF; the publications themselves are not redistributed) for the four `UNDECL` decisions, search and decision logs, SHA-256 manifest and executable verifier |
| `archive/e19_protocol_snapshot_1.0.2/` | The complete source tree of the protocol version that certified E19, all 29 files with digests — the instrument changed afterwards, and both states are kept |
| `archive/e19_campaign_source/` | Byte-exact snapshots of the E19 launcher and evaluator that the strict provenance record hashed; active v0.1.2 scripts correct their narrative but are not substituted for historical bytes |
| `archive/superseded/` | Code that was replaced, with the reason. Nothing is deleted; nothing here should be run |
| `archive/withdrawn_analyses/` | Analyses withdrawn after the treatment audit, indexed with the reason each fails |

## What the scripts do

- `batch_matrix_seeds.py` — the 3×3 cross-training matrix, replicated over three
  seeds (27 trainings). `--list` shows progress; `--analyze` writes the frozen
  metric table.
- `e19_prefix_vs_window.py` — the paired pilot isolating one divergence:
  the released temporal indexing (`legacy_prefix`) against the frame the sampler
  actually selected (`correct_window`), with byte-identical data in both arms.
  The launcher runs its identity gates before it starts an arm; the public
  certificates record the outcomes but contain no independent timestamp.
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
- `e19_validate_strict.py` — the **local full-result** validator. It needs the
  complete strict output, frozen test trees and other files that are deliberately
  absent from this repository. `--snapshot-root
  archive/e19_protocol_snapshot_1.0.2` points it at the historical protocol;
  without that flag it reads the current tree and correctly refuses, because
  those are not the bytes that produced the result.
- `verify_public_release.sh` — the CPU-only public-release verifier. It runs
  from this repository alone and checks the E18 derivation, the 11-file E19
  public subset, E19 table arithmetic, certificates/configuration records,
  manifest records, both historical source snapshots and the internal-inventory
  metadata. It explicitly does not claim to verify omitted checkpoints,
  source/test frames or inference images.

## Reproducing

Start with the public, fail-closed check:

```bash
./verify_public_release.sh
```

It needs only Bash, Python 3 and the files in this repository. The measurements
covered by that command can be re-derived without a GPU:
`make_noisefloor_table.py` recomputes the released E18 variability summary from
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

**Paired prefix-vs-window experiment (E19)** — 6 trainings and 3 paired seeds.
The local campaign log records certification before each reported arm, while the
public certificates themselves do not independently timestamp that chronology.
Mean paired delta (`correct_window` minus `legacy_prefix`):

| Metric | Mean delta | Range over seeds | Better direction |
|---|---:|---|---|
| PSNR | +0.5346 | -0.1011 … +0.9827 | higher |
| SSIM | +0.0248 | +0.0041 … +0.0630 | higher |
| LPIPS | -0.0159 | -0.0433 … -0.0014 | lower |
| DISTS | -0.0065 | -0.0212 … +0.0056 | lower |

The released launcher and six configurations document the implemented design:
the two arms, three paired seeds, alternating execution order and frozen-bank
identities. These files do **not** independently establish when those choices
were fixed. Nor do they contain a dated primary endpoint, unit-of-replication or
exclusion-rule declaration. We therefore do not call this a pre-registration or
claim that standing for it. LPIPS is the endpoint used by the retrospective
descriptive closeout.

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
> affected — which is exactly why it survived. The public
> `verify_public_release.sh` check now validates every seed-labelled E19 cell
> against the deposited CSVs.

The evaluation was run twice: a preliminary pass retained locally as
`e19_prefix_vs_window_preliminary_20260727`, and a strict pass that additionally
digests the weights each arm loads and hashes the frozen test trees, metric
weights and environment before inferring. The two agree on all twelve paired
deltas bit-identically. This repository releases the strict pass's **11-file
tabular/provenance subset** plus an inventory of the complete local result. It
does not release the checkpoints, frozen test trees, 10,080 inference images or
the remaining strict-output files, so the full strict validation remains a local
result rather than a publicly executable check.

## Licences

Code: MIT (`LICENSE`). Derived measurements: CC BY 4.0. Source datasets,
archival footage, the artefact template bank and the audited repositories belong
to others and are not redistributed — the details, and how to obtain each, are
in `LICENSE-DATA`.
