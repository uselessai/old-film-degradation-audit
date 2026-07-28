# What is not in this repository, and why

Publishing a study means publishing enough to check it, not everything that was
on the disk. Four categories are deliberately absent.

**Source frames and archival footage.** REDS, DAVIS and the archival-film clips
are not redistributed. `data/AM_procedencia_peliculas.csv` identifies the source
item and downloaded-file hash, but the released metadata does not include every
interval end, exact frame rate, extraction command or resampling choice required
for byte-identical reconstruction of the evaluation set. Rights status also
varies by film and jurisdiction. Availability on the Internet Archive is not by
itself a right to redistribute, so we record the path back to the source rather
than mirroring it.

**Model checkpoints.** The trainings produce several hundred gigabytes of
weights. They are not part of this repository or the v0.1.1 archival deposit.
The public release therefore supports inspection of the deposited metric tables
and provenance records, not re-inference from the original weights. The absolute
paths retained in configurations are provenance records, not a turnkey training
package.

**The artefact template bank.** 6,152 scans, distributed with DeepRemaster and
redistributed by two of the audited repositories. Not ours. Its provenance chain
— including which repository documents where it came from, and which does not —
is one of the article's findings, and is recorded in
`data/AK_linaje_plantilla_compartida.csv`.

**The audited repositories.** No copy of RTN, RRTN, MambaOFR or MgfrOFR is
included. What is recorded is the commit each audit ran against and what the
instrumentation observed. To repeat an audit, clone them yourself and run
[treatment-identity](https://github.com/uselessai/treatment-identity) — that is
the point of releasing the protocol separately: it does not need our data.

## What that leaves checkable without a GPU

- The released E18 run-to-run variability summary, recomputed from
  `data/AL_matriz_semillas.csv` by `scripts/make_noisefloor_table.py`.
- The released treatment-certificate records. Re-running the treatment audit
  requires independently obtained audited clones and their applicable
  third-party dependencies.
- The E19 11-file public subset, its per-clip-to-cell-to-pair arithmetic, and the
  consistency of its certificates, configurations and manifest records.
- The deposited per-clip metric tables as data. Comparisons outside E18/E19 do
  not all have a public, automated manuscript-regeneration check.

Run `./verify_public_release.sh` for exactly this public scope. The
`scripts/preflight_repro_release.sh --static/--final` and
`scripts/e19_validate_strict.py` paths are local checks that additionally need
the manuscript, source/test trees, checkpoints, logs or full strict output.
