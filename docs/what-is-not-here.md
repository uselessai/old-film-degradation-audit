# What is not in this repository, and why

Publishing a study means publishing enough to check it, not everything that was
on the disk. Four categories are deliberately absent.

**Source frames and archival footage.** REDS, DAVIS and the public-domain film
clips are not redistributed. Their provenance is recorded well enough to rebuild
the evaluation set: `data/AM_procedencia_peliculas.csv` gives item identifier,
file name, time interval and hash per clip. Availability on the Internet Archive
is not by itself a right to redistribute, so we record the path back to the
source rather than mirroring it.

**Model checkpoints.** The trainings produce several hundred gigabytes of
weights. What the article claims about them is in the metric tables, which are
here; the weights are available on request and go to the archival deposit.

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

- Every figure in the manuscript's run-to-run variability table, recomputed from
  `data/AL_matriz_semillas.csv` by `scripts/make_noisefloor_table.py`.
- Every treatment certificate, re-derivable from public clones in seconds.
- Every per-clip metric behind every comparison in the article.
