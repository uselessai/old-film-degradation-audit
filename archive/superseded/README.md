# Superseded scripts

Kept because nothing here is deleted, not because anything here should be run.

## `make_e19_report.py`

A second generator of `elsarticle/generated_e19.tex`, written before the strict
re-evaluation. It reads `metricas/fair_eval/e19_prefix_vs_window`, a directory
that the strict campaign replaced with
`e19_prefix_vs_window_strict_v1`, so `--check` returned `RC=2` on a path that no
longer exists.

Two scripts writing one generated file is the hazard this article is about: the
file would carry whichever generator ran last, and each would report itself
current. `scripts/make_e19_table.py` is the single authoritative generator; it
declares the seed order once, emits the column header from that same constant,
and re-parses its own output against the source CSV. This copy is archived so
the history stays legible.

The twelve paired deltas are identical in both directories. Retiring this
consumer changed no reported number.
