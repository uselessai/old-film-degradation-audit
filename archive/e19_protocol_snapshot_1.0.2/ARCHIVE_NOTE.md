# E19 protocol snapshot — treatment-identity 1.0.2

This directory is the complete source tree of the protocol version that
certified the six E19 training arms on 26 July 2026 and that the strict
evaluation of 27 July hashed into its provenance record. All 29 files of the
release commit are here, byte-identical, listed with their digests in
`SHA256SUMS`. `README.md` is the upstream file at that commit; this note is the
only file added.

An earlier version of this archive held only the two files that E19's provenance
record happens to name. That was enough to revalidate the result but not enough
to support the sentence it was used for: certification imports the whole
package, not two modules. The full tree is archived so that the claim and the
artefact match.

## Why it exists

The protocol changed after the measurement. On 27 July, version 1.1.0 fixed a
defect in which `LoaderSpec.seed` was accepted and never applied, and introduced
the `UNDECL` gate status. Both changes touched `adapters/vp_code.py` and
`treatment_identity/checks.py`, so the working tree no longer contains the bytes
E19 froze. That is correct — the fix was necessary — but it means the strict
validator, which hashes files at their recorded absolute paths, reports the
current tree as a changed frozen input.

Nothing about the E19 numbers changed. What changed is the instrument, after the
measurement. Keeping only the newer instrument would leave the result
unverifiable; keeping only the older one would leave the defect unfixed. Both
are kept.

## Provenance

Recovered from the public repository at the commit that released 1.0.2:

```
github.com/uselessai/treatment-identity  d23a6ba
```

Every file was verified against that commit. Two of them are additionally
recorded in the evaluation's own provenance record,
`metricas/fair_eval/e19_prefix_vs_window_strict_v1/e19_evaluation_provenance.json`,
and both digests match:

| File | SHA-256 | Recorded by E19 |
|---|---|---|
| `adapters/vp_code.py` | `7ce1e6ee2957cf76…` | yes |
| `treatment_identity/checks.py` | `5b44ed6d7e930af3…` | yes |
| the other 27 files | see `SHA256SUMS` | no — verified against `d23a6ba` |

The distinction matters and is stated in the manuscript: E19 recorded the digests
of the two modules its adapter loaded directly. The rest of the tree is
recoverable because the release commit is public, not because the evaluation
pinned it.

## Revalidating the historical result

```bash
python scripts/e19_validate_strict.py \
  --result-dir metricas/fair_eval/e19_prefix_vs_window_strict_v1 \
  --snapshot-root paper/archive/e19_protocol_snapshot_1.0.2
```

`--snapshot-root` redirects the frozen protocol paths to this directory. Without
it the validator reads the current 1.1.0 tree and correctly refuses, because
those are not the bytes that produced the result.

## What each version is authoritative for

| | Produced by |
|---|---|
| E19 certificates and strict evaluation | 1.0.2 (this snapshot) |
| Gate outcomes in the manuscript's gate table | 1.1.0 (current tree) |

The manuscript states this distinction rather than implying that one version
produced everything.
