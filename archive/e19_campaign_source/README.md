# Historical E19 campaign source

These are the exact launcher and evaluation-driver bytes recorded by the strict
E19 preflight and used for the reported campaign:

- `e19_prefix_vs_window.py` — SHA-256
  `51a7ccd1193b23ae616a573efbda7412570539f1d768a88a5668aa81688a083d`
- `e19_evaluate.py` — SHA-256
  `83d2c1ceaf52952760b5cf5ed0882ff40c92275cddfbbf286e8febfac5075d4e`

They are preserved byte-for-byte, including historical comments that described
parts of E19 as prospective or pre-specified. Those comments overstate the
available chronology: the release contains no dated primary-endpoint,
unit-of-replication or exclusion-rule record. The active v0.1.2 copies under
`scripts/` correct that narrative without pretending that the corrected bytes
produced the historical result.

`SHA256SUMS` validates this two-file source snapshot. The complete strict result
still requires local-only checkpoints, test trees and outputs; archiving these
two scripts does not make those omitted bytes public.
