# Publications of the corpus

The four publications are not redistributed in this repository; each one is
available from its publisher through the DOI below. The README snapshots in
this folder are kept, because they are exported from the projects' public
repositories at the commits recorded in `../documents.csv`.

`../SHA256SUMS` still records the SHA-256 of the exact PDF that was inspected
and of the text extracted from it, so a copy obtained from the publisher can
be checked against the one the audit used. To repeat the search counts of
`../search_log.csv`, put the PDF in this folder under the file name given
below, extract its text with

```bash
pdftotext -layout <name>.pdf <name>.txt
```

and run `../verify_documentary_audit.py`, which checks the hashes and the
counts of every file that is present and reports those that are not.

| System | Publication | DOI | Version inspected | File name | SHA-256 of the inspected PDF |
|---|---|---|---|---|---|
| RTN | Z. Wan, B. Zhang, D. Chen, J. Liao. *Bringing Old Films Back to Life*. CVPR 2022. | [10.1109/CVPR52688.2022.01717](https://doi.org/10.1109/CVPR52688.2022.01717) | Computer Vision Foundation open-access version | `rtn_cvpr2022.pdf` | `807b745d814af8bd3a0b5ee109df2100da8c4d76f6eabfceb8b27c279a8f7d8c` |
| RRTN | S. Lin, E. Simo-Serra. *Restoring Degraded Old Films with Recursive Recurrent Transformer Networks*. WACV 2024. | [10.1109/WACV57701.2024.00658](https://doi.org/10.1109/WACV57701.2024.00658) | Computer Vision Foundation open-access version | `rrtn_wacv2024.pdf` | `facfac24741e0db1022bb67d5de4384101690233e64471253530de741fa39d48` |
| MambaOFR | Y. Mao, H. Luo, Z. Zhong, P. Chen, Z. Zhang, S. Wang. *Making Old Film Great Again: Degradation-aware State Space Model for Old Film Restoration*. CVPR 2025. | [10.1109/CVPR52734.2025.02611](https://doi.org/10.1109/CVPR52734.2025.02611) | Computer Vision Foundation open-access version | `mambaofr_cvpr2025.pdf` | `9bcd8da87aa9f5c8e3abbe4f4ad8efd7fe4a6767cf00690ee334360877295b1d` |
| MgfrOFR | F. Cai, Q. Zhang, K. Yang, L. Chen, Y. Ding. *Multi-Granularity Feature Decomposition with Ranking-Aware Regularization for Old Film Restoration*. Symmetry 18(7):1172, 2026. | [10.3390/sym18071172](https://doi.org/10.3390/sym18071172) | publisher's version | `mgfrofr_symmetry2026.pdf` | `7f33ec06185060db77868514a47d8b279ce10f4679173ddb09ba37afc5ec9c4c` |
