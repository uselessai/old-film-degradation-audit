# Withdrawn analyses

Two analyses were reported in the first version of this study and are withdrawn
from its argument. They are indexed here, and printed in full in the article's
appendix, so that readers who inspect the released tables can find the numbers
we computed rather than a gap. Checkpoints are not part of this release.

Neither is a scientific result of this work. Neither should be cited as evidence.

## 1. Two-factor variance decomposition

**Claimed:** 82–92% of between-model variance attributable to the architecture
factor, in a two-way decomposition over architecture and training regime.

**Why withdrawn:** its column factor does not represent distinct treatments — the
audit shows the three columns are realisations of one generator. Two of its nine
cells are the same treatment trained twice, because one loader ignores the
pre-computed-input flag its configuration sets. Its row factor confounds
architecture with loader behaviour, batch size, losses and a 14–20× difference in
delivered data. The decomposition is arithmetically well defined and
substantively uninterpretable.

**Source data:** `data/AE_anova_regimen_arquitectura.csv`,
`data/AG_anova_bootstrap_ci.csv`.

**Replaced by:** run-to-run variability reported directly, in the article.

## 2. Checkpoint-budget sweep and its 50k extension

**Claimed:** the nine-cell ordering settles from 10k iterations onward; a column
contrast reverses between 20k and 50k.

**Why withdrawn:** a rank correlation over an ordering whose factor is inert
measures the stability of a ranking of random draws, not of a comparison. The
reported sign change between 20k and 50k is a reordering of draws: the two arms
per column differ in training stochasticity alone, and the run-to-run ranges are
large enough to reorder cells by more than the gap in question.

**Source data:** `data/AJ_conv50k_contraste.csv`, `data/AJ_conv50k_orden.csv`,
`data/AJ_conv50k_trayectorias.csv`.

**Replaced by:** the multi-seed campaign, which establishes the surviving
conclusion — that a contrast measured at one budget and one seed is not a
statement about convergence — without assuming the columns differ.

## Why these are kept rather than deleted

Withdrawing an analysis after discovering its factor was inert is the same
operation this study recommends performing *before* spending the compute: ask
whether the treatment is real, and refuse to interpret the table if it is not. We
could not ask it in advance because no tool asked it. That is what the protocol
released alongside this work is for.
