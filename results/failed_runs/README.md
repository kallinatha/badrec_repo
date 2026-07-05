# Failed / superseded runs (NOT used in the paper)

These files are kept for full transparency but are **not** part of the
published results. Do not cite figures from this folder.

## R6E_hifi_distill — failed high-fidelity distillation
The high-resolution distillation attempt (temporal-attention teacher -> GRU
student at 224px/32f) did not converge: the student collapsed to ~32.9%
accuracy. The cause was an unstable teacher-student resolution/normalisation
mismatch in this configuration.

**The valid, reported distillation result is R5D** (low-resolution student,
71.0% -> 73.4%, McNemar p=0.14, reported in the paper as "promising but not
statistically significant"). See `results/run6/R5D_distillation.csv` and the
paper, Section 5.6 / Table 7.
