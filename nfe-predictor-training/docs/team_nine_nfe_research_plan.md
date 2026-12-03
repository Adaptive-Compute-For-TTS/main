# Nine-budget study design and sample-size decision

Decision, 2026-12-03: begin with **1,200 human review assignments**, near the
requested lower end. No published rule can establish that a fixed number of
labels will make this particular patch predictor strong. This is a balanced
initial study followed by a measurable expansion decision.

| Unit | Initial campaign |
| --- | ---: |
| NFE budgets | 4, 6, 8, 10, 12, 16, 20, 24, 32 |
| Unique prompt families | 60 |
| Controlled target contexts | 120 |
| Contexts at first / middle / last patch | 40 / 40 / 40 |
| Distinct context-budget observations | 1,080 |
| Observations per budget | 120 |
| Independent repeat assignments | 120 |
| Total review assignments | 1,200 |
| Packs | 12 x 100 |
| Train / validation / test families | 36 / 12 / 12 |
| Train / validation / test contexts | 72 / 24 / 24 |

Each context supplies nine correlated outcomes, not nine independent prompts.
Dense budget comparisons allow non-monotonic quality: a reviewed 4-step success
does not imply an 8-step success. The source model's nine-head contract determines
the budget grid; the old four-budget labels are insufficient to activate the
other heads. Retain independent binary targets and masked BCE.

Six categories cover plain text, numbers, names/rare words, abbreviations,
prosody and phonetics. Each pack has six training contexts (three families), two
validation contexts (one family), and two test contexts (one family), plus ten
checks from its partner. Twelve original families appear only in training;
48 are newly authored, including every validation/test family. Prompt family,
not clip or patch, is the splitting unit. Current coverage is one unconditioned
teacher voice; speaker-conditioned data is a separate future cohort.

## Why not stop at 1,000, or immediately collect 2,000?

1,080 primary observations preserve all-nine-budget coverage across 120
contexts; ten-percent independent repeat assignment gives 1,200 reviews with
simple packs of 100. Cutting to 1,000 would reduce family coverage or independent
checks. Spending the entire 2,000 before seeing disagreement rates and learning
curves could waste listening time on already easy cases. This allocation is an
engineering choice, not a research-derived sufficient sample size.

The independent held-out sample is small. Even zero observed failures is not
proof of a near-zero true failure rate. Under independent Bernoulli observations,
the exact one-sided 95% upper bound after zero failures is
`1 - 0.05 ** (1/n)`: about 59 independent accepted cases are needed to put that
bound below 5%, and 299 below 1%. Family/patch correlation makes naive counts
optimistic; show family-level uncertainty and group resampling. A 24-context
test does not certify production reliability. NIST documents proportion interval
methods and exact binomial intervals:
[confidence intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm),
[exact binomial intervals](https://itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm).

## Review quality and subjective defects

Blinding, repeat judgments, quiet listening and clear instructions follow the
general motivation of [ITU-T P.808](https://www.itu.int/rec/T-REC-P.808-202106-I/en)
for crowdsourced speech assessment. This local pass/fail protocol is **not** a
P.808-compliant MOS experiment. Repeat agreement is descriptive and may be
optimistic if most cases pass. Report disagreement, unknown and defect types
alongside agreement; flag same-person repeats rather than calling them
independent. A bad reference quarantines comparative eligibility until reviewed.

Pronunciation alone is inadequate: include unnatural intonation, speaker changes,
clicks, tremor/noise and ending defects. Automatic ASR or waveform metrics can
help locate cases; neither creates a human quality label. The frozen new protocol
does not retroactively approve or combine earlier protocol identifiers.

## Modeling and expansion decision

Fit preprocessing exclusively on training families. Compare text/patch-index
and causal hidden-state features using the existing code and multiple training
seeds. The new default is a three-seed 10/8/4/9 MLP ensemble (507 parameters),
compared with the existing 10/64/32/9 ensemble (9,243 parameters). Lower capacity
is a starting candidate given 72 training contexts, not an empirical winner.
Learning curves
should subsample complete training families, keeping the same validation split,
and show variability across seeds/subsamples. Audit failures by budget and
category, not just overall accuracy. Do not impose monotone labels to inflate
apparent consistency.

Tune thresholds/calibration only on validation. The
[Guo et al. calibration study](https://proceedings.mlr.press/v70/guo17a.html)
motivates checking whether scores behave like probabilities and evaluating
temperature scaling; it does not establish that calibration fixes missing
failure detection or that 0.95 is safe here. Report Brier/reliability diagnostics,
failure recall, accepted failures, abstention and NFE cost; validate mixed-policy
audio separately before claiming perceptual quality preservation.

A frozen **optional** reserve adds 30 fresh families and 60 contexts: 540 primary
observations plus 60 audits, six more packs, **1,800 total**. It is not generated
automatically. Expand if training-family learning curves still improve, failures
are too sparse at important budgets, reviewer disagreement leaves coverage gaps,
or held-out uncertainty is too large. Decide from training/validation evidence,
not by repeatedly inspecting final test outcomes. Additional out-of-scope voices
require explicit cohort coverage and more data, not a claim based on this study.

Within the training pool, prioritize informative or undercovered contexts rather
than only easy examples; this follows the motivation of
[Settles' active-learning survey](https://burrsettles.com/pub/settles.activelearning.pdf).
Keep a representative evaluation sample and disclose selection bias. Never choose
new training examples from the frozen test set. The final report should describe
actual independent reviewed contexts and failures, not merely a headline number
of assignments.
