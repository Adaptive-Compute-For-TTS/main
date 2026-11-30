# Failure search and corrected-label training: final nightly CSV 10

The final human snapshot has **37 Pass, 9 Fail and 242 unknown outcomes** across
288 measured observations. There are 49 actual reviews, including three explicit
Unknowns, from three families and 13 comparison contexts. All nine human
failures have **WER zero**: pronunciation/intelligibility screening alone missed
the intonation, tremor, voice changes and ending problems.

[Latest data and protocol](../datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/README.md),
[updated research model](../model_artifacts/v2_csv10_research/README.md),
[feature/cost policy results](results/failure_search_csv10_2026_11_30/feature_policy_summary.csv)
and [source audit](team_dataset_reuse.md) provide the handoff.
Earlier releases remain unchanged; their label-dependent metrics are historical.

## Actual listening evidence

| NFE | Human Pass | Human Fail | Unknown outcomes |
| --- | ---: | ---: | ---: |
| 4 | 8 | 5 | 59 |
| 8 | 7 | 3 | 62 |
| 16 | 10 | 1 | 61 |
| 32 | 12 | 0 | 60 |

The NFE-4 failures are p001/seed42/patch0 (weird intonation),
p001/seed42/patch8 (intonation/tremor), p001/seed43/patch0 (off intonation),
p004/seed43/patch0 (voice changed), and p010/seed42/patch0 (voice changed).
The other failures include a weird sound, high ending pitch and a bad ending.
These are Rababb's attested listening decisions, not agent-generated verdicts.

Four contexts now show an actual NFE-4 Fail and a higher-budget Pass. In the
13 reviewed contexts, minimum observed Pass budgets are 4 in eight, 16 in two
and 32 in two; the remaining context has only an NFE-4 Fail and no reviewed Pass.
Some lower budgets are Unknown, so these are observed upper bounds, not claims
about the optimal NFE. Missing NFE-32 failures are not fabricated for balance.

The exact initial-testing protocol remains `rababb-human-listening-initial-test-v1`.
Rababb confirmed that natural intonation variation is acceptable and unnatural
or meaning-changing intonation fails. Final quality-team approval is not recorded.

## What each listening label means

Every play button plays a whole utterance containing multiple approximately
160-ms audio patches. A review row changes only its specified target patch to
the candidate budget; the other patches use 32. The whole-clip decision judges
the effect of that controlled patch intervention, including downstream effects.
It is not copied to every patch in the phrase, and it is not a label for a
whole utterance generated uniformly at that candidate budget.

The separate adaptive benchmark calls the model before each patch. Its shown
kettle examples chose 4 throughout and its unseen control chose 32 throughout.
That exercised the per-patch execution hook but did not demonstrate budget
switching within a phrase. The updated CSV-10 model also falls back to 32 at
the preset cutoff. Prompt text statistics are constant within an utterance;
patch index is the only current model input that changes between its patches.
No useful learned within-phrase adaptation has yet been established.

### Why the corrected selector returns 32

Default inference explicitly uses reference NFE 32 until experimental selection
is enabled. With experimental selection enabled at the preset .95 cutoff,
48 of 72 pilot contexts are outside the training feature ranges and the other
24 have no qualifying score. This is a fallback decision, not a learned claim
that NFE 32 is optimal or has a 95% probability of passing.

Rababb's within-phrase differences are present in the labels. For the kettle
prompt at seed 42, NFE 4 failed at patches 0 and 8 and passed at patch 15.
The corrected model's respective NFE-4 scores are .5542, .5774 and .5974.
It weakly separates those examples, but all fall short of .95. These are
in-sample scores, not evidence of generalization. The cutoff is a preset and
has not been calibrated to actual quality risk.

The feature limitation is observable too: p004, patch 0, NFE 4 passed at seed
42 and failed at seed 43. Both receive exactly the same six model inputs and
therefore exactly the same scores. A text-plus-index model can estimate an
average risk but cannot distinguish those two states. Merely training longer
did not resolve the held-out failures; the development study here records
the actual epoch and feature comparisons.

The next model experiment should capture compact **pre-patch** semantic/LLM
hidden-state summaries and available conditioning/progress features alongside
the current baseline. Existing records store hidden-state hashes for identity,
not the tensors needed to train that variant; new state-feature collection is
required. A seed identifier alone would be a poor shortcut. Target-patch audio
and its waveform scores must remain diagnostics, since they are unavailable
when choosing that patch's NFE.

Broader reviewed prompts, positions and seeds should then support comparisons
against the same baseline, calibration on separate data, and an untouched test
of quality failures versus compute. Finally, the selected policy needs new
end-to-end rollouts with its own earlier NFE choices: these labels currently
describe interventions following an NFE-32 prefix. Lowering the cutoff alone
would not validate those changed trajectories.

[Exact scores and fallback reasons](results/failure_search_csv10_2026_11_30/selector_fallback_diagnosis.json)
are reproduced with `python -m scripts.explain_selector_fallback --bundle <bundle>
--observations <CSV-10 JSONL> --output <new JSON file>`.

The 46 known outcome rows represent 38 unique candidate waveforms. In particular,
the 12 known NFE-32 rows reuse four reference recordings across target positions.
They are not 12 independent reference utterances. Shared prompts, seeds,
prefixes and reference audio make the reviewed sample correlated.

## How automatic review was used

`quality_audit.search_failures` inspects all budgets, flags signal/ASR problems,
paired naturalness drops and spectral/ending changes, then includes lower-risk
controls in an audio-bound review queue. Flags and `no_issue_detected` remain
separate from `human_quality_pass`; neither creates a training target.

The exploratory thresholds (0.5 naturalness drop, 6 dB spectral/ending difference,
0.1 absolute WER/CER) are transparent search aids, not calibrated acceptance
criteria. In this reviewed sample the flags catch all five NFE-4 failures but
miss two of three NFE-8 failures and the NFE-16 failure. They also flag three
human Pass samples. This is a small, selected, correlated sample, not validated
recall/specificity or a population failure rate.

Original waveforms, spectra, pYIN/voicing and ending diagnostics are retained.
Confidence in the pitch estimates is sparse; a spectral/pitch difference can be
benign prosody. Post-generation diagnostics do not enter the pre-generation MLP.
The actual shared extractor still takes five text statistics plus patch index;
no hidden TTS state or target audio was silently added.

## Corrected policy versus cost

| Policy on CSV 10 | Isolated emitted NFE saved | Selected Pass | Selected Fail | Unknown |
| --- | ---: | ---: | ---: | ---: |
| Old v1.1, experimental cutoff .95 | 0.709% | 8 | 4 | 60 |
| Updated canonical candidate, cutoff .95 | 0% | 12 | 0 | 60 |

Both audits reuse training families. Zero reviewed selected failures with 60
unknowns is not proof of quality preservation: the new candidate's possible
whole-cohort failure fraction spans 0–83.3%. That is a logical bound, not a
confidence interval. The old v1.1 model's previous zero-failure table applied to
earlier Pass decisions that the reviewer subsequently corrected.

These costs count actual emitted patches in single-target-patch interventions,
with other patches held at 32. They are not full-policy generation-time savings.
The earlier 70%/83% full-generation timing results used a different trajectory
and unreviewed audio; they do not validate quality after these corrections.

## Repeated model and feature experiments

The same six-input/nine-output MLP and masked-loss trainer were reused.
Three development families and seeds 42/43/44 compared 20/100/300 epochs;
the canonical candidate selected 20 epochs and fixed seed 42. Its mean
development Brier is 0.185978, versus 0.195652 for always-Pass. Seed-42 family
holdouts still miss all nine failures at a 0.5 probability cutoff. These folds
were already used for model selection and are not final held-out evaluation.

All six feature recipes were rerun, producing **72 fits**:

| Recipe | Mean development Brier | Seed SD | Failures missed at .5, seeds 42/43/44 |
| --- | ---: | ---: | --- |
| Basic counts + patch index | 0.185978 | 0.040636 | 9 / 9 / 8 |
| Rich counts | 0.232426 | 0.004648 | 9 / 4 / 3 |
| Basic + rich | 0.179728 | 0.013639 | 9 / 6 / 5 |
| PCA1(basic + rich) | 0.176298 | 0.004074 | 4 / 7 / 8 |
| Static Potion embeddings | 0.304753 | 0.023292 | 4 / 5 / 6 |
| PCA1(raw Potion embeddings) | 0.178513 | 0.003874 | 4 / 7 / 9 |

PCA1 is now feasible in all folds because each training fold contains two
distinct texts; earlier two-family studies had zero text variance in one-family
training folds. PCA1 counts have the lowest observed mean Brier, but no recipe
passes a final quality gate. The canonical model remains the numerical handoff
baseline; it is not claimed to be the best quality predictor.

The feature policy audit evaluates 72 saved models and **108 summaries**:
six recipes × three seeds × two scopes × three cutoffs (.5/.75/.95). Each
range guard uses only its own training IDs. At .95 all development policies
fall back to 32. Lower cutoffs sometimes reduce isolated NFE counts, but selected
outcomes are often unknown and some seeds select known failures. Some interventions
even increase total NFE because output lengths change. No cutoff is calibrated
or chosen from these results.

Warm basic feature/normalization/NumPy-forward overhead was about 0.043 ms median,
versus about 0.154 ms for raw Potion embeddings. These microbenchmarks ran while
GPU discovery was active; they are contextual local measurements. Exact timings
and frozen feature/preprocessing configurations are in the raw feature report.
The updated canonical model exactly matched Tony's pinned NumPy adapter on
72 cases, but full policy/worker integration is not claimed.

## Additional controlled audio discovery

A separate seed-44 run tests numbers, a question and a tongue twister at
early/middle/late target patches, budgets 4/8/16/32. The working ROCm runner uses
one CPU thread and requires an exact canonical reference check. Earlier failed
or incomplete initialization attempts are excluded; no equivalence tolerance
was relaxed. Old listening labels are never applied to newly generated audio.

This revision includes one complete four-budget price-prompt preview with
matched state/noise and automatic scoring. All four have WER zero. NFE 4 has a
slightly better naturalness estimate than its reference but a substantial
spectral difference; it remains unreviewed. This is a useful contrast with the
older seed-43 naturalness flag, not a declared perceptual success.

The complete run now contains **36 observations in nine comparison contexts**.
The native GPU process exited zero, reference equivalence is exact, and all
36 recorded state/noise/audio matches passed. Automatic screening flags three
NFE-4 cases and two NFE-8 cases for listening; it finds no issue in three,
four and six candidates at NFEs 4, 8 and 16 respectively. Each budget also has
three rows with a reference problem, which must be investigated separately.
These are diagnostic categories, not Pass/Fail labels. All 36 outcomes remain
unknown and are excluded from model training.

The [completed collection evidence](results/failure_search_csv10_2026_11_30/new_discovery_verification.json)
and [printable report](results/failure_search_csv10_2026_11_30/NFE_RESEARCH_REPORT.pdf)
accompany the portable listening package in Downloads. No paid service, driver
change or GPU dependency was added to the CPU training environment.

## Reproduce and verify

Follow [CPU_SETUP.md](../CPU_SETUP.md), use Python 3.11 and pinned requirements.
The current model branch passes **245 CPU tests, zero failures, five optional
skips**. The shared data/setup branch passes 194 tests with three optional skips.
Actual CSV-10 CPU smoke, masked gradients, checkpoint reload and NumPy export
pass. Mac wheels were reviewed; no Mac tests were executed.

From `nfe-predictor-training/`, use a new output directory each time:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe -m experiments.build_candidate --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/observations.training_v2.jsonl --output artifacts/csv10-candidate-new --version v2-csv10-research
.\.venv\Scripts\python.exe -m experiments.partial_review --observations datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/observations.training_v2.jsonl --output artifacts/csv10-feature-study-new --features "text5,rich,text5+rich,pca1(text5+rich)"
```

The pinned optional Potion source and embedding flags are described in
[the feature guide](partial_review_experiments.md). The same source hashes were
reused, with no new embedding/model download. Run
`experiments.feature_policy_audit` on the saved study to reproduce the policy
comparison; exact JSON/CSV evidence is in
[the results directory](results/failure_search_csv10_2026_11_30/verification.json).
`scripts/check_tony_parity.py` reads Tony's pinned source from local Git and
does not modify his branch. Audio diagnostics use the separate quality environment.

The organization source audit found useful request-level archives and code,
including 486 provisional whole-clip labels, but no extra compatible reviewed
patch dataset at the inspected commits. Such labels were not copied into patch
targets. Broader independent reviewed families, final protocol approval,
calibration and an untouched final evaluation remain the scientific next steps.
