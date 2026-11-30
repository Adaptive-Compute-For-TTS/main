# NFE predictor v1.1: actual budget recommendations

**Corrected-label update:** The [CSV-10 reviews](../../datasets/patch_pilot_v1/review_updates/2026-11-30_csv10/README.md)
supersede several original Pass decisions, including five at NFE 4. Against
these corrected labels, this frozen model's experimental policy selects four
reviewed failures. Its original weights/audit are retained unchanged; earlier
zero-failure metrics describe their older label snapshot. Default fallback is 32.

[Download the updated selector package](WATai_NFE_Predictor_v1_1_Candidate.zip).
This adds the missing NFE decision layer to the existing trained model. The
100-epoch/seed-42 weights, checkpoint, normalization and human labels are
**byte-for-byte unchanged**; [release evidence](release_report.json) records their hashes.

After unzipping, with Python 3.11 and NumPy 2.2.6:

```bash
# Reference mode: returns nfe=32 with a reason.
python predict.py --prompt "The kettle is already on the stove." --patch-index 0

# Experimental adaptive mode: this example returns nfe=4.
python predict.py --prompt "The kettle is already on the stove." --patch-index 0 --experimental
```

Experimental mode chooses the **smallest supported NFE** whose pass estimate
meets `--threshold` (default 0.95). It does not choose the largest probability.
Budgets without observed training labels are excluded. No qualifying budget,
or inputs beyond recorded training feature ranges, means reference NFE 32.

The cutoff is an uncalibrated preset, not a 95% speech-quality guarantee.
The range guard is not a validated OOD detector; reference NFE 32 is not a
guarantee of acceptable audio either. Deployment-ready remains false.

```python
from predict import PredictorBundle

model = PredictorBundle(".")
result = model.recommend("The kettle is already on the stove.", 0, experimental=True)
print(result["nfe"], result["reason"])
```

`recommend()` and the default CLI return integer `nfe` and `recommended_nfe`
fields. `score()` / `--scores-only` preserve the old probability-only API.
Use the recommendation for its target patch; full-utterance adaptive rollout
and Tony's live patch-worker integration remain untested.

See [the selection policy report](../../docs/nfe_selection_policy.md) and
[machine-readable outcomes](policy_evaluation.json). The current model still
has only 29 known labels from two prompt families. The nine reviewed chosen
outcomes passed, but all nine comparisons were used in training; the fixed-4
baseline also passed those same reviewed outcomes. This is not held-out proof.

## Reproduce packaging without retraining

On `rababb/feature/nfe-predictor-training`, from `nfe-predictor-training/`:

```powershell
.\.venv\Scripts\python.exe -m experiments.add_selection_policy --source model_artifacts/v1_candidate --output artifacts/selector-new
```

The original v1 archive is retained as the immutable trained-weight source.
No generated audio or external quality-model weights are in the new ZIP.
