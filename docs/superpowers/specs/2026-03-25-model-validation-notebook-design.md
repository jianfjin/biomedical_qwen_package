# Model Validation Notebook Design

Date: 2026-03-25  
Status: Draft for review

## Goal

Create a Jupyter notebook that validates a trained biomedical LoRA model using dataset files in `data/dataset` with:

1. Binary classification evaluation on trial-success data (`AUC`, `ROC`, `PR-AUC`, etc.)
2. SFT-style text-quality evaluation on instruction data
3. LLM-as-judge evaluation for qualitative scoring

The notebook should load:

- Base model: `unsloth/Qwen2.5-1.5B-Instruct`
- Adapter path: user-provided (default can point to `outputs/smoke`)

## Scope

### In scope

- One notebook that runs both evaluation tracks.
- Reusable helper functions in notebook cells.
- Deterministic, parseable output artifacts under `outputs/eval/<timestamp>/`.
- Sample mode and full mode controls.

### Out of scope

- Training changes or retraining in this notebook.
- External dashboard/UI.
- New backend service.

## Data Inputs

Primary files:

- `data/dataset/trial_success_test.csv`
- `data/dataset/sft_valid.jsonl`

Expected schemas:

- Trial CSV includes at least `trial_id` and `label` plus feature text fields (`phase`, `disease`, `intervention`, `summary`, etc.).
- SFT JSONL includes `instruction`, `input`, `output`.

## Notebook Structure

## 1) Configuration and Run Controls

- Paths for model, adapter, and datasets
- Runtime controls:
  - `quick_mode` boolean
  - `trial_sample_n`, `sft_sample_n`
  - `batch_size`, `max_new_tokens`, generation params
  - random seed
- Output folder initialization:
  - `outputs/eval/<timestamp>/`

## 2) Model Load and Inference Wrapper

- Load base model + LoRA adapter (PEFT/Transformers path compatible with current project setup).
- Single `generate_text(prompt)` wrapper used by all evaluation sections.
- Optional response caching map to avoid duplicate generation in retries.

## 3) Binary Classification Evaluation (Trial Success)

### Prompt and response contract

- Prompt contains structured trial fields from each CSV row.
- Model instructed to return strict JSON:
  - `label`: integer `0` or `1`
  - `score`: float in `[0,1]`
  - `rationale`: short text

### Robust parsing

- JSON-first parser
- Fallback extraction for malformed output
- Invalid outputs counted and logged

### Metrics

- Accuracy
- Precision / Recall / F1
- ROC-AUC
- PR-AUC (average precision)
- Brier score
- Confusion matrix

### Visualizations

- ROC curve PNG
- Precision-Recall curve PNG
- Optional confusion matrix heatmap

## 4) SFT Reference-Based Evaluation

For rows in `sft_valid.jsonl`:

- Generate prediction from `instruction + input`
- Compare against `output` (reference)

Metrics:

- ROUGE (1/2/L)
- BLEU
- BERTScore

Artifacts:

- Per-example file: prediction + reference + metric snippets
- Aggregate metrics JSON

## 5) LLM-as-Judge Evaluation

Judge the generated SFT outputs with rubric-based scoring:

- Instruction following
- Factual consistency with provided input
- Completeness
- Safety/caution

Judge output schema:

- numeric score per dimension (e.g., 1-5)
- overall score
- concise rationale

Aggregate:

- mean/std per dimension
- score distribution
- top failure pattern examples

## 6) Output Artifacts

All outputs saved under `outputs/eval/<timestamp>/`:

- `config.json`
- `trial_success_predictions.csv`
- `trial_success_metrics.json`
- `roc_curve.png`
- `pr_curve.png`
- `sft_predictions.jsonl`
- `sft_reference_metrics.json`
- `sft_judge_scores.jsonl`
- `sft_judge_metrics.json`
- `run_summary.md`

## Error Handling

- Missing file checks with clear messages before inference.
- Schema validation for both datasets.
- Parser-failure counters and failed-row export.
- Graceful interruption handling with partial artifact save.

## Performance and Cost Controls

- Default to `quick_mode=True` for iterative runs.
- Full run enabled by config toggle.
- Optional cap on judge calls to control cost/time.
- Batched inference where supported.

## Testing and Verification Plan

Notebook-level validation steps:

1. Dry-run on tiny samples (`n=20`) for both tracks.
2. Verify parser stability and zero-crash behavior on malformed generations.
3. Verify metric output files and chart files are created.
4. Validate reproducibility using fixed seed.
5. Run medium sample (`n=500`) and confirm runtime/memory stability.

## Design Rationale

- Single notebook chosen to keep one reproducible validation entrypoint.
- Modular cell design keeps maintainability while avoiding duplicated setup.
- Dual evaluation tracks align with dataset intent:
  - CSV trial labels for binary metrics
  - JSONL instruction pairs for text quality
- LLM-as-judge complements lexical metrics by capturing rubric-based quality signals.

## Implementation Notes

- Reuse existing project metric logic from `biomedical_evaluation.py` where practical.
- Keep parsing and metric code in clearly separated cells for future extraction into scripts.
- Ensure notebook can run with local adapter path without additional service dependencies.
