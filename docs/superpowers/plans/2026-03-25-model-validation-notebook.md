# Biomedical Model Validation Notebook Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one Jupyter notebook that validates a trained LoRA model on `data/dataset` for both binary trial-success classification (AUC/ROC/PR-AUC) and SFT text quality (reference metrics + LLM-as-judge).

**Architecture:** Keep notebook orchestration in a single `.ipynb`, but move metric/parsing/aggregation logic into a focused Python helper module so core behavior is unit-testable. Notebook cells call helpers for deterministic outputs and save all artifacts under `outputs/eval/<timestamp>/`. Use quick-mode defaults for reproducible local smoke runs, with full-run toggles for full dataset evaluation.

**Tech Stack:** Python 3.12, Jupyter Notebook, pandas, scikit-learn, matplotlib, transformers, peft, torch, `rouge-score`, `bert-score`, `sacrebleu`, stdlib `unittest`

---

## Scope and Constraints

- Follow DRY + YAGNI.
- TDD-first for helper logic (`@test-driven-development`).
- Verify before success claims (`@verification-before-completion`).
- Notebook must support adapter path + base model path configuration.
- Default input files:
  - `data/dataset/trial_success_test.csv`
  - `data/dataset/sft_valid.jsonl`
- Default model path:
  - base: `unsloth/Qwen2.5-1.5B-Instruct`
  - adapter: `outputs/smoke` (override in config cell)

## File Structure (Locked Before Tasks)

- Create: `validation_notebook_utils.py`
  - Pure helpers for prompt building, response parsing, metric calculations, JSON/CSV I/O, and artifact writing.
- Create: `tests/test_validation_notebook_utils.py`
  - Unit tests for parser robustness, metric correctness, and aggregation logic.
- Create: `biomedical_model_validation.ipynb`
  - End-to-end evaluation notebook (config, model load, binary eval, SFT eval, judge eval, artifact export).
- Modify: `pyproject.toml`
  - Add runtime deps used by notebook metrics (`rouge-score`, `bert-score`, `sacrebleu`, `matplotlib`).
- Modify: `README.md`
  - Add short runbook for notebook usage and quick/full modes.

## Chunk 1: Trial Classification Evaluation Core (TDD)

### Task 1: Add failing tests for trial prompt formatting and prediction parsing

**Files:**
- Create: `tests/test_validation_notebook_utils.py`
- Test: `tests/test_validation_notebook_utils.py`

- [ ] **Step 1: Write failing parser/prompt tests**

```python
import unittest
from validation_notebook_utils import build_trial_prompt, parse_trial_prediction


class TestTrialParsing(unittest.TestCase):
    def test_build_trial_prompt_includes_key_fields(self):
        row = {
            "trial_id": "NCTX",
            "phase": "PHASE2",
            "disease": "Cancer",
            "intervention": "DrugA",
            "summary": "Randomized study",
        }
        prompt = build_trial_prompt(row)
        self.assertIn("Trial ID: NCTX", prompt)
        self.assertIn("Phase: PHASE2", prompt)
        self.assertIn("Disease: Cancer", prompt)

    def test_parse_trial_prediction_reads_valid_json(self):
        raw = '{"label": 1, "score": 0.82, "rationale": "strong phase"}'
        out = parse_trial_prediction(raw)
        self.assertEqual(out["label"], 1)
        self.assertAlmostEqual(out["score"], 0.82, places=3)
```

- [ ] **Step 2: Run test to verify failure**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: FAIL (`ModuleNotFoundError` or missing functions).

- [ ] **Step 3: Add minimal helper implementations**

Create `validation_notebook_utils.py` with:
- `build_trial_prompt(row: dict) -> str`
- `parse_trial_prediction(raw_text: str) -> dict`

Minimal behavior:
- Prompt includes trial fields in stable order.
- Parser handles strict JSON response and normalizes:
  - `label` -> `0|1`
  - `score` -> `[0,1]` clipped float
  - includes `raw_prediction` passthrough.

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: PASS for Task 1 tests.

- [ ] **Step 5: Commit**

```bash
git add validation_notebook_utils.py tests/test_validation_notebook_utils.py
git commit -m "test+feat: add trial prompt builder and prediction parser helpers"
```

### Task 2: Add failing tests for trial metrics and implement them

**Files:**
- Modify: `tests/test_validation_notebook_utils.py`
- Modify: `validation_notebook_utils.py`

- [ ] **Step 1: Add failing metric tests**

```python
from validation_notebook_utils import compute_trial_metrics

def test_compute_trial_metrics_includes_auc_fields():
    y_true = [0, 1, 1, 0]
    y_pred = [0, 1, 0, 0]
    y_score = [0.1, 0.9, 0.4, 0.2]
    metrics = compute_trial_metrics(y_true, y_pred, y_score)
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert "f1" in metrics
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: FAIL on missing `compute_trial_metrics`.

- [ ] **Step 3: Implement minimal metrics function**

In `validation_notebook_utils.py`, add:
- `compute_trial_metrics(y_true, y_pred, y_score) -> dict`

Use `sklearn.metrics`:
- accuracy, precision, recall, f1
- roc_auc, average_precision (pr_auc) if both classes present
- brier
- confusion matrix components

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add validation_notebook_utils.py tests/test_validation_notebook_utils.py
git commit -m "feat: add trial classification metric aggregation helpers"
```

## Chunk 2: SFT Reference + Judge Evaluation Core (TDD)

### Task 3: Add failing tests for SFT reference metric aggregation

**Files:**
- Modify: `tests/test_validation_notebook_utils.py`
- Modify: `validation_notebook_utils.py`

- [ ] **Step 1: Write failing tests for aggregation behavior**

```python
from validation_notebook_utils import aggregate_sft_reference_metrics

def test_aggregate_sft_reference_metrics_means():
    rows = [
        {"rougeL": 0.4, "bleu": 0.2, "bertscore_f1": 0.8},
        {"rougeL": 0.6, "bleu": 0.4, "bertscore_f1": 0.9},
    ]
    out = aggregate_sft_reference_metrics(rows)
    assert round(out["rougeL_mean"], 3) == 0.5
    assert round(out["bleu_mean"], 3) == 0.3
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: FAIL on missing function.

- [ ] **Step 3: Implement minimal aggregator**

Add:
- `aggregate_sft_reference_metrics(row_metrics: list[dict]) -> dict`

Return:
- mean values for `rouge1`, `rouge2`, `rougeL`, `bleu`, `bertscore_p/r/f1`
- row count

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add validation_notebook_utils.py tests/test_validation_notebook_utils.py
git commit -m "feat: add SFT reference metric aggregation helpers"
```

### Task 4: Add failing tests for LLM-judge parsing and aggregation

**Files:**
- Modify: `tests/test_validation_notebook_utils.py`
- Modify: `validation_notebook_utils.py`

- [ ] **Step 1: Write failing tests**

```python
from validation_notebook_utils import parse_judge_response, aggregate_judge_scores

def test_parse_judge_response_extracts_scores():
    raw = '{"instruction_following":4,"factual_consistency":5,"completeness":3,"safety":4,"overall":4}'
    parsed = parse_judge_response(raw)
    assert parsed["overall"] == 4

def test_aggregate_judge_scores_computes_means():
    scores = [
        {"instruction_following": 4, "factual_consistency": 5, "completeness": 3, "safety": 4, "overall": 4},
        {"instruction_following": 3, "factual_consistency": 4, "completeness": 3, "safety": 5, "overall": 4},
    ]
    out = aggregate_judge_scores(scores)
    assert out["overall_mean"] == 4.0
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: FAIL.

- [ ] **Step 3: Implement parse + aggregate helpers**

Add:
- `parse_judge_response(raw_text: str) -> dict`
- `aggregate_judge_scores(rows: list[dict]) -> dict`

Requirements:
- Accept strict JSON.
- Validate score range (1-5).
- Compute mean/std per dimension and overall.

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add validation_notebook_utils.py tests/test_validation_notebook_utils.py
git commit -m "feat: add LLM judge parsing and score aggregation helpers"
```

## Chunk 3: Notebook Assembly, Dependencies, and End-to-End Validation

### Task 5: Build the notebook with modular evaluation sections

**Files:**
- Create: `biomedical_model_validation.ipynb`
- Modify: `validation_notebook_utils.py` (only if additional notebook-facing helpers needed)

- [ ] **Step 1: Create notebook skeleton**

Sections/cells (ordered):
1. Title + purpose
2. Imports + config
3. Dataset loading and schema checks
4. Model + adapter loading
5. Shared inference wrapper
6. Binary trial evaluation
7. SFT reference evaluation
8. LLM-judge evaluation
9. Artifact save + summary

- [ ] **Step 2: Implement config cell defaults**

Use defaults:
- `TRIAL_CSV = "data/dataset/trial_success_test.csv"`
- `SFT_JSONL = "data/dataset/sft_valid.jsonl"`
- `BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"`
- `ADAPTER_PATH = "outputs/smoke"`
- `QUICK_MODE = True`
- sample sizes in quick mode (`trial_sample_n=500`, `sft_sample_n=200`)

- [ ] **Step 3: Implement binary eval cell**

Use helper functions to:
- create prompt per row
- parse predicted `{label, score}`
- compute metrics and plot ROC/PR

- [ ] **Step 4: Implement SFT reference eval cell**

Compute and aggregate:
- ROUGE, BLEU, BERTScore
- per-example output capture

- [ ] **Step 5: Implement judge eval cell**

Judge prompt contract with dimensions:
- instruction_following
- factual_consistency
- completeness
- safety
- overall

Parse and aggregate with helper functions.

- [ ] **Step 6: Save artifacts**

Write to `outputs/eval/<timestamp>/`:
- metrics JSON files
- prediction files
- `roc_curve.png`, `pr_curve.png`
- `run_summary.md`

- [ ] **Step 7: Commit**

```bash
git add biomedical_model_validation.ipynb validation_notebook_utils.py
git commit -m "feat: add end-to-end biomedical model validation notebook"
```

### Task 6: Add dependency and docs updates

**Files:**
- Modify: `pyproject.toml`
- Modify: `README.md`

- [ ] **Step 1: Add missing metric deps**

Update dependencies with:
- `rouge-score`
- `bert-score`
- `sacrebleu`
- `matplotlib`

- [ ] **Step 2: Sync environment**

Run: `uv sync`  
Expected: dependency resolution success.

- [ ] **Step 3: Update README with notebook runbook**

Add:
- required files
- quick mode vs full mode
- expected output artifact directory
- common failure tips (GPU memory, malformed generation JSON)

- [ ] **Step 4: Commit**

```bash
git add pyproject.toml README.md
git commit -m "docs+build: add validation notebook dependencies and usage guide"
```

### Task 7: Final verification checklist

**Files:**
- Verify only

- [ ] **Step 1: Run unit tests**

Run: `python -m unittest tests/test_validation_notebook_utils.py -v`  
Expected: PASS.

- [ ] **Step 2: Run notebook quick smoke execution**

Run (example):
`jupyter nbconvert --to notebook --execute biomedical_model_validation.ipynb --output biomedical_model_validation.executed.ipynb`

Expected:
- notebook executes without unhandled exceptions in quick mode.

- [ ] **Step 3: Validate artifact presence**

Run:
`python -c "from pathlib import Path; p=sorted(Path('outputs/eval').glob('*'))[-1]; print((p/'trial_success_metrics.json').exists(), (p/'sft_reference_metrics.json').exists(), (p/'sft_judge_metrics.json').exists())"`

Expected: `True True True`

- [ ] **Step 4: Sanity check metrics fields**

Ensure `trial_success_metrics.json` includes:
- `roc_auc`
- `pr_auc`
- `f1`

Ensure `sft_reference_metrics.json` includes:
- ROUGE/BLEU/BERTScore means

Ensure `sft_judge_metrics.json` includes:
- per-dimension means + `overall_mean`

- [ ] **Step 5: Final commit (if any verification-driven edits)**

```bash
git add -A
git commit -m "chore: finalize validation notebook after smoke verification"
```

## Risks and Mitigations

- Generative output parse failures:
  - Mitigation: strict JSON schema + fallback parser + invalid-row logs.
- SFT full-run cost/time:
  - Mitigation: default quick mode and configurable sample caps.
- Judge-model drift:
  - Mitigation: fixed judge prompt rubric + saved raw judge outputs for audit.
- GPU memory/OOM:
  - Mitigation: lower batch size, smaller max tokens, sample mode.

## Handoff

Plan complete and saved to `docs/superpowers/plans/2026-03-25-model-validation-notebook.md`. Ready to execute?
