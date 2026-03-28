# AACT Evidence Rebalance Script Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a standalone AACT rebalance CLI in `pipelines/data_processing` that adjusts only evidence-strength task rows toward `low=25%`, `moderate=35%`, `uncertain=40%` while preserving all non-evidence rows unchanged.

**Architecture:** Mirror the proven CTIS rebalance structure in a separate AACT script with AACT-specific default paths (`data/dataset/clinicaltrials`). Keep deterministic downsampling, strict validation, and manifest reporting identical in behavior to reduce risk and simplify a future generic-module merge.

**Tech Stack:** Python 3.12+, stdlib (`argparse`, `json`, `random`, `re`, `pathlib`, `datetime`), `unittest`, `pytest` runner

---

## Scope and Constraints

- Separate script now (`rebalance_aact_sft.py`), no shared-module refactor.
- Rebalance only instruction:
  - `Assess the evidence strength of this clinical trial using only the provided trial record.`
- No synthetic upsampling.
- Deterministic with seed.
- Fail-fast with actionable errors.
- References: `@test-driven-development`, `@verification-before-completion`.

## File Structure (Locked Before Tasks)

- Create: `pipelines/data_processing/rebalance_aact_sft.py`
  - CLI + validation + selection + output/manifest writing.
- Create: `tests/test_rebalance_aact_sft.py`
  - Unit + end-to-end temporary-file tests.
- Modify: none required in first pass.

## Chunk 1: Parser + Selector Core

### Task 1: Add failing tests for parser and row partition

**Files:**
- Create: `tests/test_rebalance_aact_sft.py`
- Test: `tests/test_rebalance_aact_sft.py`

- [ ] **Step 1: Write failing parser tests**

Include tests for:
- extracting `moderate` from `Evidence strength: moderate`
- rejecting unsupported label (`high`)
- partitioning evidence vs non-evidence rows

Use import target:
- `pipelines.data_processing.rebalance_aact_sft`

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: FAIL because script does not exist yet.

- [ ] **Step 3: Implement minimal script skeleton**

In `rebalance_aact_sft.py` implement:
- `EVIDENCE_INSTRUCTION`
- `extract_evidence_label`
- `partition_rows`
- basic schema validation helper

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: PASS for parser tests.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_aact_sft.py tests/test_rebalance_aact_sft.py
git commit -m "feat: add AACT rebalance parser and row partition helpers"
```

### Task 2: Add failing tests for deterministic evidence selection

**Files:**
- Modify: `tests/test_rebalance_aact_sft.py`
- Modify: `pipelines/data_processing/rebalance_aact_sft.py`

- [ ] **Step 1: Add failing selection tests**

Test behaviors:
- deterministic selected rows with same seed
- distribution moved toward 25/35/40 with tolerance
- no selected label exceeds available count

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: FAIL on missing selector logic.

- [ ] **Step 3: Implement selector**

Implement:
- target-ratio validation
- label grouping
- target count calculation
- deterministic downsampling by label
- selection metadata (`before_counts`, `after_counts`, `dropped_counts`)

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: PASS for selector tests.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_aact_sft.py tests/test_rebalance_aact_sft.py
git commit -m "feat: add deterministic AACT evidence rebalance selector"
```

## Chunk 2: CLI + Files + Manifest

### Task 3: Add failing tests for CLI end-to-end behavior

**Files:**
- Modify: `tests/test_rebalance_aact_sft.py`
- Modify: `pipelines/data_processing/rebalance_aact_sft.py`

- [ ] **Step 1: Write failing CLI tests**

Use temporary input JSONL with:
- fixed extract/summarize rows
- skewed evidence rows

Assert:
- output JSONL written
- manifest written
- non-evidence rows exactly preserved
- uncertainty count reduced

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: FAIL until CLI/main implemented.

- [ ] **Step 3: Implement CLI I/O**

Implement:
- `parse_args` with AACT defaults:
  - `data/dataset/clinicaltrials/sft_train.jsonl`
  - `.../sft_train_rebalanced.jsonl`
  - `.../sft_rebalance_manifest.json`
- `load_jsonl_rows`
- `write_jsonl_rows`
- `write_manifest`
- `main`

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: PASS for CLI tests.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_aact_sft.py tests/test_rebalance_aact_sft.py
git commit -m "feat: add standalone AACT rebalance CLI and manifest output"
```

### Task 4: Add failing tests for guardrails and error exits

**Files:**
- Modify: `tests/test_rebalance_aact_sft.py`
- Modify: `pipelines/data_processing/rebalance_aact_sft.py`

- [ ] **Step 1: Add failing error-path tests**

Cover:
- existing outputs without `--overwrite` -> exit code `2`
- ratio sum not equal to 1.0 -> exit code `2`
- malformed JSON row -> exit code `2`
- evidence row missing label line -> exit code `2`

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`

- [ ] **Step 3: Implement/complete guardrails**

Add:
- preflight output checks
- ratio validation with tolerance
- strict schema validation
- strict evidence-label parser errors

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: PASS for all error-path tests.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_aact_sft.py tests/test_rebalance_aact_sft.py
git commit -m "test+feat: add AACT rebalance validation and overwrite guards"
```

## Chunk 3: Real AACT Dataset Verification

### Task 5: Run script on `data/dataset/clinicaltrials` and verify distribution

**Files:**
- Generate: `data/dataset/clinicaltrials/sft_train_rebalanced.jsonl`
- Generate: `data/dataset/clinicaltrials/sft_rebalance_manifest.json`
- Test: `tests/test_rebalance_aact_sft.py`

- [ ] **Step 1: Run dedicated test file**

Run: `uv run pytest tests/test_rebalance_aact_sft.py -v`  
Expected: PASS.

- [ ] **Step 2: Execute AACT rebalance script on real data**

Run:

```bash
uv run python pipelines/data_processing/rebalance_aact_sft.py \
  --input-jsonl data/dataset/clinicaltrials/sft_train.jsonl \
  --output-jsonl data/dataset/clinicaltrials/sft_train_rebalanced.jsonl \
  --manifest-path data/dataset/clinicaltrials/sft_rebalance_manifest.json \
  --target-low 0.25 --target-moderate 0.35 --target-uncertain 0.40 \
  --seed 42 --overwrite
```

- [ ] **Step 3: Validate outcome metrics**

Verify:
- non-evidence row count unchanged
- evidence row ratios near target within rounding constraints
- manifest before/after counts consistent with output JSONL

- [ ] **Step 4: Commit implementation code**

Commit code files only:

```bash
git add pipelines/data_processing/rebalance_aact_sft.py tests/test_rebalance_aact_sft.py
git commit -m "feat: add AACT evidence-task rebalance script and tests"
```

