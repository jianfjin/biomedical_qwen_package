# CTIS Leakage-Safe Split Pipeline Design

Date: 2026-03-26
Project: biomedical_qwen_package
Status: Approved design (ready for implementation planning after spec review)

## 1. Goal

Design a separate CTIS-specific data pipeline that reads `data/source/CTIS_trials.csv` and generates leakage-safe train/valid/test outputs under `data/dataset/euclinicaltrials` for:
- SFT training/validation (`sft_train.jsonl`, `sft_valid.jsonl`)
- trial-success classification (`trial_success_train.csv`, `trial_success_valid.csv`, `trial_success_test.csv`)

The raw paginated JSON files in `data/source/20260320T223257Z-11227dfe/` are treated as ingestion artifacts and not as model-training input.

## 2. Confirmed Decisions

- Source for splitting and training preparation: `data/source/CTIS_trials.csv`.
- Split strategy: `time` split (leakage-safe default).
- Output shape includes test split for classification.
- Overwrite behavior: fail by default unless `--overwrite` is passed.
- Implementation path: separate CTIS pipeline, not reuse-through-adapter of AACT script.

## 3. Approaches Considered

### 3.1 CTIS-native Splitter (Chosen)

Build a dedicated CTIS pipeline script.

Pros:
- Directly aligned to current CTIS source schema
- Lowest complexity and easiest debugging
- Clear ownership and boundaries

Cons:
- Separate logic path from AACT pipeline

### 3.2 Adapter Layer to Existing AACT Script

Map CTIS CSV to AACT-style intermediate schema.

Pros:
- Potential partial code reuse

Cons:
- Additional fragile mapping layer
- Harder maintenance

### 3.3 Unified Multi-source Pipeline

One script handling multiple source modalities.

Pros:
- Single entrypoint eventually

Cons:
- Unnecessary complexity for current scope

Recommendation: 3.1 now, with modular functions for future unification if needed.

## 4. Architecture

New script:
- `pipelines/data_processing/ctis_leakage_safe_splits.py`

Output directory:
- `data/dataset/euclinicaltrials`

Outputs:
- `sft_train.jsonl`
- `sft_valid.jsonl`
- `trial_success_train.csv`
- `trial_success_valid.csv`
- `trial_success_test.csv`
- `split_manifest.json`
- `split_ids/train_trial_ids.txt`
- `split_ids/valid_trial_ids.txt`
- `split_ids/test_trial_ids.txt`

Execution flow:
1. Parse CLI arguments and validate I/O.
2. Load CTIS CSV and normalize schema.
3. Build canonical `trial_master` view/table.
4. Build leakage-safe split IDs via date ordering.
5. Materialize classification CSV outputs.
6. Materialize SFT JSONL outputs.
7. Write manifest with counts and metadata.

## 5. Input and Canonical Data Contract

### 5.1 Required Input Columns (CTIS CSV)

- `Trial number`
- `Title of the trial`
- `Overall trial status`
- `Medical conditions`
- `Trial phase`
- `Product`
- `Primary endpoint`
- `Secondary endpoints`
- `Number of participants enrolled`
- `Start date`
- `End date`
- `Last updated`

### 5.2 Canonical Internal Fields (`trial_master`)

- `trial_id`
- `title`
- `status`
- `phase`
- `disease`
- `intervention`
- `summary`
- `study_type`
- `enrollment`
- `outcomes`
- `start_date`
- `end_date`
- `last_updated`
- `split_date`
- `label`

Text fields are normalized with whitespace compaction for deterministic output quality.

## 6. Labeling and Split Rules

### 6.1 Label Mapping (for classification outputs)

- `label=1` for completion/success-equivalent statuses.
- `label=0` for terminated/withdrawn/failure-equivalent statuses.
- unlabeled statuses are excluded from `trial_success_*.csv`.

### 6.2 Leakage-safe Time Split

Date priority for split key:
1. `End date`
2. `Last updated`
3. `Start date`

Ordering:
- sort by resolved `split_date` ascending
- tie-break by `trial_id` ascending

Assignment:
- earliest records -> `train`
- next block -> `valid`
- latest records -> `test`

Default ratios:
- `valid_ratio = 0.1`
- `test_ratio = 0.1`

Split IDs are persisted to ensure reproducibility and to prevent accidental overlap.

## 7. Components and Responsibilities

### 7.1 `parse_args()`

CLI defaults:
- `--input-csv data/source/CTIS_trials.csv`
- `--out-dir data/dataset/euclinicaltrials`
- `--split-mode time`
- `--valid-ratio 0.1`
- `--test-ratio 0.1`
- `--overwrite` (flag)
- `--log-level INFO`

### 7.2 `load_ctis()`

- Read CSV into DuckDB relation.
- Validate required columns.
- Alias external column names to internal canonical names.

### 7.3 `build_trial_master()`

- Create cleaned canonical dataset used by all downstream writers.
- Parse dates into comparable form for time splitting.
- Build `summary` and `outcomes` fields from available CTIS columns.

### 7.4 `write_split_ids()`

- Compute deterministic train/valid/test ID partitions.
- Write ID list files and temporary split tables for joins.

### 7.5 `write_trial_success_csvs()`

- Write labeled rows only.
- Stable column order and deterministic row ordering.

### 7.6 `write_sft_jsonl()`

- Use train + valid splits only.
- Generate `instruction/input/output` records.
- Keep task-mix parity with existing SFT generation style (`extract` or `mixed`).

### 7.7 `write_manifest()`

Capture run metadata:
- input path
- split mode and ratios
- row counts and label distribution
- split sizes
- emitted file paths

## 8. Error Handling

- Missing input file: fail with explicit path.
- Missing required columns: fail with exact missing column names.
- Existing outputs when not overwriting: fail-fast with `--overwrite` guidance.
- Empty labeled set after mapping: fail with actionable message.
- Date parse issues: use fallback priority chain and deterministic ordering.

## 9. Testing Strategy

Unit tests:
- status-to-label mapping behavior
- date fallback resolution
- split boundary math and non-overlap

Integration tests (small fixture CSV):
- all expected outputs are created
- row counts in outputs match manifest
- no leakage across split IDs

Regression checks:
- deterministic outputs for fixed input and settings
- stable column/header contract for downstream trainers

## 10. Non-goals (This Iteration)

- direct use of raw paginated JSON as split input
- multi-source unification with AACT in one script
- distributed execution or external workflow orchestrator integration
- advanced class balancing policies beyond deterministic time split

## 11. Implementation Readiness

Design is approved and ready for implementation planning.
Next step: write detailed implementation plan for `pipelines/data_processing/ctis_leakage_safe_splits.py` after spec review pass and user confirmation.
