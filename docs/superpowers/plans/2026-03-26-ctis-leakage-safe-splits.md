# CTIS Leakage-Safe Split Pipeline Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `pipelines/data_processing/ctis_leakage_safe_splits.py` to create leakage-safe `time` train/valid/test splits from `data/source/CTIS_trials.csv` and write SFT plus trial-success outputs to `data/dataset/euclinicaltrials`.

**Architecture:** Implement a CTIS-native pipeline with clear stages: input loading/validation, canonical trial master construction, deterministic split assignment, and output writers. Keep high-risk logic (status labeling, date fallback, split boundaries) in pure helper functions covered by unit tests, then add a small integration test that validates generated files and split non-overlap.

**Tech Stack:** Python 3.12, DuckDB, stdlib `argparse`/`json`/`csv`, unittest

---

## Scope and Constraints

- Follow DRY, YAGNI, and deterministic output rules.
- Keep this as a separate CTIS pipeline (no AACT adapter layer).
- Default split mode is `time`.
- Fail by default if output files already exist unless `--overwrite` is passed.
- Keep outputs compatible with current training/evaluation workflows.
- References: `@test-driven-development`, `@verification-before-completion`, `@backend-patterns`.

## File Structure (Locked Before Tasks)

Create:
- `pipelines/data_processing/ctis_leakage_safe_splits.py`
- `tests/test_ctis_leakage_safe_splits.py`
- `tests/fixtures/ctis_trials_small.csv`

Modify:
- `README.md` (CTIS split pipeline usage section)

Outputs produced by script (runtime files, not committed):
- `data/dataset/euclinicaltrials/sft_train.jsonl`
- `data/dataset/euclinicaltrials/sft_valid.jsonl`
- `data/dataset/euclinicaltrials/trial_success_train.csv`
- `data/dataset/euclinicaltrials/trial_success_valid.csv`
- `data/dataset/euclinicaltrials/trial_success_test.csv`
- `data/dataset/euclinicaltrials/split_manifest.json`
- `data/dataset/euclinicaltrials/split_ids/train_trial_ids.txt`
- `data/dataset/euclinicaltrials/split_ids/valid_trial_ids.txt`
- `data/dataset/euclinicaltrials/split_ids/test_trial_ids.txt`

## Chunk 1: Testable Core Rules (Pure Logic)

### Task 1: Add failing tests for status labeling and date fallback

**Files:**
- Create: `tests/test_ctis_leakage_safe_splits.py`
- Test: `tests/test_ctis_leakage_safe_splits.py`

- [ ] **Step 1: Write failing tests for mapping and split-date selection**

```python
import unittest

from pipelines.data_processing.ctis_leakage_safe_splits import (
    map_status_to_label,
    resolve_split_date,
)


class TestCtisCoreRules(unittest.TestCase):
    def test_map_status_completed_is_positive(self):
        self.assertEqual(map_status_to_label("Completed"), 1)

    def test_map_status_terminated_is_negative(self):
        self.assertEqual(map_status_to_label("Terminated"), 0)

    def test_map_status_unknown_is_none(self):
        self.assertIsNone(map_status_to_label("Authorised, recruitment pending"))

    def test_resolve_split_date_prefers_end_date(self):
        value = resolve_split_date(end_date="15/03/2026", last_updated="20/03/2026", start_date="10/03/2026")
        self.assertEqual(value, "2026-03-15")

    def test_resolve_split_date_fallback_to_last_updated(self):
        value = resolve_split_date(end_date="", last_updated="20/03/2026", start_date="10/03/2026")
        self.assertEqual(value, "2026-03-20")
```

- [ ] **Step 2: Run test to verify failure**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: FAIL because module/functions do not exist yet.

- [ ] **Step 3: Implement minimal pure helpers in pipeline script**

Implement in `pipelines/data_processing/ctis_leakage_safe_splits.py`:
- `map_status_to_label(status: str) -> int | None`
- `parse_ctis_date(value: str) -> str | None` (from `DD/MM/YYYY` to `YYYY-MM-DD`)
- `resolve_split_date(end_date, last_updated, start_date) -> str | None`

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: PASS for these tests.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/ctis_leakage_safe_splits.py tests/test_ctis_leakage_safe_splits.py
git commit -m "test+feat: add ctis status labeling and split date resolution"
```

### Task 2: Add failing tests for split boundary math and non-overlap

**Files:**
- Modify: `tests/test_ctis_leakage_safe_splits.py`
- Modify: `pipelines/data_processing/ctis_leakage_safe_splits.py`

- [ ] **Step 1: Add tests for deterministic split assignment**

```python
from pipelines.data_processing.ctis_leakage_safe_splits import assign_time_splits


def _row(trial_id, split_date):
    return {"trial_id": trial_id, "split_date": split_date}


class TestSplitBoundaries(unittest.TestCase):
    def test_assign_time_splits_has_no_overlap(self):
        rows = [_row(f"T{i:03d}", f"2026-01-{i:02d}") for i in range(1, 21)]
        splits = assign_time_splits(rows, valid_ratio=0.1, test_ratio=0.1)
        self.assertEqual(len(set(splits["train"]) & set(splits["valid"])), 0)
        self.assertEqual(len(set(splits["train"]) & set(splits["test"])), 0)
        self.assertEqual(len(set(splits["valid"]) & set(splits["test"])), 0)

    def test_assign_time_splits_uses_latest_for_test(self):
        rows = [_row(f"T{i:03d}", f"2026-01-{i:02d}") for i in range(1, 11)]
        splits = assign_time_splits(rows, valid_ratio=0.2, test_ratio=0.2)
        self.assertEqual(splits["test"], ["T009", "T010"])
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: FAIL on missing `assign_time_splits`.

- [ ] **Step 3: Implement `assign_time_splits()`**

Implementation requirements:
- deterministic sort: `split_date ASC`, `trial_id ASC`
- counts: floor by ratio for valid/test
- assignment: earliest train, next valid, latest test
- return `{"train": [...], "valid": [...], "test": [...]}`

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/ctis_leakage_safe_splits.py tests/test_ctis_leakage_safe_splits.py
git commit -m "feat: add deterministic time split assignment for ctis trials"
```

## Chunk 2: Data Loading and Canonical Trial Master

### Task 3: Add failing tests for required-column validation

**Files:**
- Modify: `tests/test_ctis_leakage_safe_splits.py`
- Create: `tests/fixtures/ctis_trials_small.csv`
- Modify: `pipelines/data_processing/ctis_leakage_safe_splits.py`

- [ ] **Step 1: Add fixture CSV with minimal valid columns**

Create `tests/fixtures/ctis_trials_small.csv` with 8-12 rows covering:
- completed-like status
- terminated-like status
- unlabeled status
- missing end date but present last updated

- [ ] **Step 2: Add failing test for missing column error**

```python
from pathlib import Path
from pipelines.data_processing.ctis_leakage_safe_splits import validate_required_columns


class TestInputValidation(unittest.TestCase):
    def test_validate_required_columns_raises_with_missing(self):
        with self.assertRaises(ValueError):
            validate_required_columns({"Trial number", "Overall trial status"})
```

- [ ] **Step 3: Run tests to verify failure**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: FAIL if validation function missing.

- [ ] **Step 4: Implement loader/validation pieces**

Add:
- `REQUIRED_COLUMNS` constant (CTIS schema)
- `validate_required_columns(header_columns: set[str]) -> None`
- `load_ctis_rows(input_csv: Path) -> list[dict]`

- [ ] **Step 5: Re-run tests**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add tests/fixtures/ctis_trials_small.csv tests/test_ctis_leakage_safe_splits.py pipelines/data_processing/ctis_leakage_safe_splits.py
git commit -m "test+feat: add ctis schema validation and csv loader"
```

### Task 4: Build canonical trial master rows and classification writer contract

**Files:**
- Modify: `pipelines/data_processing/ctis_leakage_safe_splits.py`
- Modify: `tests/test_ctis_leakage_safe_splits.py`

- [ ] **Step 1: Add failing tests for canonical row transformation**

```python
from pipelines.data_processing.ctis_leakage_safe_splits import build_trial_master_rows


class TestCanonicalRows(unittest.TestCase):
    def test_build_trial_master_rows_sets_label_and_split_date(self):
        rows = [{
            "Trial number": "X-001",
            "Title of the trial": "A trial",
            "Overall trial status": "Completed",
            "Medical conditions": "Condition",
            "Trial phase": "Phase II",
            "Product": "Drug A",
            "Primary endpoint": "Primary",
            "Secondary endpoints": "Secondary",
            "Number of participants enrolled": "100",
            "Start date": "01/03/2026",
            "End date": "10/03/2026",
            "Last updated": "12/03/2026",
        }]
        out = build_trial_master_rows(rows)
        self.assertEqual(out[0]["label"], 1)
        self.assertEqual(out[0]["split_date"], "2026-03-10")
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: FAIL on missing function.

- [ ] **Step 3: Implement canonical transform**

Implement:
- `clean_text()` helper
- `build_trial_master_rows(rows: list[dict]) -> list[dict]`
- include `trial_id`, normalized text fields, `label`, and `split_date`

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/ctis_leakage_safe_splits.py tests/test_ctis_leakage_safe_splits.py
git commit -m "feat: build canonical ctis trial master row transformation"
```

## Chunk 3: Output Writers and Manifest

### Task 5: Implement split-id writers and trial_success CSV writers

**Files:**
- Modify: `pipelines/data_processing/ctis_leakage_safe_splits.py`
- Modify: `tests/test_ctis_leakage_safe_splits.py`

- [ ] **Step 1: Add failing tests for writer outputs and headers**

```python
from pathlib import Path
from pipelines.data_processing.ctis_leakage_safe_splits import write_split_ids, write_trial_success_csvs


class TestWriters(unittest.TestCase):
    def test_write_split_ids_and_trial_success(self):
        # build tiny canonical row set and split map
        # assert files exist and headers include trial_id,label,phase,disease,intervention,summary
        ...
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: FAIL until writer functions exist.

- [ ] **Step 3: Implement writers**

Implement:
- `write_split_ids(out_dir: Path, split_ids: dict[str, list[str]])`
- `write_trial_success_csvs(out_dir: Path, canonical_rows: list[dict], split_ids: dict[str, list[str]])`

Rules:
- labeled rows only in classification outputs
- deterministic ordering by `trial_id`

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/ctis_leakage_safe_splits.py tests/test_ctis_leakage_safe_splits.py
git commit -m "feat: add split id and trial_success csv writers for ctis pipeline"
```

### Task 6: Implement SFT writer and split manifest writer

**Files:**
- Modify: `pipelines/data_processing/ctis_leakage_safe_splits.py`
- Modify: `tests/test_ctis_leakage_safe_splits.py`

- [ ] **Step 1: Add failing tests for SFT and manifest outputs**

```python
from pipelines.data_processing.ctis_leakage_safe_splits import write_sft_jsonl, write_manifest


class TestManifestAndSFT(unittest.TestCase):
    def test_write_sft_and_manifest(self):
        # assert sft_train.jsonl and sft_valid.jsonl created
        # assert manifest has split sizes and output file map
        ...
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement output functions**

Implement:
- `build_sft_input(row)`
- `build_sft_output_extract(row)`
- `build_sft_output_summarize(row)`
- `build_sft_output_assess(row)`
- `write_sft_jsonl(out_dir, canonical_rows, split_ids, task_mix)`
- `write_manifest(out_dir, manifest_dict)`

Rules:
- SFT only from `train` + `valid`
- preserve instruction/input/output schema
- manifest includes all row/split counts and file paths

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/ctis_leakage_safe_splits.py tests/test_ctis_leakage_safe_splits.py
git commit -m "feat: add sft and manifest writers for ctis split pipeline"
```

## Chunk 4: CLI Orchestration and Integration Verification

### Task 7: Implement CLI `main()` with overwrite protections and deterministic execution

**Files:**
- Modify: `pipelines/data_processing/ctis_leakage_safe_splits.py`
- Modify: `tests/test_ctis_leakage_safe_splits.py`

- [ ] **Step 1: Add failing integration test for end-to-end run on fixture**

```python
import subprocess
import sys
from pathlib import Path


def test_cli_end_to_end_fixture(tmp_path):
    out_dir = tmp_path / "euclinicaltrials"
    cmd = [
        sys.executable,
        "pipelines/data_processing/ctis_leakage_safe_splits.py",
        "--input-csv", "tests/fixtures/ctis_trials_small.csv",
        "--out-dir", str(out_dir),
        "--valid-ratio", "0.2",
        "--test-ratio", "0.2",
        "--split-mode", "time",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0
    assert (out_dir / "split_manifest.json").exists()
```

- [ ] **Step 2: Run test to verify failure**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: FAIL until `main()` orchestration is complete.

- [ ] **Step 3: Implement orchestration**

Implement `main()` sequence:
1. parse args
2. validate input file
3. preflight output collisions (unless `--overwrite`)
4. load rows and build canonical rows
5. compute split IDs
6. write split IDs, classification CSVs, SFT JSONL, manifest
7. return `0` on success, non-zero with actionable errors

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/ctis_leakage_safe_splits.py tests/test_ctis_leakage_safe_splits.py
git commit -m "feat: wire ctis leakage-safe split pipeline cli"
```

### Task 8: Update docs and run final verification suite

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document CTIS split pipeline usage**

Add command example:

```bash
python pipelines/data_processing/ctis_leakage_safe_splits.py \
  --input-csv data/source/CTIS_trials.csv \
  --out-dir data/dataset/euclinicaltrials \
  --split-mode time \
  --valid-ratio 0.1 \
  --test-ratio 0.1
```

Document `--overwrite` behavior and generated files.

- [ ] **Step 2: Run targeted test suite**

Run:
- `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`

Expected: PASS.

- [ ] **Step 3: Run full discovery for regression safety**

Run:
- `python -m unittest discover -s tests -v`

Expected: PASS across existing and new tests.

- [ ] **Step 4: Commit docs/update**

```bash
git add README.md tests/test_ctis_leakage_safe_splits.py pipelines/data_processing/ctis_leakage_safe_splits.py tests/fixtures/ctis_trials_small.csv
git commit -m "docs+test: add ctis split pipeline usage and verification coverage"
```

## Final Verification Checklist (Before Merge)

- [ ] `python -m unittest tests/test_ctis_leakage_safe_splits.py -v`
- [ ] `python -m unittest discover -s tests -v`
- [ ] Fixture e2e run creates all expected files under a temp output path
- [ ] `split_manifest.json` counts align with emitted file rows
- [ ] Split IDs have zero overlap across train/valid/test

## Definition of Done

- `pipelines/data_processing/ctis_leakage_safe_splits.py` exists and runs on CTIS CSV input.
- Outputs are generated under `data/dataset/euclinicaltrials` with deterministic leakage-safe time split.
- Classification outputs include train/valid/test; SFT outputs include train/valid.
- Overwrite guard works as designed.
- Tests pass and README includes reproducible run instructions.
