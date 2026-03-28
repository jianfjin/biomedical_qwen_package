# CTIS Evidence Rebalance Script Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a `pipelines/data_processing` CLI script that rebalances only CTIS evidence-strength SFT rows toward `low=25%`, `moderate=35%`, `uncertain=40%` while keeping extract/summarize rows unchanged.

**Architecture:** Add one focused rebalance module that reads an existing `sft_train.jsonl`, selects evidence rows via deterministic downsampling, and writes a rebalanced JSONL plus manifest. Add targeted unit tests in `tests/` for parser, selection logic, and CLI output guarantees.

**Tech Stack:** Python 3.12+, stdlib (`argparse`, `json`, `random`, `re`, `pathlib`), `unittest`, existing repo test tooling (`pytest` runner)

---

## Scope and Constraints

- Rebalance applies only to instruction:
  - `Assess the evidence strength of this clinical trial using only the provided trial record.`
- Keep non-evidence tasks exactly unchanged.
- No synthetic row generation.
- Deterministic sampling via `--seed`.
- Default behavior writes new output paths and refuses overwrite unless `--overwrite`.
- References: `@test-driven-development`, `@verification-before-completion`.

## File Structure (Locked Before Tasks)

- Create: `pipelines/data_processing/rebalance_ctis_sft.py`
  - CLI, parsing, deterministic rebalance logic, output writer, manifest writer.
- Create: `tests/test_rebalance_ctis_sft.py`
  - Unit tests and small fixture-style in-test rows for logic validation.
- Modify: none required for first version (standalone script).

## Chunk 1: Core Parsing and Rebalance Logic

### Task 1: Add failing tests for evidence label parsing and row partitioning

**Files:**
- Create: `tests/test_rebalance_ctis_sft.py`
- Test: `tests/test_rebalance_ctis_sft.py`

- [ ] **Step 1: Write failing tests**

```python
import unittest

from pipelines.data_processing.rebalance_ctis_sft import (
    EVIDENCE_INSTRUCTION,
    extract_evidence_label,
    partition_rows,
)


class TestParsing(unittest.TestCase):
    def test_extract_evidence_label_reads_prefix(self):
        output = "Evidence strength: moderate\nReasoning:\n1. ..."
        self.assertEqual(extract_evidence_label(output), "moderate")

    def test_extract_evidence_label_rejects_unknown(self):
        with self.assertRaises(ValueError):
            extract_evidence_label("Evidence strength: high")

    def test_partition_rows_separates_evidence(self):
        rows = [
            {"instruction": "Extract...", "input": "a", "output": "b"},
            {"instruction": EVIDENCE_INSTRUCTION, "input": "a", "output": "Evidence strength: low"},
        ]
        fixed_rows, evidence_rows = partition_rows(rows)
        self.assertEqual(len(fixed_rows), 1)
        self.assertEqual(len(evidence_rows), 1)
```

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: FAIL because `rebalance_ctis_sft.py` does not exist yet.

- [ ] **Step 3: Implement minimal parsing module**

Implement in `pipelines/data_processing/rebalance_ctis_sft.py`:
- `EVIDENCE_INSTRUCTION` constant
- `extract_evidence_label(output: str) -> str`
- `partition_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]`

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: PASS for new parsing tests.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_ctis_sft.py tests/test_rebalance_ctis_sft.py
git commit -m "feat: add evidence label parsing and row partitioning for CTIS rebalance"
```

### Task 2: Add failing tests for deterministic target selection

**Files:**
- Modify: `tests/test_rebalance_ctis_sft.py`
- Modify: `pipelines/data_processing/rebalance_ctis_sft.py`

- [ ] **Step 1: Add failing tests for rebalance selection**

```python
from pipelines.data_processing.rebalance_ctis_sft import select_rebalanced_evidence_rows

def test_rebalance_is_deterministic_for_seed():
    evidence_rows = (
        [{"instruction": EVIDENCE_INSTRUCTION, "input": f"u{i}", "output": "Evidence strength: uncertain"} for i in range(10)]
        + [{"instruction": EVIDENCE_INSTRUCTION, "input": f"m{i}", "output": "Evidence strength: moderate"} for i in range(6)]
        + [{"instruction": EVIDENCE_INSTRUCTION, "input": f"l{i}", "output": "Evidence strength: low"} for i in range(4)]
    )
    a, meta_a = select_rebalanced_evidence_rows(evidence_rows, 0.25, 0.35, 0.40, seed=42)
    b, meta_b = select_rebalanced_evidence_rows(evidence_rows, 0.25, 0.35, 0.40, seed=42)
    assert a == b
    assert meta_a["after_counts"] == meta_b["after_counts"]
```

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: FAIL due missing selection function.

- [ ] **Step 3: Implement minimal deterministic selector**

Implement:
- `select_rebalanced_evidence_rows(...) -> tuple[list[dict], dict]`
- computes target counts, downsamples surplus labels with seeded RNG
- returns selected rows and metadata counts

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: PASS for deterministic and count tests.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_ctis_sft.py tests/test_rebalance_ctis_sft.py
git commit -m "feat: add deterministic evidence-row rebalance selector"
```

## Chunk 2: CLI, File I/O, and Manifest

### Task 3: Add failing tests for end-to-end CLI output behavior

**Files:**
- Modify: `tests/test_rebalance_ctis_sft.py`
- Modify: `pipelines/data_processing/rebalance_ctis_sft.py`

- [ ] **Step 1: Write failing end-to-end tests**

Add tests that:
- write a tiny temporary input JSONL
- call `main([...])`
- assert:
  - output JSONL exists
  - manifest exists
  - non-evidence row count unchanged
  - evidence count reduced/rebalanced

Example assertion block:

```python
self.assertTrue(output_jsonl.exists())
self.assertTrue(manifest_path.exists())
self.assertEqual(before_non_evidence, after_non_evidence)
self.assertLessEqual(after_uncertain, before_uncertain)
```

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: FAIL on missing CLI / writer behavior.

- [ ] **Step 3: Implement CLI + readers/writers**

Implement:
- `parse_args`
- `load_jsonl_rows`
- `write_jsonl_rows`
- `write_manifest`
- `main`

Required CLI flags:
- `--input-jsonl`
- `--output-jsonl`
- `--manifest-path`
- `--target-low`
- `--target-moderate`
- `--target-uncertain`
- `--seed`
- `--overwrite`

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: PASS for end-to-end script behavior.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_ctis_sft.py tests/test_rebalance_ctis_sft.py
git commit -m "feat: add CTIS SFT rebalance CLI and manifest writer"
```

### Task 4: Add overwrite guard and malformed-input checks

**Files:**
- Modify: `tests/test_rebalance_ctis_sft.py`
- Modify: `pipelines/data_processing/rebalance_ctis_sft.py`

- [ ] **Step 1: Add failing tests for error paths**

Test cases:
- output file exists without `--overwrite` -> exit code `2`
- missing `instruction/input/output` -> exit code `2`
- ratio sum not equal to 1 -> exit code `2`
- missing evidence label line -> exit code `2`

- [ ] **Step 2: Run tests to verify RED**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: FAIL until validations are implemented.

- [ ] **Step 3: Implement fail-fast validations**

Add:
- schema validation per row
- ratio-sum validation with tolerance
- evidence label parsing checks
- preflight output-path guard

- [ ] **Step 4: Run tests to verify GREEN**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: PASS for all error-path cases.

- [ ] **Step 5: Commit**

```bash
git add pipelines/data_processing/rebalance_ctis_sft.py tests/test_rebalance_ctis_sft.py
git commit -m "test+feat: add validation and overwrite guards for rebalance CLI"
```

## Chunk 3: Verification Against Real Dataset

### Task 5: Run full verification commands and inspect class mix

**Files:**
- Test: `tests/test_rebalance_ctis_sft.py`
- Generate: `data/dataset/euclinicaltrials/sft_train_rebalanced.jsonl` (if executed locally)
- Generate: `data/dataset/euclinicaltrials/sft_rebalance_manifest.json` (if executed locally)

- [ ] **Step 1: Run targeted tests**

Run: `uv run pytest tests/test_rebalance_ctis_sft.py -v`  
Expected: PASS.

- [ ] **Step 2: Run script on real training file**

Run:

```bash
uv run python pipelines/data_processing/rebalance_ctis_sft.py \
  --input-jsonl data/dataset/euclinicaltrials/sft_train.jsonl \
  --output-jsonl data/dataset/euclinicaltrials/sft_train_rebalanced.jsonl \
  --manifest-path data/dataset/euclinicaltrials/sft_rebalance_manifest.json \
  --target-low 0.25 --target-moderate 0.35 --target-uncertain 0.40 \
  --seed 42 --overwrite
```

Expected:
- script exits `0`
- output files created
- manifest includes before/after evidence counts

- [ ] **Step 3: Verify distribution and non-evidence preservation**

Run a quick check command/script to confirm:
- non-evidence row count unchanged
- evidence ratio is near 25/35/40 within rounding tolerance

- [ ] **Step 4: Commit implementation**

```bash
git add pipelines/data_processing/rebalance_ctis_sft.py tests/test_rebalance_ctis_sft.py
git commit -m "feat: add standalone CTIS SFT evidence rebalance pipeline"
```

