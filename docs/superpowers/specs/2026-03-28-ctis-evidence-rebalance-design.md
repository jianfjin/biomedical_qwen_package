# CTIS SFT Evidence-Task Rebalance Design

Date: 2026-03-28  
Status: Approved for implementation  
Owner: data processing pipeline

## Goal

Create a script in `pipelines/data_processing` that rebalances only the evidence-strength task rows in `euclinicaltrials` SFT training data while preserving the general biomedical trial assistant behavior (extract + summarize + assess).

## Context

Current `data/dataset/euclinicaltrials/sft_train.jsonl` has:

- 25,056 rows total
- 8,352 rows each for:
  - extract task
  - summarize task
  - evidence-strength task

Evidence labels in assess rows are imbalanced (`uncertain` dominates), creating shortcut bias tied to trial status.

## Scope

In scope:

1. Rebalance evidence-strength rows only.
2. Keep extract and summarize rows unchanged.
3. Produce a new output JSONL and a manifest.
4. Add automated tests for rebalance behavior.

Out of scope:

1. Regenerating CTIS source CSV pipelines.
2. Synthetic row generation.
3. Trainer-side weighted sampling changes.

## Proposed Approach

Use a standalone post-processing script over existing SFT JSONL.

Why:

- Lowest risk to stable CTIS split pipeline.
- Fast implementation and easy rollback.
- Keeps concerns isolated to rebalancing.

## Target Distribution

Evidence label target mix:

- low: 25%
- moderate: 35%
- uncertain: 40%

These ratios apply only to evidence-strength task rows.

## Data Contracts

Input row schema (required):

- `instruction`: str
- `input`: str
- `output`: str

Evidence rows identified by exact instruction:

- `Assess the evidence strength of this clinical trial using only the provided trial record.`

Evidence label extraction:

- Parse from output prefix line:
  - `Evidence strength: <label>`
- Supported labels:
  - `low`
  - `moderate`
  - `uncertain`

## Script Design

Create:

- `pipelines/data_processing/rebalance_ctis_sft.py`

CLI:

- `--input-jsonl` (default `data/dataset/euclinicaltrials/sft_train.jsonl`)
- `--output-jsonl` (default `data/dataset/euclinicaltrials/sft_train_rebalanced.jsonl`)
- `--manifest-path` (default `data/dataset/euclinicaltrials/sft_rebalance_manifest.json`)
- `--target-low` (default `0.25`)
- `--target-moderate` (default `0.35`)
- `--target-uncertain` (default `0.40`)
- `--seed` (default `42`)
- `--overwrite`

Validation rules:

1. Input file must exist and be valid JSONL.
2. Every row must include `instruction/input/output`.
3. Target ratios must be non-negative and sum to 1.0 (with tolerance).
4. Evidence rows must have parseable labels.
5. Existing outputs require `--overwrite`.

## Rebalance Algorithm

1. Parse all rows and partition:
   - `fixed_rows`: non-evidence tasks
   - `evidence_rows`: grouped by label (`low/moderate/uncertain`)
2. Compute desired counts from total evidence rows and target ratios.
3. Deterministic sampling (`random.Random(seed)`):
   - Downsample labels above target.
   - Keep all rows for labels below target (no synthetic upsample).
4. If some target quota is not reachable due to scarce labels:
   - Reallocate residual quota proportionally among labels with available surplus.
5. Preserve trial-level structure:
   - Keep extract/summarize rows per trial/input unchanged.
   - Include evidence row only if selected by sampling.
6. Write output JSONL and manifest.

## Outputs

1. Rebalanced dataset:
   - `sft_train_rebalanced.jsonl` (default)
2. Rebalance manifest:
   - `sft_rebalance_manifest.json` (default)

Manifest fields:

- input path
- output path
- seed
- target ratios
- evidence counts before
- evidence counts after
- dropped counts by label
- total rows before/after
- timestamp

## Testing Plan

Create:

- `tests/test_rebalance_ctis_sft.py`

Test coverage:

1. Label parser extracts `low/moderate/uncertain`.
2. Rebalance is deterministic with fixed seed.
3. Ratio outcome is near target within rounding constraints.
4. Non-evidence rows remain unchanged in count/content.
5. Malformed inputs fail with actionable errors.
6. Manifest contains required fields and consistent counts.

## Risks and Mitigations

Risk:
- Over-aggressive downsampling may remove too much evidence diversity.

Mitigation:
- Preserve full non-evidence tasks.
- Emit detailed dropped-count diagnostics in manifest.
- Keep original file untouched by default.

Risk:
- Label parser brittle to output text drift.

Mitigation:
- Explicit parser tests and strict fail-fast on unparsable evidence rows.

## Acceptance Criteria

1. Script runs from CLI and writes rebalanced JSONL + manifest.
2. Extract and summarize rows are unchanged from input.
3. Evidence label mix moves toward 25/35/40 using deterministic sampling.
4. Output remains valid SFT schema (`instruction/input/output`).
5. Test suite for rebalance script passes.

