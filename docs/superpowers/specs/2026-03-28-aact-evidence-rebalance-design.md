# AACT SFT Evidence Rebalance Design

Date: 2026-03-28  
Status: Approved for implementation  
Owner: data processing pipeline

## Goal

Implement a standalone AACT rebalance script for `data/dataset/clinicaltrials` that rebalances only evidence-strength SFT rows while preserving extract and summarize rows unchanged.

## Context

Current AACT SFT dataset location:

- `data/dataset/clinicaltrials/sft_train.jsonl`

The dataset follows the same 3-task prompt style as CTIS, including evidence-strength rows with instruction:

- `Assess the evidence strength of this clinical trial using only the provided trial record.`

We already implemented a CTIS-specific rebalance script. For now, AACT needs a separate script (not yet merged into a generic shared module).

## Scope

In scope:

1. New standalone script for AACT only.
2. Rebalance evidence-strength rows by target ratios.
3. Keep non-evidence rows unchanged.
4. Write rebalanced JSONL and manifest.
5. Add dedicated automated tests.

Out of scope:

1. Refactoring CTIS and AACT into a shared generic module.
2. Synthetic label generation.
3. Trainer-side weighted sampling changes.

## Script Design

Create:

- `pipelines/data_processing/rebalance_aact_sft.py`

Default paths:

- input: `data/dataset/clinicaltrials/sft_train.jsonl`
- output: `data/dataset/clinicaltrials/sft_train_rebalanced.jsonl`
- manifest: `data/dataset/clinicaltrials/sft_rebalance_manifest.json`

CLI flags:

- `--input-jsonl`
- `--output-jsonl`
- `--manifest-path`
- `--target-low` (default `0.25`)
- `--target-moderate` (default `0.35`)
- `--target-uncertain` (default `0.40`)
- `--seed` (default `42`)
- `--overwrite`

## Data Contract

Required row schema:

- `instruction`: string
- `input`: string
- `output`: string

Evidence task identification:

- Exact `instruction` string match:
  - `Assess the evidence strength of this clinical trial using only the provided trial record.`

Evidence label extraction:

- Parse line: `Evidence strength: <label>`
- Allowed labels:
  - `low`
  - `moderate`
  - `uncertain`

## Rebalance Policy

Target mix for evidence rows:

- low: 25%
- moderate: 35%
- uncertain: 40%

Selection behavior:

1. Deterministic random sampling with `seed`.
2. Downsample labels above target.
3. No synthetic upsampling for sparse labels.
4. If a target cannot be fully met due to scarcity, retain all available rows for that label and rebalance remaining labels accordingly.

## Output Artifacts

1. Rebalanced SFT train file:
   - `sft_train_rebalanced.jsonl`
2. Rebalance manifest:
   - `sft_rebalance_manifest.json`

Manifest fields:

- input/output paths
- seed
- target ratios
- total rows before/after
- non-evidence rows before/after
- evidence counts before/after by label
- dropped counts by label
- timestamp

## Validation and Error Handling

Fail with exit code `2` for:

1. missing input file
2. malformed JSONL
3. missing required keys
4. evidence rows missing parsable label
5. target ratios not summing to `1.0`
6. output files already exist without `--overwrite`

Unexpected exceptions return exit code `1`.

## Testing Plan

Create:

- `tests/test_rebalance_aact_sft.py`

Coverage:

1. evidence label parser behavior
2. deterministic selection by seed
3. distribution moves toward 25/35/40 (within rounding tolerance)
4. non-evidence row preservation
5. overwrite guard and invalid-ratio failures
6. end-to-end temporary-file run and manifest validation

## Risks

Risk:
- Duplication with CTIS rebalance logic.

Mitigation:
- Keep function names and structure aligned with CTIS script to ease future merge into generic module.

Risk:
- Strong downsampling may reduce evidence task sample count.

Mitigation:
- Manifest reports exact dropped counts and resulting class mix for traceability.

## Acceptance Criteria

1. A new standalone AACT rebalance script exists and runs via CLI.
2. Rebalanced file is valid JSONL with required schema.
3. Non-evidence rows remain unchanged from input.
4. Evidence label mix moves toward `low=25%`, `moderate=35%`, `uncertain=40%`.
5. Dedicated AACT rebalance tests pass.

