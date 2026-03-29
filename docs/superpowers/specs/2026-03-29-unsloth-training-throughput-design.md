# Unsloth Training Throughput Design

Date: 2026-03-29
Owner: Training pipeline
Status: Approved (brainstorming)

## Context

The current notebook run in `pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb` is significantly slower than the previous script run under the same hardware/runtime and same intended training semantics.

Observed:
- Full dataset: `data/dataset/euclinicaltrials/sft_train_rebalanced.jsonl` (~17,796 rows)
- Current slow run: 207 steps over 891 minutes
- Target expectation: previous equivalent run completed in ~2 hours

Key finding from code/config inspection:
- Notebook currently sets `UNSLOTH_CE_LOSS_TARGET_GB = "0.5"` before training.
- Notebook currently uses streaming dataset loading (`load_dataset(..., streaming=True)`).

## Goals

1. Preserve training semantics as closely as possible:
- Same model
- Same `max_seq_length`
- Same effective global batch
- Same epoch-equivalent `max_steps`
2. Improve training throughput materially.
3. Keep a safe fallback path for GPU-memory instability.

## Non-Goals

- Changing base model family or parameter count
- Altering optimization objective
- Introducing major prompt/data schema changes

## Design Summary

### 1) Default to non-streaming map-style dataset for local JSONL

Change notebook dataset loading path from iterable streaming to map-style dataset:
- Use `load_dataset(..., streaming=False)` for local file
- Apply `map(format_row, ...)` once before training

Rationale:
- For local disk JSONL, map-style typically provides better end-to-end throughput than iterable streaming in this training setup.
- Keeps semantics identical for a 1-epoch-equivalent schedule.

### 2) Make CE memory cap fallback-only (not default)

Current behavior hard-caps fused CE target memory with `UNSLOTH_CE_LOSS_TARGET_GB=0.5`.

New behavior:
- Do not set this variable by default.
- Only set it if fused CE memory error reappears.
- Use moderate fallback values first (e.g., `1.5`, then `1.0`) before `0.5`.

Rationale:
- `0.5` forces very small loss chunks and can drastically reduce tokens/sec.
- Fallback-only preserves speed on stable runs while retaining a recovery path.

### 3) Keep schedule semantics unchanged

Keep existing `compute_training_schedule(...)` logic and inputs (except where already intentionally configured).

No change to:
- `target_epochs`
- global batch math (`per_device_train_batch_size * gradient_accumulation_steps * world_size`)
- `max_steps` computation

### 4) Add lightweight pre-train diagnostics

Before `trainer.train()`, print:
- dataset size used for schedule
- global batch
- max steps / warmup steps
- max sequence length
- free/total VRAM (`torch.cuda.mem_get_info(0)`)

Rationale:
- Makes future throughput regressions and memory-side slowdowns immediately visible.

## Alternatives Considered

### A) Keep streaming and tune dataloader only

Pros:
- Minimal code changes

Cons:
- Typically still slower than map-style for local-file training
- Harder to recover the expected throughput gap

Decision: Not recommended as primary path.

### B) Split training JSONL into ~100MB chunks

Pros:
- Better file management/resume control

Cons:
- Usually not a direct speed win for this workload
- Adds operational complexity

Decision: Optional operational enhancement, not the main performance fix.

## Risks and Mitigations

Risk 1: Non-streaming uses more host RAM.
- Mitigation: If needed, reduce preprocessing map batch size.

Risk 2: Removing CE cap may re-trigger fused CE memory error.
- Mitigation: Re-enable CE cap as fallback with gradual values (`1.5` -> `1.0` -> `0.5`).

## Validation Plan

1. Smoke run (short):
- `max_steps=20`
- Confirm no CE crash
- Capture steps/min and wall-clock for baseline sanity

2. Full run (unchanged semantics):
- Compare steps/min vs prior slow run
- Verify parse/runtime stability
- Verify wall-clock reduction

Success criteria:
- Material throughput increase over current slow run
- No semantic drift in core training configuration

## Rollback Plan

- Keep one-cell toggle for streaming path if needed.
- Keep one-line env-var toggle for CE cap fallback.

## Implementation Scope (next phase)

1. Notebook changes in `pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb`:
- Switch to non-streaming dataset load
- Keep schedule semantics
- Make CE cap fallback-only
- Add diagnostics cell/logging

2. No model/eval schema changes in this phase.
