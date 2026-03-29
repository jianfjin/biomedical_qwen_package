# Chunked Single-GPU Training Design

Date: 2026-03-29
Owner: Training pipeline
Status: Approved (brainstorming)

## Context

Target dataset:
- `data/dataset/clinicaltrials/sft_train_rebalanced.jsonl` (~2.18 GB)

Current constraints:
- Single GPU only (no multi-GPU distributed setup)
- Memory pressure on both host RAM and GPU VRAM
- Small training-flow changes are acceptable if stability improves

Question addressed:
- Can `SFTTrainer` load data in chunks? **Yes**.
- Can chunk training be run in parallel on current setup? **No (not safely/equivalently) on one GPU**.

## Goals

1. Reduce host RAM pressure by avoiding full-dataset materialization at train time.
2. Keep VRAM usage stable across long runs.
3. Preserve core training behavior (single model state trajectory) with deterministic resume.
4. Improve fault tolerance for long jobs.

## Non-Goals

- Implementing multi-GPU distributed training (DDP/FSDP/DeepSpeed)
- Parallel independent chunk training with post-hoc weight merging
- Redesigning model architecture or objective

## Design Summary

### 1) Deterministic JSONL chunking as a preprocessing step

Split source JSONL into chunk files with row-boundary safety:
- Output folder example: `data/dataset/clinicaltrials/chunks/`
- Naming: `sft_train_rebalanced.part-0001.jsonl`, etc.
- Chunk policy configurable by:
  - max bytes (e.g., ~100MB)
  - or max rows

Manifest produced with:
- source file hash/size
- chunk file list, row counts, byte sizes
- total row count consistency check

### 2) Sequential chunk training loop (single model trajectory)

Train chunks one-at-a-time, preserving a single optimizer/model state chain:
1. Load one chunk only
2. Format/map to training text
3. Compute chunk steps from row count and global batch
4. Run `trainer.train(resume_from_checkpoint=...)`
5. Save checkpoint + progress metadata
6. Continue to next chunk

This keeps memory bounded and avoids equivalent-breaking parallel forks.

### 3) Resume and progress tracking

Maintain chunk progress state (JSON):
- current chunk index
- completed chunks
- latest checkpoint path
- chunk-level metrics (rows, steps, elapsed, errors)

Resume behavior:
- if interrupted between chunks: continue at next incomplete chunk
- if interrupted within chunk: resume from latest checkpoint in that chunk

### 4) Memory guardrails

Between chunks:
- `gc.collect()`
- `torch.cuda.empty_cache()`
- optional short cooldown if allocator fragmentation is observed

Diagnostics per chunk:
- free/total VRAM
- rows, expected steps
- wall-clock minutes and steps/min

## Why Not Parallel Chunk Training on One GPU

Parallel chunk training on one GPU means multiple divergent model copies. Without synchronized gradient updates, this is not equivalent to sequential SGD and generally harms convergence or reproducibility.

Correct parallelization requires distributed synchronous training infrastructure, which is out of current scope.

## Alternatives Considered

### A) Keep full-file map-style loading (single pass)

Pros:
- Simple loop

Cons:
- High host RAM pressure for large files
- Less resilient to interruptions

Decision: not preferred for this dataset size under current memory constraints.

### B) Streaming iterable dataset only

Pros:
- Very low host RAM

Cons:
- Throughput can be lower
- More sensitive to iterable/shuffle configuration

Decision: acceptable fallback, but chunked sequential provides better operational control.

### C) Parallel chunk workers on one GPU

Pros:
- Appears to increase utilization

Cons:
- Not equivalent training semantics
- Merge complexity and quality risk

Decision: rejected.

## Risks and Mitigations

Risk 1: Chunk boundaries alter sample ordering dynamics.
- Mitigation: deterministic seed + per-chunk shuffle policy + documented order.

Risk 2: Checkpoint corruption/interruption.
- Mitigation: atomic write for progress metadata; checkpoint existence checks before advancing.

Risk 3: Step accounting drift across chunks.
- Mitigation: per-chunk schedule computed from actual chunk row counts; verify total planned steps.

## Validation Plan

1. Preflight:
- verify chunk row sum equals source row count
- verify manifest integrity

2. Smoke run:
- first 2 chunks only
- confirm memory stability and resume correctness

3. Full run:
- track chunk-level throughput and failure/retry rate
- verify final adapter export success

Success criteria:
- no host RAM OOM during dataset handling
- stable VRAM behavior across chunks
- resumable run with deterministic chunk progression

## Rollback Plan

- Keep existing single-file training path behind a toggle.
- If chunk orchestration fails, revert to prior notebook path with conservative settings.

## Implementation Scope (next phase)

1. Add chunking utility + tests
2. Add chunk manifest/progress tracking utility + tests
3. Update notebook to support chunked sequential training mode
4. Add smoke/full run instructions and runtime diagnostics
