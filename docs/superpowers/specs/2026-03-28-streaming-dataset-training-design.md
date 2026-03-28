# Streaming Dataset Training Design for `biomedical_qwen_unsloth_colab.ipynb`

Date: 2026-03-28  
Status: Approved for implementation  
Owner: model-training notebook pipeline

## Goal

Avoid out-of-memory failures when training on large JSONL datasets by replacing eager in-memory loading with a constant-memory streaming pipeline, while preserving practical full-epoch behavior through deterministic `max_steps` computation.

## Current Problem

The notebook currently does:

1. Read full `sft_train.jsonl` into a Python list (`examples = [json.loads(...)]`)
2. Build `Dataset.from_list(examples)`
3. Map formatting over the full map-style dataset

This materializes all records in memory and can fail for large datasets.

## Requirements

1. Data loading must be constant-memory with respect to dataset size.
2. Training should preserve epoch-equivalent progress for single-GPU Colab runs.
3. Existing `SFTTrainer` flow and output artifacts should remain intact.
4. Configuration should stay easy to reason about for future multi-GPU runs.
5. Dataset path and schema validation must fail fast with actionable errors.

## Approaches Considered

### Approach A: HF Streaming Dataset + Step-Based Control (Recommended)

- Use `load_dataset("json", ..., streaming=True)` to produce an iterable dataset.
- Lazily format rows via `map(format_row)` on the iterable stream.
- Compute `max_steps` from a constant-memory prepass line count.

Pros:
- True constant-memory loading.
- Minimal notebook changes.
- Compatible with current trainer pipeline.

Cons:
- Step-based control is used instead of direct `num_train_epochs`.
- Streaming shuffle is buffer-based (approximate global shuffle).

### Approach B: Non-Streaming Arrow-Backed Dataset

- Use map-style `load_dataset("json", ...)` and rely on disk-backed Arrow caching.

Pros:
- Traditional epoch semantics with known length.

Cons:
- Not true streaming.
- Can still be heavy on disk/cache and preprocessing time.

### Approach C: Custom JSONL Iterable + Offset Index

- Build custom iterable loader with optional line-offset index and explicit length.

Pros:
- Full control over determinism and iteration semantics.

Cons:
- Highest complexity and maintenance cost for notebook use.

## Recommended Design

Adopt Approach A.

### Architecture

1. **Dataset Resolver**
   - Resolves `project_root` and `dataset_path`.
   - Validates file existence.

2. **Streaming Loader**
   - Creates iterable dataset via HF streaming JSON loader.
   - Applies optional buffer shuffle with fixed seed.

3. **Formatter**
   - Uses existing `format_row` contract to produce `{"text": ...}` lazily.

4. **Step Calculator**
   - Counts non-empty JSONL lines with a stream reader (constant-memory).
   - Computes `global_batch`, `steps_per_epoch`, `max_steps`.

5. **Trainer**
   - Keeps `SFTTrainer` usage.
   - Uses `max_steps` and retains checkpoint/output behavior.

### Data Flow

1. `dataset_path` -> stream of JSON objects (`instruction`, `input`, `output`).
2. Streaming `map(format_row)` -> stream of `text`.
3. `SFTTrainer` consumes text stream.
4. Training progresses by computed `max_steps`.
5. Checkpoints and final adapter/tokenizer are saved as before.

## Determinism and Epoch Semantics

For strict practical full-epoch equivalence:

1. `num_examples` obtained from line-count prepass.
2. `global_batch = per_device_train_batch_size * gradient_accumulation_steps * world_size`
3. `steps_per_epoch = ceil(num_examples / global_batch)`
4. `max_steps = steps_per_epoch * target_epochs`

Notes:
- This yields deterministic, epoch-equivalent step counts.
- With streaming datasets, shuffling is approximate (buffer-based), not full permutation.
- Dataset file must be treated as immutable between resume runs.

## Error Handling

1. Raise `FileNotFoundError` when dataset file is missing.
2. Raise `ValueError` when line count is zero.
3. Raise clear schema error if required keys are missing in a row.
4. Print computed run metadata (`num_examples`, `global_batch`, `steps_per_epoch`, `max_steps`) before training starts.

## Testing and Validation Plan

1. **Smoke test**
   - Run notebook with current dataset.
   - Confirm no list-based full materialization is present.

2. **Semantic check**
   - Verify first formatted `text` sample is correct.

3. **Step check**
   - Confirm computed `steps_per_epoch` matches expected value from known line count.

4. **Training check**
   - Confirm checkpoints are created at configured intervals.
   - Confirm final adapter/tokenizer save paths are unchanged.

5. **Regression check**
   - Ensure inference test cell remains functional after training.

## Notebook-Level Changes (Planned)

1. Replace `Dataset.from_list` cell with streaming `load_dataset`.
2. Keep formatter logic but apply it lazily on iterable dataset.
3. Add helper to compute `num_examples` from JSONL by streamed line count.
4. Replace `num_train_epochs`-driven control with computed `max_steps`.
5. Replace deprecated `warmup_ratio` with computed `warmup_steps`.

## Acceptance Criteria

1. Notebook can train on large JSONL without OOM caused by dataset ingestion.
2. Training run uses computed `max_steps` consistent with desired epoch count.
3. Existing output artifacts and save behavior remain unchanged.
4. Run metadata is printed and auditable before training begins.

