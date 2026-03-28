# Streaming Dataset Training Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Convert `biomedical_qwen_unsloth_colab.ipynb` to constant-memory dataset streaming while preserving 1-GPU epoch-equivalent training via computed `max_steps`.

**Architecture:** Introduce a small, testable utility module for JSONL row counting and step math, then update notebook cells to load data with Hugging Face streaming and train with computed `max_steps`/`warmup_steps`. Keep the current Unsloth + `SFTTrainer` flow and artifact paths unchanged, and avoid multi-GPU/parallel training changes.

**Tech Stack:** Python 3.12, Hugging Face Datasets (streaming), TRL `SFTTrainer`, Transformers `TrainingArguments`, Unsloth, `pytest`, Jupyter notebook JSON format

---

## Scope and Constraints

- 1 GPU only (`world_size = 1`) for this phase.
- No parallel/distributed launcher changes in this implementation.
- DRY + YAGNI: only add reusable helpers needed for this notebook.
- TDD-first for helper logic and run metadata calculations.
- References: `@test-driven-development`, `@verification-before-completion`.

## File Structure (Locked Before Tasks)

- Create: `pipelines/model_training/streaming_dataset_utils.py`
  - Responsibility: constant-memory JSONL row counting + deterministic step/warmup computation.
- Create: `tests/test_streaming_dataset_utils.py`
  - Responsibility: unit coverage for row counting and step math.
- Modify: `pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb`
  - Responsibility: switch from `Dataset.from_list` to streaming loader, consume helper functions, print run metadata, and train with `max_steps`.

## Chunk 1: Add Tested Step-Calculation Utilities

### Task 1: Add failing tests for row counting and max-step computation

**Files:**
- Create: `tests/test_streaming_dataset_utils.py`
- Test: `tests/test_streaming_dataset_utils.py`

- [ ] **Step 1: Write failing tests**

```python
from pathlib import Path
import pytest

from pipelines.model_training.streaming_dataset_utils import (
    count_non_empty_jsonl_rows,
    compute_training_schedule,
)


def test_count_non_empty_jsonl_rows_counts_only_nonblank_lines(tmp_path: Path):
    path = tmp_path / "sample.jsonl"
    path.write_text('{"a":1}\n\n{"b":2}\n', encoding="utf-8")
    assert count_non_empty_jsonl_rows(path) == 2


def test_compute_training_schedule_for_single_gpu_epoch_equivalent():
    schedule = compute_training_schedule(
        num_examples=25056,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        world_size=1,
        target_epochs=1.0,
        warmup_ratio=0.03,
    )
    assert schedule["global_batch"] == 8
    assert schedule["steps_per_epoch"] == 3132
    assert schedule["max_steps"] == 3132
    assert schedule["warmup_steps"] == 93


def test_compute_training_schedule_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        compute_training_schedule(
            num_examples=0,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            world_size=1,
            target_epochs=1.0,
            warmup_ratio=0.03,
        )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_streaming_dataset_utils.py -v`  
Expected: FAIL because `streaming_dataset_utils.py` does not exist yet.

- [ ] **Step 3: Implement minimal helper module**

```python
from __future__ import annotations

import math
from pathlib import Path


def count_non_empty_jsonl_rows(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def compute_training_schedule(
    *,
    num_examples: int,
    per_device_train_batch_size: int,
    gradient_accumulation_steps: int,
    world_size: int,
    target_epochs: float,
    warmup_ratio: float,
) -> dict[str, int]:
    if num_examples <= 0:
        raise ValueError("num_examples must be > 0")
    if per_device_train_batch_size <= 0 or gradient_accumulation_steps <= 0 or world_size <= 0:
        raise ValueError("batch/accumulation/world_size must be > 0")
    if target_epochs <= 0:
        raise ValueError("target_epochs must be > 0")

    global_batch = per_device_train_batch_size * gradient_accumulation_steps * world_size
    steps_per_epoch = math.ceil(num_examples / global_batch)
    max_steps = max(1, math.ceil(steps_per_epoch * target_epochs))
    warmup_steps = max(1, int(max_steps * warmup_ratio))
    return {
        "global_batch": global_batch,
        "steps_per_epoch": steps_per_epoch,
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_streaming_dataset_utils.py -v`  
Expected: PASS (all tests green).

- [ ] **Step 5: Commit**

```bash
git add pipelines/model_training/streaming_dataset_utils.py tests/test_streaming_dataset_utils.py
git commit -m "feat: add streaming dataset schedule helpers with unit tests"
```

## Chunk 2: Update Notebook to Stream Data and Use Computed Steps

### Task 2: Replace eager JSONL loading with streaming loader cell

**Files:**
- Modify: `pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb`

- [ ] **Step 1: Edit the data-loading code cell to use streaming**

Replace the current `Dataset.from_list` block with:

```python
from datasets import load_dataset
from pathlib import Path
import sys

project_root = Path.cwd().resolve()
if not (project_root / "data").exists() and (project_root.parent.parent / "data").exists():
    project_root = project_root.parent.parent

dataset_path = project_root / "data/dataset/euclinicaltrials/sft_train.jsonl"
if not dataset_path.exists():
    raise FileNotFoundError(f"Missing dataset file: {dataset_path.resolve()}")

sys.path.insert(0, str(project_root / "pipelines" / "model_training"))
from streaming_dataset_utils import count_non_empty_jsonl_rows, compute_training_schedule

num_examples = count_non_empty_jsonl_rows(dataset_path)
if num_examples <= 0:
    raise ValueError(f"Dataset has no non-empty rows: {dataset_path}")

raw_dataset = load_dataset(
    "json",
    data_files=str(dataset_path),
    split="train",
    streaming=True,
)
raw_dataset = raw_dataset.shuffle(seed=3407, buffer_size=10000)
```

- [ ] **Step 2: Run notebook cell and verify expected behavior**

Expected:
- No list materialization (`examples = [...]`) in memory.
- `raw_dataset` is iterable dataset type.
- No file-not-found/schema exceptions on valid data.

- [ ] **Step 3: Commit**

```bash
git add pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb
git commit -m "feat: switch unsloth colab notebook dataset loading to HF streaming"
```

### Task 3: Update formatter and training cells to consume stream and computed schedule

**Files:**
- Modify: `pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb`

- [ ] **Step 1: Update formatting cell for lazy mapping**

```python
system_prompt = (
    "You are a biomedical research assistant. "
    "Use only the provided evidence. Be precise, cautious, and structured."
)

def format_row(row):
    required = ("instruction", "input", "output")
    missing = [k for k in required if k not in row]
    if missing:
        raise ValueError(f"Missing required keys in row: {missing}")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Instruction:\n{row['instruction']}\n\nInput:\n{row['input']}"},
        {"role": "assistant", "content": row["output"]},
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    return {"text": text}

dataset = raw_dataset.map(format_row)
first_item = next(iter(dataset))
print(first_item["text"][:800])
```

- [ ] **Step 2: Update training-argument construction**

```python
from transformers import TrainingArguments
from trl import SFTTrainer
import torch

target_epochs = 1.0
schedule = compute_training_schedule(
    num_examples=num_examples,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    world_size=1,
    target_epochs=target_epochs,
    warmup_ratio=0.03,
)
print(
    {
        "num_examples": num_examples,
        "global_batch": schedule["global_batch"],
        "steps_per_epoch": schedule["steps_per_epoch"],
        "max_steps": schedule["max_steps"],
        "warmup_steps": schedule["warmup_steps"],
    }
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    packing=False,
    args=TrainingArguments(
        output_dir=str(project_root / "outputs/qwen_biomed_lora_euclinic"),
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        max_steps=schedule["max_steps"],
        warmup_steps=schedule["warmup_steps"],
        learning_rate=2e-4,
        logging_steps=50,
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        report_to="none",
        seed=3407,
    ),
)
```

- [ ] **Step 3: Run the updated cells and verify expected outputs**

Expected:
- First formatted sample prints correctly.
- Schedule print shows deterministic numbers.
- `trainer.train()` starts and checkpointing behavior is unchanged.

- [ ] **Step 4: Commit**

```bash
git add pipelines/model_training/biomedical_qwen_unsloth_colab.ipynb
git commit -m "feat: train unsloth notebook with computed max_steps and warmup_steps"
```

## Chunk 3: Verification and Documentation

### Task 4: Verify notebook and tests, then document run metadata

**Files:**
- Modify: `docs/superpowers/specs/2026-03-28-streaming-dataset-training-design.md` (only if implementation deviates)
- Modify: `docs/superpowers/plans/2026-03-28-streaming-dataset-training-implementation.md` (mark completed checkboxes during execution)
- Test: `tests/test_streaming_dataset_utils.py`

- [ ] **Step 1: Run utility unit tests**

Run: `uv run pytest tests/test_streaming_dataset_utils.py -v`  
Expected: PASS.

- [ ] **Step 2: Run focused regression tests for existing trainer helpers**

Run: `uv run pytest tests/test_train_unsloth_lora.py -v`  
Expected: PASS (no regressions introduced by utility additions).

- [ ] **Step 3: Run notebook smoke pass (manual or notebook-runner)**

Minimum manual validation in notebook:
- Run dataset load cell.
- Run format cell.
- Run training cell until first logging/checkpoint milestone.

Expected:
- No OOM caused by dataset ingestion.
- `max_steps` equals computed epoch-equivalent value.
- Save path behavior remains unchanged.

- [ ] **Step 4: Commit verification-only updates if any docs changed**

```bash
git add docs/superpowers/specs/2026-03-28-streaming-dataset-training-design.md docs/superpowers/plans/2026-03-28-streaming-dataset-training-implementation.md
git commit -m "docs: record streaming notebook verification outcomes"
```

