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
    if per_device_train_batch_size <= 0:
        raise ValueError("per_device_train_batch_size must be > 0")
    if gradient_accumulation_steps <= 0:
        raise ValueError("gradient_accumulation_steps must be > 0")
    if world_size <= 0:
        raise ValueError("world_size must be > 0")
    if target_epochs <= 0:
        raise ValueError("target_epochs must be > 0")
    if warmup_ratio < 0:
        raise ValueError("warmup_ratio must be >= 0")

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
