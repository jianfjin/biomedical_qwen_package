from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = PROJECT_ROOT / "pipelines" / "model_training"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from streaming_dataset_utils import compute_training_schedule, count_non_empty_jsonl_rows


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


def test_compute_training_schedule_matches_notebook_global_batch_8():
    schedule = compute_training_schedule(
        num_examples=17796,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        world_size=1,
        target_epochs=1.0,
        warmup_ratio=0.03,
    )
    assert schedule["global_batch"] == 8
    assert schedule["steps_per_epoch"] == 2225
    assert schedule["max_steps"] == 2225
    assert schedule["warmup_steps"] == 66
