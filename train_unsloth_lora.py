from __future__ import annotations

import argparse
import json
from pathlib import Path


def validate_row(row: dict, line_no: int) -> None:
    required = ("instruction", "input", "output")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"Line {line_no}: missing required keys: {', '.join(missing)}")


def format_example(row: dict) -> str:
    return (
        "### Instruction:\n"
        f"{row['instruction']}\n\n"
        "### Input:\n"
        f"{row['input']}\n\n"
        "### Response:\n"
        f"{row['output']}"
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Fine-tune an Unsloth Qwen model with QLoRA.")
    parser.add_argument(
        "--train-file",
        type=Path,
        default=Path("data/dataset/sft_train.jsonl"),
        help="Path to instruction/input/output JSONL training data.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="unsloth/Qwen2.5-1.5B-Instruct",
        help="Model name or local path to load with Unsloth.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Load base model in 4-bit precision.",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
        help="LoRA rank.",
    )
    return parser.parse_args(argv)


def load_jsonl_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_no}: {exc.msg}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(f"Invalid JSON object at line {line_no}: expected object.")
            rows.append(parsed)
    return rows
