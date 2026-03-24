from __future__ import annotations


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
