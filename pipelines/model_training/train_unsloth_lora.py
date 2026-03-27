from __future__ import annotations

import argparse
import json
import sys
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
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument("--max-seq-length", type=int, default=2048, help="Maximum sequence length.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/unsloth_lora"),
        help="Directory for training artifacts.",
    )
    parser.add_argument(
        "--merge-and-save",
        type=Path,
        default=None,
        help="Optional output path to save merged full model weights after training.",
    )
    parser.add_argument("--seed", type=int, default=3407, help="Random seed.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay.")
    parser.add_argument("--warmup-steps", type=int, default=5, help="Warmup steps.")
    parser.add_argument("--logging-steps", type=int, default=1, help="Logging interval.")
    parser.add_argument("--max-steps", type=int, default=60, help="Total optimization steps.")
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=2,
        help="Per-device training batch size.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps.",
    )
    parser.add_argument(
        "--lr-scheduler-type",
        type=str,
        default="linear",
        help="Scheduler type for TrainingArguments.",
    )
    parser.add_argument("--optim", type=str, default="adamw_8bit", help="Optimizer name.")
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


def build_training_text(rows: list[dict]) -> list[str]:
    texts: list[str] = []
    for line_no, row in enumerate(rows, start=1):
        validate_row(row, line_no=line_no)
        texts.append(format_example(row))
    return texts


def build_model_and_tokenizer(args):
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
    )
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )
    return model, tokenizer


def create_trainer(args, model, tokenizer, dataset_texts):
    from datasets import Dataset
    from transformers import TrainingArguments
    from trl import SFTTrainer

    train_dataset = Dataset.from_dict({"text": dataset_texts})
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        logging_steps=args.logging_steps,
        optim=args.optim,
        weight_decay=args.weight_decay,
        lr_scheduler_type=args.lr_scheduler_type,
        seed=args.seed,
        report_to="none",
    )
    return SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        dataset_text_field="text",
        max_seq_length=args.max_seq_length,
        packing=False,
        args=training_args,
    )


def save_artifacts(args, model, tokenizer, extra_metadata: dict | None = None) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if model is not None and hasattr(model, "save_pretrained"):
        model.save_pretrained(str(output_dir))
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(output_dir))

    metadata = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if extra_metadata:
        metadata.update(extra_metadata)
    (output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def merge_and_save_model(model, tokenizer, merge_output_dir: Path) -> None:
    if not hasattr(model, "merge_and_unload"):
        raise ValueError("Model does not support merge_and_unload for merged export.")

    merge_output_dir.mkdir(parents=True, exist_ok=True)
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(str(merge_output_dir), safe_serialization=True)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(merge_output_dir))


def main(argv=None) -> int:
    try:
        args = parse_args(argv)
        rows = load_jsonl_rows(args.train_file)
        dataset_texts = build_training_text(rows)
        model, tokenizer = build_model_and_tokenizer(args)
        trainer = create_trainer(args, model, tokenizer, dataset_texts)
        trainer.train()
        save_artifacts(args, model, tokenizer, extra_metadata={"train_rows": len(rows)})
        if args.merge_and_save:
            merge_and_save_model(model, tokenizer, args.merge_and_save)
        return 0
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # pragma: no cover - runtime path for external libs/hardware
        print(f"Training failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
