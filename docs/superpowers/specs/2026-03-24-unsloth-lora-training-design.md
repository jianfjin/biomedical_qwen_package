# Unsloth LoRA Training Script Design

Date: 2026-03-24
Project: biomedical_qwen_package
Status: Approved design (ready for implementation planning)

## 1. Goal

Create a single Python CLI script to fine-tune a quantized Qwen-family model with Unsloth + LoRA for chat-style supervised fine-tuning (SFT) using JSONL records with:

- `instruction`
- `input`
- `output`

The script should run on a Linux/CUDA environment by default and produce reusable LoRA adapter artifacts.

## 2. Confirmed Decisions

- Scope: one-file training CLI (approach 1)
- Runtime target: Linux server/workstation with CUDA
- Objective: chat SFT (`instruction/input/output`)
- Default dataset path: `data/dataset/sft_train.jsonl`
- Base model default: known Unsloth alias with CLI override
- Quantization/LoRA default: 4-bit + LoRA rank 16

## 3. Candidate Approaches

## 3.1 Single-file training CLI (chosen)

Pros:
- Fastest delivery
- Easiest to run and debug
- Minimal moving parts for first training runs

Cons:
- Less modular than package-style code

## 3.2 Config-driven trainer

Pros:
- Better run reproducibility via config files
- Easier parameter sweeps

Cons:
- More complexity immediately

## 3.3 Package-style trainer

Pros:
- Best long-term maintainability
- Clean module boundaries

Cons:
- Overhead not justified for first deliverable

## 4. Architecture

Script name: `train_unsloth_lora.py`

Execution flow:
1. Parse CLI arguments.
2. Validate environment and dataset schema.
3. Load quantized model + tokenizer via Unsloth.
4. Attach LoRA adapters.
5. Format dataset examples into SFT prompt text.
6. Train via TRL `SFTTrainer`.
7. Save adapters/tokenizer and run metadata.

## 5. Components

## 5.1 `parse_args()`

Defines CLI flags with practical defaults.

Required/primary flags:
- `--train-file` (default `data/dataset/sft_train.jsonl`)
- `--model-name` (default `unsloth/Qwen2.5-1.5B-Instruct`, overrideable)
- `--output-dir` (default `outputs/qwen_lora`)
- `--max-seq-length`
- `--learning-rate`
- `--num-train-epochs` or `--max-steps`
- `--per-device-train-batch-size`
- `--gradient-accumulation-steps`
- `--seed`

LoRA/quantization defaults:
- `--load-in-4bit true`
- `--lora-r 16`
- `--lora-alpha` and `--lora-dropout` exposed

## 5.2 `load_sft_dataset(path)`

Responsibilities:
- Read JSONL safely.
- Validate each line has string keys: `instruction`, `input`, `output`.
- Fail fast with exact line number and offending key.

## 5.3 `format_example(row)`

Converts row to deterministic training text, e.g.:

```text
### Instruction:
{instruction}

### Input:
{input}

### Response:
{output}
```

## 5.4 `build_model_and_tokenizer(args)`

Responsibilities:
- `FastLanguageModel.from_pretrained(...)`
- enforce quantized loading default (`load_in_4bit=True`)
- attach LoRA with `FastLanguageModel.get_peft_model(...)`
- keep target modules configurable

## 5.5 `train(args, dataset, model, tokenizer)`

Responsibilities:
- construct `SFTTrainer`
- set `TrainingArguments`
- run training loop
- emit concise logs and final metrics

## 5.6 `save_artifacts(args, trainer, tokenizer)`

Outputs:
- LoRA adapter weights
- tokenizer files
- `run_config.json` with effective args and timestamp

## 6. Data Flow

1. JSONL input file
2. row-level validation
3. prompt formatting
4. trainer tokenization and batching
5. model update on LoRA params
6. output artifacts in `--output-dir`

## 7. Error Handling

Expected failures and handling:
- Missing file: clear file path message.
- Invalid JSON line: line-numbered parse error.
- Missing required columns: first offending record with key details.
- CUDA OOM: actionable remediation (`batch size`, `grad accum`, `max_seq_length`).
- Missing dependencies: explicit install guidance.

## 8. Verification Strategy

1. Smoke test with `biomed_sft_sample.jsonl` and very small steps (`--max-steps 5`).
2. Full run on `data/dataset/sft_train.jsonl`.
3. Verify output artifacts exist and can be reloaded.
4. Optional: quick inference sanity prompt after training.

## 9. Non-Goals (this iteration)

- Multi-dataset mixing logic
- Distributed/multi-node training orchestration
- Full experiment tracking backend integration
- Packaging as a reusable Python module

## 10. Implementation Readiness

This design is approved and ready to convert into an implementation plan, then code.
