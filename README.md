# Unsloth QLoRA Trainer

This repository includes `train_unsloth_lora.py`, a CLI trainer for supervised fine-tuning on instruction datasets with Unsloth + LoRA.

## Dataset Schema

Training data must be JSONL with one object per line:

```json
{"instruction":"...", "input":"...", "output":"..."}
```

Required keys per row:
- `instruction`
- `input`
- `output`

Default training file:
- `data/dataset/sft_train.jsonl`

## Run Training

Default command:

```bash
python train_unsloth_lora.py
```

Useful overrides:

```bash
python train_unsloth_lora.py \
  --train-file data/dataset/sft_train.jsonl \
  --output-dir outputs/unsloth_lora \
  --model-name unsloth/Qwen2.5-1.5B-Instruct \
  --max-steps 60
```

## Smoke Test Command

Use a tiny run to verify wiring:

```bash
python train_unsloth_lora.py --train-file biomed_sft_sample.jsonl --output-dir outputs/smoke --max-steps 5 --per-device-train-batch-size 1 --gradient-accumulation-steps 1
```

To also export a merged full model:

```bash
python train_unsloth_lora.py --train-file biomed_sft_sample.jsonl --output-dir outputs/smoke --merge-and-save outputs/merged/smoke
```

## Output Artifacts

After successful training, `--output-dir` contains:
- LoRA adapter files (from `model.save_pretrained(...)`)
- tokenizer files (from `tokenizer.save_pretrained(...)`)
- `run_config.json` with CLI/runtime metadata

## Environment Notes

- Target runtime is Linux + CUDA for full training.
- `bitsandbytes` is included for 4-bit quantization paths.
- On Windows or CPU-only environments, full smoke training may fail; use `python train_unsloth_lora.py --help` and unit tests for local validation.

## CTIS Data Split Pipeline

Use the CTIS leakage-safe splitter to prepare train/valid/test files from `data/source/CTIS_trials.csv`:

```bash
python pipelines/data_processing/ctis_leakage_safe_splits.py \
  --input-csv data/source/CTIS_trials.csv \
  --out-dir data/dataset/euclinicaltrials \
  --split-mode time \
  --valid-ratio 0.1 \
  --test-ratio 0.1
```

By default, the command fails if output files already exist. To replace existing files, add:

```bash
--overwrite
```

Generated files:
- `sft_train.jsonl`
- `sft_valid.jsonl`
- `trial_success_train.csv`
- `trial_success_valid.csv`
- `trial_success_test.csv`
- `split_manifest.json`
- `split_ids/train_trial_ids.txt`
- `split_ids/valid_trial_ids.txt`
- `split_ids/test_trial_ids.txt`

## FastAPI Chat Server

The repo includes a FastAPI service for chatting with the trained model artifacts.

### Install dependencies

```bash
uv sync
```

### Run the server

```bash
uv run uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Default model loading:
- load mode: `auto`
- adapter path: `outputs/smoke`
- merged path fallback target: `outputs/merged/smoke`

### `/chat` streaming example

```bash
curl -N -X POST "http://127.0.0.1:8000/chat" \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"Summarize trial endpoint selection in phase 2 oncology study.\"}"
```

### `/v1/chat/completions` streaming example

```bash
curl -N -X POST "http://127.0.0.1:8000/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"biomed-local\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Explain intent-to-treat analysis.\"}]}"
```

## Validation Notebook

Use `biomedical_model_validation.ipynb` to evaluate a trained adapter on both:
- binary trial-success classification (`ROC-AUC`, `PR-AUC`, `F1`, confusion stats)
- SFT text quality (`ROUGE`, `BLEU`, `BERTScore`) plus LLM-as-judge scores

Default inputs:
- `data/dataset/trial_success_test.csv`
- `data/dataset/sft_valid.jsonl`
- base model: `unsloth/Qwen2.5-1.5B-Instruct`
- adapter: `outputs/smoke`

Quick mode is enabled by default for smaller sample sizes.
Set `QUICK_MODE = False` in the notebook for full-run evaluation.

Artifacts are saved under:
- `outputs/eval/<timestamp>/`

Common issues:
- GPU OOM: reduce `MAX_NEW_TOKENS_*` and sample sizes.
- JSON parse failures in model outputs: check `parse_failure_count` and review raw outputs in saved files.
- Slow BERTScore on large sets: disable with `ENABLE_BERTSCORE = False`.
