# save as: smoke-test-gguf-export.ps1
# run:
#   Set-ExecutionPolicy -Scope Process Bypass -Force
#   .\smoke-test-gguf-export.ps1
#
# optional:
#   .\smoke-test-gguf-export.ps1 -ModelName "unsloth/Qwen2.5-1.5B-Instruct" -Quantization "q8_0" -OutDir "outputs/gguf_smoke"

[CmdletBinding()]
param(
    [string]$ModelName = "unsloth/Qwen2.5-1.5B-Instruct",
    [string]$Quantization = "q8_0",
    [string]$OutDir = "outputs/gguf_smoke",
    [int]$MaxSeqLength = 512
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

function Assert-Path($p, $msg) {
    if (-not (Test-Path $p)) { throw $msg }
}

Write-Host "=== Validate environment ===" -ForegroundColor Cyan
$pythonExe = ".\.venv\Scripts\python.exe"
Assert-Path $pythonExe "Missing venv Python at $pythonExe"

$llamaCpp = "$env:USERPROFILE\.unsloth\llama.cpp"
$quantizerCandidates = @(
    Join-Path $llamaCpp "build\bin\Release\llama-quantize.exe"
    Join-Path $llamaCpp "build\bin\Release\quantize.exe"
    Join-Path $llamaCpp "llama-quantize.exe"
    Join-Path $llamaCpp "quantize.exe"
)
$quantizer = $quantizerCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $quantizer) {
    throw "No llama.cpp quantizer binary found. Build llama.cpp first. Checked:`n$($quantizerCandidates -join "`n")"
}
Assert-Path (Join-Path $llamaCpp "convert_hf_to_gguf.py") "Missing convert_hf_to_gguf.py in $llamaCpp"

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Write-Warning "nvidia-smi not found. If GPU setup is missing, Unsloth may fail."
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "=== Run Unsloth GGUF smoke export ===" -ForegroundColor Cyan
$env:SMOKE_MODEL_NAME = $ModelName
$env:SMOKE_OUT_DIR = (Resolve-Path $OutDir).Path
$env:SMOKE_QUANT = $Quantization
$env:SMOKE_MAX_SEQ = "$MaxSeqLength"

$py = @'
import os
from pathlib import Path
from unsloth import FastLanguageModel

model_name = os.environ["SMOKE_MODEL_NAME"]
out_dir = Path(os.environ["SMOKE_OUT_DIR"])
quant = os.environ["SMOKE_QUANT"]
max_seq = int(os.environ.get("SMOKE_MAX_SEQ", "512"))

print(f"Model: {model_name}")
print(f"Out:   {out_dir}")
print(f"Quant: {quant}")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_name,
    max_seq_length=max_seq,
    dtype=None,
    load_in_4bit=True,
)

# Tiny LoRA attachment (no training) to exercise merge+GGUF export path.
model = FastLanguageModel.get_peft_model(
    model,
    r=4,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_alpha=8,
    lora_dropout=0.0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)

result = model.save_pretrained_gguf(
    save_directory=str(out_dir),
    tokenizer=tokenizer,
    quantization_method=quant,
)
print("save_pretrained_gguf result:", result)

gguf_dir = Path(f"{out_dir}_gguf")
ggufs = sorted(gguf_dir.glob("*.gguf"))
if not ggufs:
    raise RuntimeError(f"No .gguf file found in {gguf_dir}")

print("GGUF files:")
for p in ggufs:
    print(" -", p)
'@

$py | & $pythonExe -

Write-Host "=== Smoke test passed ===" -ForegroundColor Green
Write-Host "GGUF output folder: ${OutDir}_gguf"
