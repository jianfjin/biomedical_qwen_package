from __future__ import annotations

from pathlib import Path

STEP9_SOURCE_IN_MEMORY = "in_memory"
STEP9_SOURCE_FROM_SAVED_ADAPTER = "from_saved_adapter"
STEP9_ALLOWED_SOURCES = (
    STEP9_SOURCE_IN_MEMORY,
    STEP9_SOURCE_FROM_SAVED_ADAPTER,
)

REQUIRED_ADAPTER_FILES = ("adapter_config.json",)
REQUIRED_ADAPTER_WEIGHT_FILES = ("adapter_model.safetensors", "adapter_model.bin")
REQUIRED_TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json")


def normalize_step9_source(source: str) -> str:
    normalized = (source or "").strip().lower()
    if normalized not in STEP9_ALLOWED_SOURCES:
        allowed = ", ".join(STEP9_ALLOWED_SOURCES)
        raise ValueError(
            f"Invalid STEP9 model source '{source}'. Allowed values: {allowed}"
        )
    return normalized


def _assert_any_exists(directory: Path, filenames: tuple[str, ...], label: str) -> None:
    if any((directory / name).exists() for name in filenames):
        return
    raise FileNotFoundError(
        f"Missing {label} in adapter directory '{directory}'. "
        f"Expected one of: {', '.join(filenames)}"
    )


def validate_saved_adapter_directory(project_root: Path, adapter_relative_path: str) -> Path:
    adapter_dir = (project_root / adapter_relative_path).resolve()
    if not adapter_dir.exists():
        raise FileNotFoundError(
            "Missing adapter directory for Step 9 reconnect export: "
            f"'{adapter_dir}'. Expected Step 7 output path "
            f"'{project_root / adapter_relative_path}'."
        )

    for filename in REQUIRED_ADAPTER_FILES:
        file_path = adapter_dir / filename
        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing required adapter file '{file_path}'. "
                "Re-run Step 7 or restore adapter artifacts before Step 9."
            )

    _assert_any_exists(adapter_dir, REQUIRED_ADAPTER_WEIGHT_FILES, "adapter weights")
    _assert_any_exists(adapter_dir, REQUIRED_TOKENIZER_FILES, "tokenizer metadata")
    return adapter_dir


def _default_fast_model_loader(**kwargs):
    from unsloth import FastLanguageModel

    return FastLanguageModel.from_pretrained(**kwargs)


def load_model_for_step9(
    *,
    source: str,
    project_root: Path,
    adapter_relative_path: str,
    model_name: str,
    max_seq_length: int,
    load_in_4bit: bool,
    model=None,
    tokenizer=None,
    fast_model_loader=None,
):
    resolved_source = normalize_step9_source(source)

    if resolved_source == STEP9_SOURCE_IN_MEMORY:
        if model is None or tokenizer is None:
            raise ValueError(
                "STEP9 model source is 'in_memory' but model/tokenizer are missing. "
                "Either run Step 4+ first or switch STEP9 model source to "
                "'from_saved_adapter'."
            )
        return model, tokenizer

    adapter_dir = validate_saved_adapter_directory(project_root, adapter_relative_path)
    loader = fast_model_loader or _default_fast_model_loader
    loaded_model, loaded_tokenizer = loader(
        model_name=str(adapter_dir),
        max_seq_length=max_seq_length,
        dtype=None,
        load_in_4bit=load_in_4bit,
    )
    return loaded_model, loaded_tokenizer


def export_gguf(
    *,
    model,
    tokenizer,
    project_root: Path,
    save_directory: str = "qwen_biomed_gguf",
    quantization_method: str = "q4_k_m",
):
    if not hasattr(model, "save_pretrained_gguf"):
        raise ValueError(
            "Loaded model does not support save_pretrained_gguf. "
            "Check adapter/base-model compatibility and reload Step 9."
        )

    save_dir = project_root / "outputs" / save_directory
    result = model.save_pretrained_gguf(
        save_directory=str(save_dir),
        tokenizer=tokenizer,
        quantization_method=quantization_method,
    )
    print(f"GGUF export complete. Base folder: {save_directory}")
    return result
