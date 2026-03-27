from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    base_model_name: str = "unsloth/Qwen2.5-1.5B-Instruct"
    adapter_path: str = "outputs/qwen_biomed_lora_euclinic"
    merged_model_path: str = "outputs/qwen_biomed_gguf"
    model_load_mode: str = "auto"
    sqlite_path: str = "outputs/chat_sessions.db"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    max_input_chars: int = 20_000
    max_session_messages: int = 64
    generation_timeout_seconds: int = 120
    max_concurrent_generations: int = 1


def load_config() -> AppConfig:
    return AppConfig(
        host=os.getenv("BIOCHAT_HOST", "127.0.0.1"),
        port=int(os.getenv("BIOCHAT_PORT", "8000")),
        base_model_name=os.getenv("BIOCHAT_BASE_MODEL", "unsloth/Qwen2.5-1.5B-Instruct"),
        adapter_path=os.getenv("BIOCHAT_ADAPTER_PATH", "outputs/qwen_biomed_lora_euclinic"),
        merged_model_path=os.getenv("BIOCHAT_MERGED_MODEL_PATH", "outputs/qwen_biomed_gguf"),
        model_load_mode=os.getenv("BIOCHAT_MODEL_LOAD_MODE", "auto"),
        sqlite_path=os.getenv("BIOCHAT_SQLITE_PATH", "outputs/chat_sessions.db"),
        max_new_tokens=int(os.getenv("BIOCHAT_MAX_NEW_TOKENS", "512")),
        temperature=float(os.getenv("BIOCHAT_TEMPERATURE", "0.7")),
        top_p=float(os.getenv("BIOCHAT_TOP_P", "0.9")),
        max_input_chars=int(os.getenv("BIOCHAT_MAX_INPUT_CHARS", "20000")),
        max_session_messages=int(os.getenv("BIOCHAT_MAX_SESSION_MESSAGES", "64")),
        generation_timeout_seconds=int(os.getenv("BIOCHAT_GENERATION_TIMEOUT_SECONDS", "120")),
        max_concurrent_generations=int(os.getenv("BIOCHAT_MAX_CONCURRENT_GENERATIONS", "1")),
    )

