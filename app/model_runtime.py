from __future__ import annotations

from pathlib import Path
from threading import Thread
from typing import Any, Iterator


def is_hf_model_dir(path: str) -> bool:
    """Return True when path looks like a Hugging Face model directory."""
    directory = Path(path)
    if not directory.exists() or not directory.is_dir():
        return False

    has_config = (directory / "config.json").exists()
    has_weights = any(
        candidate.exists()
        for candidate in (
            directory / "model.safetensors",
            directory / "pytorch_model.bin",
            directory / "model.safetensors.index.json",
            directory / "pytorch_model.bin.index.json",
        )
    )
    return has_config and has_weights


def has_gguf_files(path: str) -> bool:
    directory = Path(path)
    if not directory.exists() or not directory.is_dir():
        return False
    return any(directory.glob("*.gguf"))


def resolve_load_mode_target(
    mode: str,
    merged_exists: bool,
    merged_path: str,
    base_model_name: str,
    adapter_path: str,
) -> dict[str, str]:
    normalized = (mode or "auto").strip().lower()

    if normalized == "merged":
        return {"kind": "merged", "model_path": merged_path}
    if normalized == "base_adapter":
        return {
            "kind": "base_adapter",
            "base_model_name": base_model_name,
            "adapter_path": adapter_path,
        }
    if normalized == "auto":
        if merged_exists:
            return {"kind": "merged", "model_path": merged_path}
        return {
            "kind": "base_adapter",
            "base_model_name": base_model_name,
            "adapter_path": adapter_path,
        }
    raise ValueError("Unsupported model load mode. Expected one of: auto, merged, base_adapter")


class ModelRuntime:
    def __init__(
        self,
        base_model_name: str,
        adapter_path: str,
        merged_model_path: str,
        load_mode: str = "auto",
    ) -> None:
        self.base_model_name = base_model_name
        self.adapter_path = adapter_path
        self.merged_model_path = merged_model_path
        self.load_mode = load_mode
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.loaded: bool = False
        self.loaded_model_id: str = "unloaded"

    def load(self) -> None:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        merged_hf_ready = is_hf_model_dir(self.merged_model_path)
        target = resolve_load_mode_target(
            mode=self.load_mode,
            merged_exists=merged_hf_ready,
            merged_path=self.merged_model_path,
            base_model_name=self.base_model_name,
            adapter_path=self.adapter_path,
        )

        if target["kind"] == "merged":
            if not merged_hf_ready:
                if has_gguf_files(self.merged_model_path):
                    raise ValueError(
                        "Merged model path points to GGUF artifacts, which are not loadable with "
                        "transformers AutoModelForCausalLM. Use BIOCHAT_MODEL_LOAD_MODE=base_adapter "
                        "or set BIOCHAT_MERGED_MODEL_PATH to a merged Hugging Face model directory."
                    )
                raise ValueError(
                    "Merged model path is not a valid Hugging Face model directory "
                    f"(missing config/weights): {self.merged_model_path}"
                )
            model = AutoModelForCausalLM.from_pretrained(
                target["model_path"],
                torch_dtype="auto",
                device_map="auto",
            )
            tokenizer = AutoTokenizer.from_pretrained(target["model_path"])
            loaded_model_id = target["model_path"]
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                target["base_model_name"],
                torch_dtype="auto",
                device_map="auto",
            )
            model = PeftModel.from_pretrained(base_model, target["adapter_path"])
            tokenizer_source = (
                target["adapter_path"]
                if Path(target["adapter_path"]).exists()
                else target["base_model_name"]
            )
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
            loaded_model_id = f"{target['base_model_name']}+{target['adapter_path']}"

        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id

        self.model = model
        self.tokenizer = tokenizer
        self.loaded = True
        self.loaded_model_id = loaded_model_id

    def _render_prompt(self, messages: list[dict[str, str]]) -> str:
        assert self.tokenizer is not None
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        generation_config: dict[str, Any],
    ) -> Iterator[str]:
        if not self.loaded or self.model is None or self.tokenizer is None:
            raise RuntimeError("Model runtime is not loaded.")

        from transformers import TextIteratorStreamer

        prompt = self._render_prompt(messages)
        inputs = self.tokenizer(prompt, return_tensors="pt")

        try:
            model_device = next(self.model.parameters()).device
            inputs = {key: tensor.to(model_device) for key, tensor in inputs.items()}
        except Exception:
            pass

        temperature = float(generation_config.get("temperature", 0.7))
        top_p = float(generation_config.get("top_p", 0.9))
        max_new_tokens = int(generation_config.get("max_new_tokens", 512))
        do_sample = temperature > 0.0

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )
        generate_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }

        worker = Thread(target=self.model.generate, kwargs=generate_kwargs, daemon=True)
        worker.start()
        for text in streamer:
            yield text
        worker.join(timeout=1)
