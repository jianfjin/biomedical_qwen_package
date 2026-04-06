import tempfile
import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODULE_DIR = PROJECT_ROOT / "pipelines" / "model_training"
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from unsloth_export_utils import (  # noqa: E402
    STEP9_SOURCE_FROM_SAVED_ADAPTER,
    STEP9_SOURCE_IN_MEMORY,
    export_gguf,
    load_model_for_step9,
    normalize_step9_source,
    validate_saved_adapter_directory,
)


def _write(path: Path) -> None:
    path.write_text("x", encoding="utf-8")


class TestStep9ModeValidation(unittest.TestCase):
    def test_normalize_step9_source_accepts_valid_values(self):
        self.assertEqual(normalize_step9_source("in_memory"), STEP9_SOURCE_IN_MEMORY)
        self.assertEqual(
            normalize_step9_source("FROM_SAVED_ADAPTER"),
            STEP9_SOURCE_FROM_SAVED_ADAPTER,
        )

    def test_normalize_step9_source_rejects_invalid_value(self):
        with self.assertRaises(ValueError) as ctx:
            normalize_step9_source("auto")
        self.assertIn("Allowed values", str(ctx.exception))


class TestAdapterDirectoryValidation(unittest.TestCase):
    def test_validate_saved_adapter_directory_requires_existing_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError) as ctx:
                validate_saved_adapter_directory(
                    project_root=root,
                    adapter_relative_path="outputs/qwen2_biomed_lora_euclinic/final_adapter",
                )
            self.assertIn("Missing adapter directory", str(ctx.exception))

    def test_validate_saved_adapter_directory_requires_adapter_weights_and_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_dir = root / "outputs/qwen2_biomed_lora_euclinic/final_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            _write(adapter_dir / "adapter_config.json")

            with self.assertRaises(FileNotFoundError) as ctx:
                validate_saved_adapter_directory(
                    project_root=root,
                    adapter_relative_path="outputs/qwen2_biomed_lora_euclinic/final_adapter",
                )
            self.assertIn("adapter weights", str(ctx.exception))

            _write(adapter_dir / "adapter_model.safetensors")
            with self.assertRaises(FileNotFoundError) as ctx:
                validate_saved_adapter_directory(
                    project_root=root,
                    adapter_relative_path="outputs/qwen2_biomed_lora_euclinic/final_adapter",
                )
            self.assertIn("tokenizer metadata", str(ctx.exception))

    def test_validate_saved_adapter_directory_accepts_expected_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_dir = root / "outputs/qwen2_biomed_lora_euclinic/final_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            _write(adapter_dir / "adapter_config.json")
            _write(adapter_dir / "adapter_model.safetensors")
            _write(adapter_dir / "tokenizer_config.json")

            out = validate_saved_adapter_directory(
                project_root=root,
                adapter_relative_path="outputs/qwen2_biomed_lora_euclinic/final_adapter",
            )
            self.assertEqual(out, adapter_dir.resolve())


class TestModelLoadingAndExport(unittest.TestCase):
    def test_load_model_for_step9_in_memory_returns_existing_objects(self):
        model = object()
        tokenizer = object()
        out_model, out_tokenizer = load_model_for_step9(
            source="in_memory",
            project_root=Path("."),
            adapter_relative_path="outputs/qwen2_biomed_lora_euclinic/final_adapter",
            model_name="unused",
            max_seq_length=2048,
            load_in_4bit=True,
            model=model,
            tokenizer=tokenizer,
        )
        self.assertIs(out_model, model)
        self.assertIs(out_tokenizer, tokenizer)

    def test_load_model_for_step9_in_memory_requires_model_and_tokenizer(self):
        with self.assertRaises(ValueError) as ctx:
            load_model_for_step9(
                source="in_memory",
                project_root=Path("."),
                adapter_relative_path="outputs/qwen2_biomed_lora_euclinic/final_adapter",
                model_name="unused",
                max_seq_length=2048,
                load_in_4bit=True,
                model=None,
                tokenizer=None,
            )
        self.assertIn("model/tokenizer are missing", str(ctx.exception))

    def test_load_model_for_step9_from_saved_adapter_uses_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter_dir = root / "outputs/qwen2_biomed_lora_euclinic/final_adapter"
            adapter_dir.mkdir(parents=True, exist_ok=True)
            _write(adapter_dir / "adapter_config.json")
            _write(adapter_dir / "adapter_model.safetensors")
            _write(adapter_dir / "tokenizer_config.json")

            captured = {}

            def fake_loader(**kwargs):
                captured.update(kwargs)
                return "loaded-model", "loaded-tokenizer"

            model, tokenizer = load_model_for_step9(
                source="from_saved_adapter",
                project_root=root,
                adapter_relative_path="outputs/qwen2_biomed_lora_euclinic/final_adapter",
                model_name="ignored-for-adapter-mode",
                max_seq_length=1024,
                load_in_4bit=False,
                fast_model_loader=fake_loader,
            )
            self.assertEqual(model, "loaded-model")
            self.assertEqual(tokenizer, "loaded-tokenizer")
            self.assertEqual(captured["model_name"], str(adapter_dir.resolve()))
            self.assertEqual(captured["max_seq_length"], 1024)
            self.assertEqual(captured["load_in_4bit"], False)

    def test_export_gguf_calls_save_pretrained_gguf(self):
        class DummyModel:
            def __init__(self):
                self.called_with = None

            def save_pretrained_gguf(self, save_directory, tokenizer, quantization_method):
                self.called_with = {
                    "save_directory": save_directory,
                    "tokenizer": tokenizer,
                    "quantization_method": quantization_method,
                }
                return {"ok": True}

        model = DummyModel()
        tokenizer = object()

        with tempfile.TemporaryDirectory() as tmp:
            result = export_gguf(
                model=model,
                tokenizer=tokenizer,
                project_root=Path(tmp),
                save_directory="custom_gguf",
                quantization_method="q8_0",
            )
            self.assertEqual(result, {"ok": True})
            self.assertEqual(
                model.called_with["save_directory"],
                str(Path(tmp) / "outputs" / "custom_gguf"),
            )
            self.assertIs(model.called_with["tokenizer"], tokenizer)
            self.assertEqual(model.called_with["quantization_method"], "q8_0")

    def test_export_gguf_rejects_incompatible_model(self):
        with self.assertRaises(ValueError) as ctx:
            export_gguf(
                model=object(),
                tokenizer=object(),
                project_root=Path("."),
            )
        self.assertIn("does not support save_pretrained_gguf", str(ctx.exception))
