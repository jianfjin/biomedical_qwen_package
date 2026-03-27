import unittest
from pathlib import Path
from shutil import rmtree
from uuid import uuid4

from app.config import AppConfig
from app.model_runtime import is_hf_model_dir, resolve_load_mode_target
from app.schemas import ChatRequest
from app.sse import encode_sse_event


class TestScaffoldImports(unittest.TestCase):
    def test_can_import_app_config(self):
        self.assertIsNotNone(AppConfig)


class TestSSEAndSchemas(unittest.TestCase):
    def test_encode_sse_event_has_event_and_data_lines(self):
        payload = encode_sse_event("delta", {"text": "hello"})
        self.assertIn("event: delta\n", payload)
        self.assertIn("data:", payload)
        self.assertTrue(payload.endswith("\n\n"))

    def test_chat_request_rejects_blank_message(self):
        with self.assertRaises(Exception):
            ChatRequest(message="   ")


class TestRuntimePathResolution(unittest.TestCase):
    _TMP_ROOT = Path("tests/_tmp")

    @classmethod
    def setUpClass(cls):
        cls._TMP_ROOT.mkdir(parents=True, exist_ok=True)

    def test_auto_prefers_merged_when_present(self):
        target = resolve_load_mode_target(
            mode="auto",
            merged_exists=True,
            merged_path="outputs/merged/smoke",
            base_model_name="unsloth/Qwen2.5-1.5B-Instruct",
            adapter_path="outputs/smoke",
        )
        self.assertEqual(target["kind"], "merged")

    def test_auto_falls_back_to_base_adapter(self):
        target = resolve_load_mode_target(
            mode="auto",
            merged_exists=False,
            merged_path="outputs/merged/smoke",
            base_model_name="unsloth/Qwen2.5-1.5B-Instruct",
            adapter_path="outputs/smoke",
        )
        self.assertEqual(target["kind"], "base_adapter")

    def test_is_hf_model_dir_rejects_gguf_only_dir(self):
        root = self._TMP_ROOT / f"hfdir-{uuid4().hex}"
        root.mkdir(parents=True, exist_ok=False)
        try:
            (root / "Modelfile").write_text("FROM fake.gguf\n", encoding="utf-8")
            (root / "model.Q4_K_M.gguf").write_text("stub", encoding="utf-8")
            self.assertFalse(is_hf_model_dir(str(root)))
        finally:
            rmtree(root, ignore_errors=True)

    def test_is_hf_model_dir_accepts_config_with_weights(self):
        root = self._TMP_ROOT / f"hfdir-{uuid4().hex}"
        root.mkdir(parents=True, exist_ok=False)
        try:
            (root / "config.json").write_text("{}", encoding="utf-8")
            (root / "model.safetensors").write_text("stub", encoding="utf-8")
            self.assertTrue(is_hf_model_dir(str(root)))
        finally:
            rmtree(root, ignore_errors=True)
