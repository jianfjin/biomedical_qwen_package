import unittest

from app.config import AppConfig
from app.model_runtime import resolve_load_mode_target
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

