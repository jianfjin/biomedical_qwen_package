import unittest
from dataclasses import replace

from fastapi.testclient import TestClient

from app.config import AppConfig
from app.server import create_app


class TestChatEndpoint(unittest.TestCase):
    def test_chat_streams_and_returns_session_id(self):
        app = create_app(test_mode=True)
        with TestClient(app) as client:
            response = client.post("/chat", json={"message": "hello"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("event: meta", response.text)
            self.assertIn("event: delta", response.text)
            self.assertIn("event: done", response.text)

    def test_chat_runtime_error_emits_error_event(self):
        app = create_app(test_mode=True, force_runtime_error=True)
        with TestClient(app) as client:
            response = client.post("/chat", json={"message": "trigger"})
            self.assertEqual(response.status_code, 200)
            self.assertIn("event: error", response.text)
            self.assertIn("GENERATION_FAILED", response.text)

    def test_chat_returns_model_load_error_details(self):
        class BrokenRuntime:
            loaded = False
            loaded_model_id = "broken"

            def load(self):
                raise RuntimeError("boom-load")

        config = replace(AppConfig(), sqlite_path=":memory:")
        app = create_app(test_mode=False, runtime=BrokenRuntime(), config=config)
        with TestClient(app) as client:
            response = client.post("/chat", json={"message": "hello"})
            self.assertEqual(response.status_code, 503)
            self.assertIn("MODEL_LOAD_FAILED", response.text)
            self.assertIn("boom-load", response.text)
