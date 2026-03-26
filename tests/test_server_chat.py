import unittest

from fastapi.testclient import TestClient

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
