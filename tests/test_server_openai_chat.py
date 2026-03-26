import unittest

from fastapi.testclient import TestClient

from app.server import create_app


class TestOpenAICompatEndpoint(unittest.TestCase):
    def test_openai_stream_returns_chunked_events(self):
        app = create_app(test_mode=True)
        payload = {
            "model": "biomed-local",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        }
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json=payload)
            self.assertEqual(response.status_code, 200)
            self.assertIn("event: delta", response.text)

    def test_session_conflict_rule_rejects_history_payload(self):
        app = create_app(test_mode=True)
        payload = {
            "model": "biomed-local",
            "stream": True,
            "session_id": "abc",
            "messages": [
                {"role": "user", "content": "old"},
                {"role": "assistant", "content": "old reply"},
                {"role": "user", "content": "new"},
            ],
        }
        with TestClient(app) as client:
            response = client.post("/v1/chat/completions", json=payload)
            self.assertEqual(response.status_code, 400)
            self.assertIn("BAD_REQUEST", response.text)
