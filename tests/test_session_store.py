import unittest
from pathlib import Path
from shutil import rmtree

from app.session_store import SessionStore


class TestSessionStore(unittest.TestCase):
    def _case_dir(self, case_name: str) -> Path:
        return Path("tests/_tmp/session_store") / case_name

    def _db_path(self, case_name: str) -> str:
        base = self._case_dir(case_name)
        if base.exists():
            rmtree(base)
        base.mkdir(parents=True, exist_ok=True)
        return str(base / "sessions.db")

    def test_create_session_and_append_and_read_messages(self):
        case_name = "case_create_read"
        db_path = self._db_path(case_name)
        try:
            store = SessionStore(db_path=db_path, max_session_messages=10)
            session_id = store.create_session()
            store.append_message(session_id, "user", "Hello")
            store.append_message(session_id, "assistant", "Hi")

            history = store.get_messages(session_id)
            self.assertEqual([m["role"] for m in history], ["user", "assistant"])
            self.assertEqual(history[0]["content"], "Hello")
            store.close()
        finally:
            rmtree(self._case_dir(case_name), ignore_errors=True)

    def test_persists_across_reopen(self):
        case_name = "case_persist"
        db_path = self._db_path(case_name)
        try:
            store1 = SessionStore(db_path=db_path, max_session_messages=10)
            session_id = store1.create_session()
            store1.append_message(session_id, "user", "persist me")
            store1.close()

            store2 = SessionStore(db_path=db_path, max_session_messages=10)
            history = store2.get_messages(session_id)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["content"], "persist me")
            store2.close()
        finally:
            rmtree(self._case_dir(case_name), ignore_errors=True)

    def test_prunes_to_max_messages(self):
        case_name = "case_prune"
        db_path = self._db_path(case_name)
        try:
            store = SessionStore(db_path=db_path, max_session_messages=2)
            session_id = store.create_session()
            store.append_message(session_id, "user", "m1")
            store.append_message(session_id, "assistant", "m2")
            store.append_message(session_id, "user", "m3")

            history = store.get_messages(session_id)
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0]["content"], "m2")
            self.assertEqual(history[1]["content"], "m3")
            store.close()
        finally:
            rmtree(self._case_dir(case_name), ignore_errors=True)
