# FastAPI Chat API Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FastAPI service that loads the trained model artifacts (default `outputs/smoke`) and serves stateful chat with SSE streaming via both `/chat` and `/v1/chat/completions`.

**Architecture:** Implement a single-process FastAPI app with clear boundaries: `ModelRuntime` for loading/generation, `SessionStore` for SQLite persistence, and thin HTTP handlers for schema validation and SSE emission. Keep runtime-heavy model logic behind interfaces so API tests can run with a fake runtime and without GPU/model weights.

**Tech Stack:** Python 3.12, FastAPI, Uvicorn, Transformers, PEFT, Torch, SQLite (stdlib), unittest, Starlette TestClient

---

## Scope and Constraints

- Follow DRY and YAGNI.
- Test-first for all non-trivial behavior.
- Frequent small commits.
- Keep server local/internal by default (localhost bind).
- References: `@test-driven-development`, `@verification-before-completion`, `@backend-patterns`.

## File Structure (Locked Before Tasks)

Create:
- `app/__init__.py`
- `app/config.py`
- `app/schemas.py`
- `app/sse.py`
- `app/session_store.py`
- `app/model_runtime.py`
- `app/server.py`
- `tests/test_session_store.py`
- `tests/test_sse_format.py`
- `tests/test_server_chat.py`
- `tests/test_server_openai_chat.py`

Modify:
- `pyproject.toml` (add server dependencies)
- `README.md` (server usage and API examples)

## Chunk 1: Project Scaffolding and Config

### Task 1: Add server dependencies and scaffold `app/` package

**Files:**
- Modify: `pyproject.toml`
- Create: `app/__init__.py`
- Create: `app/config.py`

- [ ] **Step 1: Write failing import test for new config module**

```python
# tests/test_sse_format.py
import unittest

class TestScaffoldImports(unittest.TestCase):
    def test_can_import_app_config(self):
        from app.config import AppConfig
        self.assertIsNotNone(AppConfig)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m unittest tests/test_sse_format.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'app'`.

- [ ] **Step 3: Add minimal package + config implementation**

```python
# app/config.py
from dataclasses import dataclass

@dataclass(frozen=True)
class AppConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    base_model_name: str = "unsloth/Qwen2.5-1.5B-Instruct"
    adapter_path: str = "outputs/smoke"
    merged_model_path: str = "outputs/merged/smoke"
    model_load_mode: str = "auto"
    sqlite_path: str = "outputs/chat_sessions.db"
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    max_input_chars: int = 20000
    max_session_messages: int = 64
    generation_timeout_seconds: int = 120
    max_concurrent_generations: int = 1
```

- [ ] **Step 4: Add dependencies to `pyproject.toml`**

Add:
- `fastapi`
- `uvicorn`
- `httpx` (for TestClient transport compatibility)

- [ ] **Step 5: Run test again**

Run: `python -m unittest tests/test_sse_format.py -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml app/__init__.py app/config.py tests/test_sse_format.py
git commit -m "build+feat: add fastapi scaffold and app config"
```

## Chunk 2: SQLite Session Persistence

### Task 2: Implement `SessionStore` with deterministic ordering and persistence

**Files:**
- Create: `app/session_store.py`
- Create: `tests/test_session_store.py`

- [ ] **Step 1: Write failing tests for session lifecycle**

```python
# tests/test_session_store.py
import os
import tempfile
import unittest

from app.session_store import SessionStore


class TestSessionStore(unittest.TestCase):
    def test_create_session_and_append_and_read_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "sessions.db")
            store = SessionStore(db_path=db_path, max_session_messages=10)
            session_id = store.create_session()
            store.append_message(session_id, "user", "Hello")
            store.append_message(session_id, "assistant", "Hi")

            history = store.get_messages(session_id)
            self.assertEqual([m["role"] for m in history], ["user", "assistant"])
            self.assertEqual(history[0]["content"], "Hello")

    def test_persists_across_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "sessions.db")
            store1 = SessionStore(db_path=db_path, max_session_messages=10)
            sid = store1.create_session()
            store1.append_message(sid, "user", "persist me")

            store2 = SessionStore(db_path=db_path, max_session_messages=10)
            history = store2.get_messages(sid)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["content"], "persist me")
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_session_store.py -v`
Expected: FAIL because `SessionStore` is not implemented.

- [ ] **Step 3: Implement `SessionStore` minimally**

Implementation requirements:
- Initialize schema on construction.
- `create_session()` returns UUID string.
- `append_message(session_id, role, content)` inserts with monotonic `seq` per session.
- `get_messages(session_id)` returns ordered list by `seq`.
- Enforce pruning to `max_session_messages` newest rows.
- Configure SQLite busy timeout.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -m unittest tests/test_session_store.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/session_store.py tests/test_session_store.py
git commit -m "feat: add sqlite-backed chat session store"
```

## Chunk 3: Schemas, SSE Formatting, and Runtime Core

### Task 3: Add request schemas and SSE formatter utilities

**Files:**
- Create: `app/schemas.py`
- Create: `app/sse.py`
- Modify: `tests/test_sse_format.py`

- [ ] **Step 1: Write failing tests for SSE line format and validation**

```python
# tests/test_sse_format.py
import unittest

from app.sse import encode_sse_event
from app.schemas import ChatRequest


class TestSSEAndSchemas(unittest.TestCase):
    def test_encode_sse_event_has_event_and_data_lines(self):
        payload = encode_sse_event("delta", {"text": "hello"})
        self.assertIn("event: delta\n", payload)
        self.assertIn("data:", payload)
        self.assertTrue(payload.endswith("\n\n"))

    def test_chat_request_rejects_blank_message(self):
        with self.assertRaises(Exception):
            ChatRequest(message="   ")
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_sse_format.py -v`
Expected: FAIL on missing modules/functions.

- [ ] **Step 3: Implement minimal schemas and SSE encoder**

Implementation requirements:
- `ChatRequest` with fields:
  - `session_id: str | None`
  - `message: str`
  - `system: str | None`
  - `generation` object (`max_new_tokens`, `temperature`, `top_p`)
- `encode_sse_event(event: str, data: dict) -> str` returns RFC-friendly SSE block.

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_sse_format.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/schemas.py app/sse.py tests/test_sse_format.py
git commit -m "feat: add API schemas and SSE event formatter"
```

### Task 4: Implement `ModelRuntime` load strategy and streaming interface

**Files:**
- Create: `app/model_runtime.py`
- Modify: `tests/test_sse_format.py`

- [ ] **Step 1: Write failing tests for `auto` load path resolution (pure logic)**

```python
# tests/test_sse_format.py
import unittest

from app.model_runtime import resolve_load_mode_target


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
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_sse_format.py -v`
Expected: FAIL because `resolve_load_mode_target` is missing.

- [ ] **Step 3: Implement runtime module**

Implementation requirements:
- Pure helper `resolve_load_mode_target(...)`.
- `ModelRuntime.load()`:
  - merged: `AutoModelForCausalLM.from_pretrained(merged_path)`
  - base+adapter: load base model then `PeftModel.from_pretrained(...)`
  - tokenizer loaded from chosen path when available.
- `ModelRuntime.stream_generate(messages, generation_config)` yields text deltas.
- Use `TextIteratorStreamer` + background thread for incremental tokens.
- Keep generation settings overridable per request.

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_sse_format.py -v`
Expected: PASS for pure logic tests.

- [ ] **Step 5: Commit**

```bash
git add app/model_runtime.py tests/test_sse_format.py
git commit -m "feat: add model runtime with auto load strategy and streaming"
```

## Chunk 4: FastAPI Endpoints and Stateful Streaming

### Task 5: Implement `POST /chat` and `GET /healthz`

**Files:**
- Create: `app/server.py`
- Create: `tests/test_server_chat.py`

- [ ] **Step 1: Write failing integration test for `/chat` SSE and persistence**

```python
# tests/test_server_chat.py
import unittest
from fastapi.testclient import TestClient

from app.server import create_app


class TestChatEndpoint(unittest.TestCase):
    def test_chat_streams_and_returns_session_id(self):
        app = create_app(test_mode=True)
        client = TestClient(app)

        response = client.post("/chat", json={"message": "hello"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("event: meta", response.text)
        self.assertIn("event: delta", response.text)
        self.assertIn("event: done", response.text)
```

- [ ] **Step 2: Run test to verify failure**

Run: `python -m unittest tests/test_server_chat.py -v`
Expected: FAIL until server exists.

- [ ] **Step 3: Implement `create_app()` and `/chat` handler**

Implementation requirements:
- `create_app(test_mode: bool = False)` returns FastAPI app.
- Startup loads runtime unless `test_mode`.
- `/chat` validates request, resolves/creates session, writes user message.
- Stream events in order: `meta` -> repeated `delta` -> `done`.
- Store final assistant message after stream completion.
- `/healthz` returns `{"ok": true/false, "model_loaded": bool}`.

- [ ] **Step 4: Re-run test**

Run: `python -m unittest tests/test_server_chat.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/server.py tests/test_server_chat.py
git commit -m "feat: add chat endpoint with sse streaming and health check"
```

### Task 6: Implement `POST /v1/chat/completions` (OpenAI-compatible streaming)

**Files:**
- Modify: `app/schemas.py`
- Modify: `app/server.py`
- Create: `tests/test_server_openai_chat.py`

- [ ] **Step 1: Write failing tests for OpenAI stream contract and stateful rule**

```python
# tests/test_server_openai_chat.py
import unittest
from fastapi.testclient import TestClient

from app.server import create_app


class TestOpenAICompatEndpoint(unittest.TestCase):
    def test_openai_stream_returns_chunked_events(self):
        app = create_app(test_mode=True)
        client = TestClient(app)
        payload = {
            "model": "biomed-local",
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        }
        response = client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn("event: delta", response.text)

    def test_session_conflict_rule_rejects_history_payload(self):
        app = create_app(test_mode=True)
        client = TestClient(app)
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
        response = client.post("/v1/chat/completions", json=payload)
        self.assertEqual(response.status_code, 400)
```

- [ ] **Step 2: Run tests to verify failure**

Run: `python -m unittest tests/test_server_openai_chat.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement endpoint and validation rule**

Implementation requirements:
- Parse OpenAI-style messages.
- If `session_id` present, accept exactly one new `user` message.
- Return `BAD_REQUEST` on rule violations.
- Stream OpenAI-compatible chunk payloads via SSE.
- Persist assistant response under session.

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_server_openai_chat.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/schemas.py app/server.py tests/test_server_openai_chat.py
git commit -m "feat: add openai-compatible chat completions streaming endpoint"
```

## Chunk 5: Reliability Controls and Documentation

### Task 7: Add concurrency limit, timeouts, and error mapping tests

**Files:**
- Modify: `app/server.py`
- Modify: `tests/test_server_chat.py`

- [ ] **Step 1: Write failing test for structured error event on runtime failure**

```python
# tests/test_server_chat.py
def test_chat_runtime_error_emits_error_event(self):
    app = create_app(test_mode=True, force_runtime_error=True)
    client = TestClient(app)
    response = client.post("/chat", json={"message": "trigger"})
    self.assertEqual(response.status_code, 200)
    self.assertIn("event: error", response.text)
    self.assertIn("GENERATION_FAILED", response.text)
```

- [ ] **Step 2: Run test to verify failure**

Run: `python -m unittest tests/test_server_chat.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement reliability controls**

Implementation requirements:
- Guard generation with semaphore (`max_concurrent_generations`).
- Enforce generation timeout.
- Map known exceptions to stable codes:
  - `BAD_REQUEST`
  - `MODEL_LOAD_FAILED`
  - `SESSION_NOT_FOUND`
  - `GENERATION_FAILED`
  - `STORE_ERROR`
- Emit `event: error` payload and close stream on generation failures.

- [ ] **Step 4: Re-run tests**

Run: `python -m unittest tests/test_server_chat.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add app/server.py tests/test_server_chat.py
git commit -m "feat: add generation concurrency guard and structured error mapping"
```

### Task 8: Update docs and run verification suite

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Document server usage in `README.md`**

Add:
- install/update dependencies (`uv sync`)
- run server (`uv run uvicorn app.server:app --host 127.0.0.1 --port 8000`)
- `/chat` SSE curl example
- `/v1/chat/completions` SSE curl example
- note on default adapter path `outputs/smoke`

- [ ] **Step 2: Run full unit/integration test set**

Run:
- `python -m unittest tests/test_session_store.py -v`
- `python -m unittest tests/test_sse_format.py -v`
- `python -m unittest tests/test_server_chat.py -v`
- `python -m unittest tests/test_server_openai_chat.py -v`

Expected: all PASS.

- [ ] **Step 3: Smoke-run server import path**

Run: `python -c "from app.server import app; print('ok')"`
Expected: prints `ok`.

- [ ] **Step 4: Commit final docs + verification changes**

```bash
git add README.md
git commit -m "docs: add fastapi chat server runbook and streaming examples"
```

## Final Verification Checklist (Before Merge)

- [ ] `python -m unittest tests/test_session_store.py -v`
- [ ] `python -m unittest tests/test_sse_format.py -v`
- [ ] `python -m unittest tests/test_server_chat.py -v`
- [ ] `python -m unittest tests/test_server_openai_chat.py -v`
- [ ] `python -c "from app.server import app; print('ok')"`
- [ ] Manual SSE sanity check with curl against `/chat`
- [ ] Manual SSE sanity check with curl against `/v1/chat/completions`

## Execution Notes

- Keep model-loading side effects out of tests by injecting fake runtime/session-store objects in `create_app(test_mode=True)`.
- Keep message persistence atomic: append user before generation, append assistant only on successful completion.
- Avoid introducing auth/rate-limit features in this iteration (explicit non-goals).

## Definition of Done

- FastAPI app starts locally and reports healthy state once model loads.
- `/chat` streams SSE and persists conversation by `session_id` in SQLite.
- `/v1/chat/completions` supports OpenAI-compatible streaming with the session conflict rule.
- Tests pass and README includes runnable examples.
