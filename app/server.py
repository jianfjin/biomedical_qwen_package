from __future__ import annotations

import atexit
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Any, Iterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import AppConfig, load_config
from app.model_runtime import ModelRuntime
from app.schemas import ChatRequest, OpenAIChatCompletionsRequest
from app.session_store import SessionNotFoundError, SessionStore, SessionStoreError
from app.sse import encode_sse_event


class FakeRuntime:
    def __init__(self, force_error: bool = False) -> None:
        self.loaded = True
        self.loaded_model_id = "fake-model"
        self._force_error = force_error

    def load(self) -> None:
        self.loaded = True

    def stream_generate(
        self,
        messages: list[dict[str, str]],
        generation_config: dict[str, Any],
    ) -> Iterator[str]:
        if self._force_error:
            raise RuntimeError("forced runtime error")

        text = f"Echo: {messages[-1]['content']}"
        for token in text.split(" "):
            if token:
                yield token + " "


def _json_error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message}},
    )


def _model_load_failed_response(app: FastAPI) -> JSONResponse:
    message = "Model is not loaded."
    detail = getattr(app.state, "model_load_error", None)
    if detail:
        message = f"{message} {detail}"
    return _json_error(503, "MODEL_LOAD_FAILED", message)


def _coerce_generation_config(payload: ChatRequest, config: AppConfig) -> dict[str, Any]:
    generation = payload.generation.model_dump()
    return {
        "max_new_tokens": generation.get("max_new_tokens", config.max_new_tokens),
        "temperature": generation.get("temperature", config.temperature),
        "top_p": generation.get("top_p", config.top_p),
    }


def create_app(
    *,
    config: AppConfig | None = None,
    test_mode: bool = False,
    runtime: Any | None = None,
    session_store: SessionStore | None = None,
    force_runtime_error: bool = False,
) -> FastAPI:
    resolved_config = config or load_config()
    if test_mode and resolved_config.sqlite_path != ":memory:":
        resolved_config = replace(resolved_config, sqlite_path=":memory:")

    store = session_store or SessionStore(
        db_path=resolved_config.sqlite_path,
        max_session_messages=resolved_config.max_session_messages,
    )
    active_runtime = runtime
    if active_runtime is None:
        if test_mode:
            active_runtime = FakeRuntime(force_error=force_runtime_error)
        else:
            active_runtime = ModelRuntime(
                base_model_name=resolved_config.base_model_name,
                adapter_path=resolved_config.adapter_path,
                merged_model_path=resolved_config.merged_model_path,
                load_mode=resolved_config.model_load_mode,
            )

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if not test_mode:
            try:
                app_instance.state.runtime.load()
                app_instance.state.model_loaded = True
                app_instance.state.runtime_model_name = getattr(
                    app_instance.state.runtime,
                    "loaded_model_id",
                    "unknown-model",
                )
            except Exception as exc:  # pragma: no cover - hardware/runtime specific
                app_instance.state.model_loaded = False
                app_instance.state.model_load_error = str(exc)
        try:
            yield
        finally:
            try:
                app_instance.state.store.close()
            except Exception:
                pass

    app = FastAPI(title="Biomedical Qwen Chat API", lifespan=lifespan)
    app.state.config = resolved_config
    app.state.store = store
    app.state.runtime = active_runtime
    app.state.model_loaded = bool(getattr(active_runtime, "loaded", False))
    app.state.model_load_error = None
    app.state.runtime_model_name = getattr(active_runtime, "loaded_model_id", "unloaded")
    app.state.generation_gate = threading.Semaphore(max(1, resolved_config.max_concurrent_generations))

    @app.get("/healthz")
    def healthz() -> dict[str, Any]:
        return {
            "ok": bool(app.state.model_loaded),
            "model_loaded": bool(app.state.model_loaded),
            "model": app.state.runtime_model_name,
            "error": app.state.model_load_error,
        }

    @app.post("/chat")
    def chat(payload: ChatRequest):
        if len(payload.message) > app.state.config.max_input_chars:
            return _json_error(400, "BAD_REQUEST", "Input exceeds max_input_chars.")
        if not app.state.model_loaded:
            return _model_load_failed_response(app)

        if payload.session_id:
            if not app.state.store.session_exists(payload.session_id):
                return _json_error(404, "SESSION_NOT_FOUND", "Session does not exist.")
            session_id = payload.session_id
        else:
            session_id = app.state.store.create_session()

        try:
            app.state.store.append_message(session_id, "user", payload.message)
            stored_history = app.state.store.get_messages(session_id)
        except SessionStoreError as exc:
            return _json_error(500, "STORE_ERROR", str(exc))

        messages: list[dict[str, str]] = []
        if payload.system:
            messages.append({"role": "system", "content": payload.system})
        messages.extend({"role": item["role"], "content": item["content"]} for item in stored_history)

        generation = _coerce_generation_config(payload, app.state.config)
        request_id = str(uuid.uuid4())
        assistant_chunks: list[str] = []

        def event_stream() -> Iterator[str]:
            gate = app.state.generation_gate
            acquired = gate.acquire(timeout=5)
            if not acquired:
                yield encode_sse_event(
                    "error",
                    {"code": "GENERATION_FAILED", "message": "Server is busy, try again shortly."},
                )
                return

            started = time.monotonic()
            stream_failed = False
            try:
                yield encode_sse_event(
                    "meta",
                    {
                        "session_id": session_id,
                        "request_id": request_id,
                        "model": app.state.runtime_model_name,
                    },
                )

                for delta in app.state.runtime.stream_generate(messages, generation):
                    if (time.monotonic() - started) > app.state.config.generation_timeout_seconds:
                        stream_failed = True
                        yield encode_sse_event(
                            "error",
                            {"code": "GENERATION_FAILED", "message": "Generation timed out."},
                        )
                        break
                    if not delta:
                        continue
                    assistant_chunks.append(delta)
                    yield encode_sse_event("delta", {"text": delta})

                if not stream_failed:
                    assistant_text = "".join(assistant_chunks).strip()
                    if assistant_text:
                        try:
                            app.state.store.append_message(session_id, "assistant", assistant_text)
                        except SessionStoreError:
                            yield encode_sse_event(
                                "error",
                                {"code": "STORE_ERROR", "message": "Failed to persist assistant response."},
                            )
                            return
                    yield encode_sse_event("done", {"request_id": request_id, "finish_reason": "stop"})
            except Exception as exc:
                yield encode_sse_event("error", {"code": "GENERATION_FAILED", "message": str(exc)})
            finally:
                gate.release()

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/v1/chat/completions")
    def chat_completions(payload: OpenAIChatCompletionsRequest):
        if not payload.stream:
            return _json_error(400, "BAD_REQUEST", "Only stream=true is supported in this iteration.")
        if not app.state.model_loaded:
            return _model_load_failed_response(app)

        persistent_session_id: str | None = None
        if payload.session_id is not None:
            is_valid_stateful_shape = (
                len(payload.messages) == 1 and payload.messages[0].role == "user"
            )
            if not is_valid_stateful_shape:
                return _json_error(
                    400,
                    "BAD_REQUEST",
                    "When session_id is provided, messages must contain exactly one new user message.",
                )

            if not app.state.store.session_exists(payload.session_id):
                return _json_error(404, "SESSION_NOT_FOUND", "Session does not exist.")

            persistent_session_id = payload.session_id
            user_text = payload.messages[0].content
            if len(user_text) > app.state.config.max_input_chars:
                return _json_error(400, "BAD_REQUEST", "Input exceeds max_input_chars.")
            try:
                app.state.store.append_message(persistent_session_id, "user", user_text)
                stored_history = app.state.store.get_messages(persistent_session_id)
            except SessionStoreError as exc:
                return _json_error(500, "STORE_ERROR", str(exc))
            message_history = [
                {"role": item["role"], "content": item["content"]}
                for item in stored_history
            ]
        else:
            message_history = [message.model_dump() for message in payload.messages]

        generation = {
            "max_new_tokens": payload.max_tokens or app.state.config.max_new_tokens,
            "temperature": payload.temperature
            if payload.temperature is not None
            else app.state.config.temperature,
            "top_p": payload.top_p if payload.top_p is not None else app.state.config.top_p,
        }
        request_id = str(uuid.uuid4())
        assistant_chunks: list[str] = []

        def openai_stream() -> Iterator[str]:
            gate = app.state.generation_gate
            acquired = gate.acquire(timeout=5)
            if not acquired:
                yield encode_sse_event(
                    "error",
                    {"code": "GENERATION_FAILED", "message": "Server is busy, try again shortly."},
                )
                return

            started = time.monotonic()
            stream_failed = False
            try:
                yield encode_sse_event(
                    "meta",
                    {
                        "session_id": persistent_session_id,
                        "request_id": request_id,
                        "model": payload.model,
                    },
                )
                for delta in app.state.runtime.stream_generate(message_history, generation):
                    if (time.monotonic() - started) > app.state.config.generation_timeout_seconds:
                        stream_failed = True
                        yield encode_sse_event(
                            "error",
                            {"code": "GENERATION_FAILED", "message": "Generation timed out."},
                        )
                        break
                    if not delta:
                        continue
                    assistant_chunks.append(delta)
                    yield encode_sse_event(
                        "delta",
                        {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "model": payload.model,
                            "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                        },
                    )

                if not stream_failed:
                    assistant_text = "".join(assistant_chunks).strip()
                    if persistent_session_id and assistant_text:
                        try:
                            app.state.store.append_message(
                                persistent_session_id,
                                "assistant",
                                assistant_text,
                            )
                        except SessionStoreError:
                            yield encode_sse_event(
                                "error",
                                {"code": "STORE_ERROR", "message": "Failed to persist assistant response."},
                            )
                            return
                    yield encode_sse_event(
                        "done",
                        {
                            "id": request_id,
                            "object": "chat.completion.chunk",
                            "model": payload.model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        },
                    )
            except Exception as exc:
                yield encode_sse_event("error", {"code": "GENERATION_FAILED", "message": str(exc)})
            finally:
                gate.release()

        return StreamingResponse(openai_stream(), media_type="text/event-stream")

    return app


app = create_app()
atexit.register(lambda: getattr(app.state, "store", None) and app.state.store.close())
