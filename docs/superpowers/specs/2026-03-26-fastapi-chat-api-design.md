# FastAPI Chat API Design

Date: 2026-03-26
Project: biomedical_qwen_package
Status: Approved design (ready for implementation planning after spec review)

## 1. Goal

Build a FastAPI service for the trained biomedical chat model that:
- loads model artifacts from local output paths (default `outputs/smoke`) with auto mode
- exposes chat endpoints for interactive conversation
- supports streaming responses via Server-Sent Events (SSE)
- stores server-side conversation sessions in SQLite (persistent across restarts)

## 2. Confirmed Decisions

- Runtime target: both local Windows and Linux/CUDA production path, with graceful fallback behavior.
- Default load mode: `auto`.
- Endpoint surface: both a custom `/chat` endpoint and OpenAI-compatible `/v1/chat/completions`.
- Streaming format: SSE (`text/event-stream`) as primary response channel.
- Exposure mode: local/internal only by default (bind localhost, no auth initially).
- Conversation mode: server-managed sessions.
- Session durability: persisted in SQLite (not in-memory-only).

## 3. Approaches Considered

### 3.1 Single FastAPI Process (Chosen)

One process handles API + model runtime + SQLite session storage.

Pros:
- Fastest path to working service
- Lowest complexity and lowest latency
- Fits current repo stage and local model artifact workflow

Cons:
- Limited horizontal scale in first version

### 3.2 API + Inference Worker Split

FastAPI process delegates generation to a worker process/thread.

Pros:
- Better internal separation for future scale

Cons:
- Added complexity without immediate need

### 3.3 API Gateway Over External Inference Service

FastAPI translates requests to separate model-serving stack.

Pros:
- Best long-term scalability

Cons:
- Highest setup and operational overhead now

Recommendation: 3.1 now, with boundaries that allow migration toward 3.2 later.

## 4. Architecture

Proposed modules:
- `app/server.py`: FastAPI app, startup/lifespan wiring, endpoint handlers.
- `app/model_runtime.py`: model load and generation streaming adapter.
- `app/session_store.py`: SQLite persistence for sessions and messages.
- `app/schemas.py`: Pydantic request/response models.
- `app/config.py`: runtime configuration and defaults.

Endpoints:
1. `POST /chat` (custom API, SSE stream)
2. `POST /v1/chat/completions` (OpenAI-compatible API, SSE when `stream=true`)
3. `GET /healthz` (liveness/readiness)

Model load strategy (`auto`):
1. If merged model path exists, load merged model.
2. Else load base model + LoRA adapter (default adapter path `outputs/smoke`).

## 5. API Contract

### 5.1 `POST /chat`

Request body:
```json
{
  "session_id": "optional-string",
  "message": "latest user message",
  "system": "optional system prompt override",
  "generation": {
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.9
  }
}
```

Behavior:
1. Create session if `session_id` absent.
2. Persist user message.
3. Stream assistant output as SSE.
4. Persist final assistant message after generation completion.

### 5.2 `POST /v1/chat/completions`

Supports OpenAI-style request shape including `messages` and `stream`.

Extensions:
- optional `session_id` to bind to persisted server-side conversation

Behavior:
- when `stream=true`, emit OpenAI-compatible chunk stream over SSE
- when `session_id` is provided, server-side history is read/written via SQLite
- conflict rule for stateful mode:
  - if `session_id` is present, request `messages` must include exactly one new `user` message
  - prior turns are loaded from SQLite, not from request body
  - if this rule is violated, return `BAD_REQUEST`

### 5.3 SSE Event Types

- `event: meta` (once): `session_id`, `request_id`, `model`
- `event: delta` (many): partial text/token chunks
- `event: done` (once): finish reason and generation stats
- `event: error` (on failure): structured error payload

## 6. Components and Responsibilities

### 6.1 `ModelRuntime`

- Load tokenizer/model at startup.
- Resolve `auto` mode.
- Build prompt from session history.
- Perform streamed generation and yield deltas.

### 6.2 `SessionStore` (SQLite)

Tables:
- `sessions(id, created_at, updated_at)`
- `messages(id, session_id, seq, role, content, created_at)`

Methods:
- create session
- append message
- fetch ordered session history
- prune old messages if limit exceeded

### 6.3 API Layer

- Validate request schema.
- Resolve or create `session_id`.
- Call runtime streaming generator.
- Persist final assistant output.
- Map exceptions to stable error codes.

## 7. Data Flow

Per request:
1. Receive request and validate.
2. Resolve/create session.
3. Store user message.
4. Load full ordered history from SQLite.
5. Generate response stream.
6. Emit SSE deltas.
7. Store final assistant response.
8. Emit done event and close stream.

## 8. Error Handling

Stable error codes:
- `BAD_REQUEST`
- `MODEL_LOAD_FAILED`
- `SESSION_NOT_FOUND`
- `GENERATION_FAILED`
- `STORE_ERROR`

Rules:
- non-stream setup failures return JSON error with HTTP status.
- stream-time failures emit `event: error` then close stream.
- `GET /healthz` reports degraded state when model load failed.

## 9. Operational Limits and Defaults

- max input characters/tokens per request (configurable)
- max messages retained per session (configurable)
- SQLite busy timeout + short retry for lock contention
- generation timeout to prevent hung streams
- localhost bind by default for internal use
- single-process default concurrency limit for generation (configurable semaphore)

## 10. Testing Strategy

Unit tests:
- request schema validation
- session store create/append/read ordering
- SSE event serialization and shape
- request mapping for both endpoints

Integration tests:
- create session and chat end-to-end with streamed response
- verify assistant message persisted after stream completion
- OpenAI-compatible streaming happy path

Failure-path tests:
- invalid request payload
- missing model artifacts / load failure
- interrupted stream handling and cleanup

## 11. Non-Goals (First Iteration)

- multi-worker distributed serving
- external auth/rate limiting
- vector retrieval / RAG integration
- advanced session management UX APIs

## 12. Implementation Readiness

Design is approved by user and ready for implementation planning.
Next step: produce a detailed implementation plan (writing-plans flow) after spec review pass and user confirmation on this written spec.
