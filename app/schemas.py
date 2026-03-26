from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class GenerationConfig(BaseModel):
    max_new_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class ChatRequest(BaseModel):
    session_id: str | None = None
    message: str
    system: str | None = None
    generation: GenerationConfig = Field(default_factory=GenerationConfig)

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("message must not be blank")
        return value


class OpenAIChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str

    @field_validator("content")
    @classmethod
    def validate_content(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("content must not be blank")
        return value


class OpenAIChatCompletionsRequest(BaseModel):
    model: str
    messages: list[OpenAIChatMessage]
    stream: bool = True
    session_id: str | None = None
    max_tokens: int | None = Field(default=None, ge=1, le=4096)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("messages")
    @classmethod
    def validate_messages(cls, value: list[OpenAIChatMessage]) -> list[OpenAIChatMessage]:
        if not value:
            raise ValueError("messages must not be empty")
        return value

