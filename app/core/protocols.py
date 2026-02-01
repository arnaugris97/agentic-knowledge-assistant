"""
Protocols define interfaces that enable dependency injection and testability.
All core components are defined as Protocols following the Dependency Inversion Principle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional, Protocol, Union, runtime_checkable
from uuid import uuid4


# =============================================================================
# Message Types
# =============================================================================


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass
class Message:
    role: MessageRole
    content: Union[str, list[dict[str, Any]]]
    name: Optional[str] = None
    tool_call_id: Optional[str] = None
    tool_calls: Optional[list[dict[str, Any]]] = None
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_openai_format(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": self.role.value, "content": self.content}

        if self.name:
            msg["name"] = self.name
        if self.tool_call_id:
            msg["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            msg["tool_calls"] = self.tool_calls

        return msg


# =============================================================================
# Tool Types
# =============================================================================


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class ToolResult:
    success: bool
    data: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    source_name: str = ""
    source_description: str = ""
    source_id: str = field(default_factory=lambda: str(uuid4())[:8])
    execution_time_ms: float = 0.0
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "data": self.data,
            "error": self.error,
            "source_name": self.source_name,
            "source_description": self.source_description,
            "source_id": self.source_id,
            "execution_time_ms": self.execution_time_ms,
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass
class ToolExecutionRecord:
    """
    Lightweight record used in API responses to describe a tool call.

    Mirrors the structure expected by ToolCallRecord (pydantic schema) without
    forcing the orchestrator to depend on the API layer.
    """

    tool_name: str
    input_params: dict[str, Any]
    output: Optional[dict[str, Any]]
    error: Optional[str]
    success: bool
    source_id: Optional[str] = None
    source_description: Optional[str] = None


# =============================================================================
# LLM Types
# =============================================================================


@dataclass
class LLMResponse:
    content: Optional[str]
    tool_calls: Optional[list[dict[str, Any]]] = None
    finish_reason: str = "stop"
    model: str = ""
    usage: Optional[dict[str, int]] = (
        None  # prompt_tokens, completion_tokens, total_tokens
    )

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)


# =============================================================================
# Guardrail Types
# =============================================================================


@dataclass
class GuardrailResult:
    passed: bool
    guardrail_name: str
    message: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)