from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, ConfigDict, model_validator


class Attachment(BaseModel):
    type: Literal["pdf", "img"] = Field(
        description='Attachment type. Supported values: "pdf" or "img".'
    )
    content_base64: str = Field(
        min_length=1,
        description="Base64-encoded attachment content",
    )


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        populate_by_name=True,
        extra="ignore",
    )

    session_id: Optional[str] = Field(
        default=None,
        description=(
            "Session ID for conversation continuity. "
            "If not provided, a new session will be created."
        ),
        examples=["550e8400-e29b-41d4-a716-446655440000"],
    )
    message: str = Field(
        min_length=1,
        max_length=10000,
        description="User question or message text",
        examples=["Who is the CEO of Progress Software?"],
        alias="question",
    )

    attachments: Optional[list[Attachment]] = Field(
        default=None,
        description=(
            "Optional list of attachments. "
            'Each attachment has a "type" ("pdf" or "img") and "content_base64".'
        ),
        examples=[
            [
                {"type": "pdf", "content_base64": "JVBERi0xLjQKJ..."},
                {"type": "img", "content_base64": "iVBORw0KGgoAAA..."},
            ]
        ],
    )

    @model_validator(mode="before")
    @classmethod
    def _hydrate_legacy_fields(cls, values: dict[str, Any]) -> dict[str, Any]:
        """
        Backward compatibility:
        - Accept legacy "images" list by mapping them to attachments with type=img.
        - Accept "message" as an alias for "question" (handled via alias).
        """
        if not isinstance(values, dict):
            return values

        if "attachments" not in values and "images" in values:
            legacy_images = values.get("images") or []
            values["attachments"] = [
                {"type": "img", "content_base64": img_b64} for img_b64 in legacy_images
            ]

        # If a caller uses "question" we keep it; if only "message" exists,
        # pydantic alias will move it into question automatically.
        return values


class ToolCallRecord(BaseModel):
    tool_name: str = Field(description="Name of the tool that was called")
    input_params: dict[str, Any] = Field(description="Parameters passed to the tool")
    output: Optional[dict[str, Any]] = Field(
        description="Output from the tool (null if failed)"
    )
    error: Optional[str] = Field(description="Error message if the tool failed")
    success: bool = Field(description="Whether the tool execution succeeded")
    source_id: str = Field(description="Unique identifier for citation tracking")
    source_description: str = Field(
        description="Human-readable description of the data source"
    )


class GuardrailResultSchema(BaseModel):
    passed: bool = Field(description="Whether the guardrail check passed")
    guardrail_name: str = Field(description="Name of the guardrail")
    message: Optional[str] = Field(description="Details about the validation result")
    details: dict[str, Any] = Field(
        default_factory=dict, description="Structured payload with raw data"
    )


class ChatResponse(BaseModel):
    answer: str = Field(
        description=(
            "Agent's response with inline citations in [Source: tool_name] format"
        ),
        examples=[
            "The CEO of Progress Software is Yogesh Gupta [Source: company_info], "
            "who has been in the role since October 2016 [Source: company_info]."
        ],
    )
    tool_calls: list[ToolCallRecord] = Field(
        description="List of all tool calls made to answer the query"
    )
    session_id: str = Field(description="Session ID (use this for follow-up messages)")
    detected_language: str = Field(
        description="Detected language of the user's query (ISO 639-1 code)"
    )
    guardrail_results: list[GuardrailResultSchema] = Field(
        default_factory=list, description="Results from guardrail validations"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "answer": "The CEO of Progress Software is Yogesh Gupta [Source: company_info].",
                "tool_calls": [
                    {
                        "tool_name": "company_info",
                        "input_params": {
                            "query_type": "ceo",
                            "company_name": "Progress Software",
                        },
                        "output": {
                            "ceo": {"name": "Yogesh Gupta", "since": "2016-10-01"}
                        },
                        "error": None,
                        "success": True,
                        "source_id": "abc123",
                        "source_description": "Progress Software Corporate Database - ceo",
                    }
                ],
                "session_id": "550e8400-e29b-41d4-a716-446655440000",
                "detected_language": "en",
                "guardrail_results": [
                    {
                        "passed": True,
                        "guardrail_name": "language_match",
                        "message": None,
                    }
                ],
            }
        }
    )


class ErrorResponse(BaseModel):
    error_type: str = Field(description="Type of error")
    message: str = Field(description="Error message")
    details: dict[str, Any] = Field(
        default_factory=dict, description="Additional error details"
    )
    request_id: Optional[str] = Field(
        default=None, description="Request ID if available"
    )


class HealthResponse(BaseModel):
    status: str = Field(description="Health status")
    version: str = Field(description="API version")
    timestamp: datetime = Field(description="Current server time")
