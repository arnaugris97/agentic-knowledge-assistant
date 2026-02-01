from __future__ import annotations

from typing import Any, Optional


class AssistantError(Exception):
    """Base exception for all app-related errors."""

    def __init__(
        self,
        message: str,
        *,
        details: Optional[dict[str, Any]] = None,
        cause: Optional[Exception] = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}
        self.cause = cause

    def __str__(self) -> str:
        base = self.message
        if self.details:
            base += f" | Details: {self.details}"
        if self.cause:
            base += f" | Caused by: {self.cause}"
        return base


class LLMError(AssistantError):
    def __init__(
        self,
        message: str,
        *,
        model: Optional[str] = None,
        status_code: Optional[int] = None,
        raw_response: Optional[str] = None,
        cause: Optional[Exception] = None,
    ) -> None:
        details = {}
        if model:
            details["model"] = model
        if status_code:
            details["status_code"] = status_code
        if raw_response:
            details["raw_response"] = raw_response[:500]

        super().__init__(message, details=details, cause=cause)
        self.model = model
        self.status_code = status_code
        self.raw_response = raw_response


class LLMResponseParseError(LLMError):
    def __init__(
        self,
        message: str,
        *,
        raw_response: Optional[str] = None,
        expected_format: Optional[str] = None,
    ) -> None:
        details = {}
        if expected_format:
            details["expected_format"] = expected_format

        super().__init__(message, raw_response=raw_response)
        self.details.update(details)
        self.expected_format = expected_format


class ToolExecutionError(AssistantError):
    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        input_params: Optional[dict[str, Any]] = None,
        cause: Optional[Exception] = None,
    ) -> None:
        details = {"tool_name": tool_name}
        if input_params:
            details["input_params"] = input_params

        super().__init__(message, details=details, cause=cause)
        self.tool_name = tool_name
        self.input_params = input_params


class ToolNotFoundError(ToolExecutionError):
    def __init__(self, tool_name: str) -> None:
        super().__init__(
            f"Tool '{tool_name}' not found in registry",
            tool_name=tool_name,
        )


class ToolValidationError(ToolExecutionError):
    def __init__(
        self,
        message: str,
        *,
        tool_name: str,
        validation_errors: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        super().__init__(message, tool_name=tool_name)
        self.validation_errors = validation_errors or []
        if validation_errors:
            self.details["validation_errors"] = validation_errors
