import json
from typing import Any, Optional

from app.core.exceptions import LLMResponseParseError


class ResponseParser:
    """Minimal, deterministic parser for tool-call JSON."""

    def parse_tool_arguments(self, text: str) -> dict[str, Any]:
        json_str = self._first_json_object(text)
        if json_str is None:
            raise LLMResponseParseError(
                "Expected a JSON object in LLM response",
                raw_response=text,
                expected_format="JSON object",
            )
        try:
            data = json.loads(json_str)
        except json.JSONDecodeError as exc:
            raise LLMResponseParseError(
                "Invalid JSON in tool arguments",
                raw_response=text,
                expected_format="JSON object",
            ) from exc
        if not isinstance(data, dict):
            raise LLMResponseParseError(
                "Tool arguments must be a JSON object",
                raw_response=text,
                expected_format="JSON object",
            )
        return data

    def validate_tool_call(self, tool_call: dict[str, Any]) -> None:
        function = tool_call.get("function") if isinstance(tool_call, dict) else None
        has_required = isinstance(tool_call, dict) and all(
            field in tool_call for field in ("id", "type", "function")
        )
        args = function.get("arguments") if isinstance(function, dict) else None
        valid_args = args is None or isinstance(args, str)
        if not (
            has_required
            and isinstance(function, dict)
            and "name" in function
            and valid_args
        ):
            raise LLMResponseParseError(
                "Invalid tool call structure",
                raw_response=str(tool_call),
                expected_format="tool call object",
            )

    @staticmethod
    def _first_json_object(text: str) -> Optional[str]:
        start = text.find("{")
        if start == -1:
            return None
        depth = 0
        in_string = False
        escape = False

        for i, ch in enumerate(text[start:], start=start):
            if escape:
                escape = False
                continue
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue

            depth += 1 if ch == "{" else -1 if ch == "}" else 0
            if depth == 0 and ch == "}":
                return text[start : i + 1]
        return None
