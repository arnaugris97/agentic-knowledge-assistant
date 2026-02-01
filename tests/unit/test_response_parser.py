import pytest

from app.agent.response_parser import ResponseParser
from app.core.exceptions import LLMResponseParseError


class TestResponseParser:
    """Test LLM response parsing and validation for resilience."""

    def test_parse_valid_json_arguments(self):
        """Parse valid JSON tool arguments."""
        parser = ResponseParser()
        result = parser.parse_tool_arguments('{"param1": "value1", "param2": 42}')
        assert result == {"param1": "value1", "param2": 42}

    def test_parse_malformed_json_raises_error(self):
        """Reject malformed JSON with clear error."""
        parser = ResponseParser()
        with pytest.raises(LLMResponseParseError) as exc_info:
            parser.parse_tool_arguments('{"invalid": json here}')
        assert "Invalid JSON" in str(exc_info.value)

    def test_parse_non_object_raises_error(self):
        """Reject non-object JSON (arrays, strings, etc)."""
        parser = ResponseParser()
        with pytest.raises(LLMResponseParseError):
            parser.parse_tool_arguments("just plain text")
        with pytest.raises(LLMResponseParseError):
            parser.parse_tool_arguments('["item1", "item2"]')

    def test_parse_json_with_extra_text(self):
        """Extract JSON from text with surrounding content."""
        parser = ResponseParser()
        result = parser.parse_tool_arguments(
            'Here is the data: {"key": "value"} and some more text'
        )
        assert result == {"key": "value"}

    def test_validate_valid_tool_call(self):
        """Accept properly structured tool calls."""
        parser = ResponseParser()
        valid_tool_call = {
            "id": "call_123",
            "type": "function",
            "function": {"name": "test_tool", "arguments": '{"param": "value"}'}
        }
        parser.validate_tool_call(valid_tool_call)

    def test_validate_malformed_tool_call(self):
        """Reject tool calls missing required fields."""
        parser = ResponseParser()

        with pytest.raises(LLMResponseParseError):
            parser.validate_tool_call({"type": "function", "function": {"name": "test"}})

        with pytest.raises(LLMResponseParseError):
            parser.validate_tool_call({
                "id": "call_123",
                "type": "function",
                "function": {"arguments": "{}"}
            })
