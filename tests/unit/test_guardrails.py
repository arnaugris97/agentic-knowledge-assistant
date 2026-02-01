import pytest

from app.guardrails.language_match import LanguageMatchGuardrail
from app.guardrails.citation_validator import CitationValidatorGuardrail


class TestLanguageMatchGuardrail:
    """Test language consistency validation (required for Spanish test scenario)."""

    @pytest.mark.asyncio
    async def test_matching_languages_pass(self):
        """Pass when query and response languages match."""
        guardrail = LanguageMatchGuardrail()
        query = "Who is the CEO of Progress Software?"
        response = "The CEO of Progress Software is Yogesh Gupta [Source: company_info]."

        result = await guardrail.validate(query, response)

        assert result.passed is True
        assert result.guardrail_name == "language_match"

    @pytest.mark.asyncio
    async def test_mismatched_languages_fail(self):
        """Fail when response language doesn't match query (e.g., Spanish query, English response)."""
        guardrail = LanguageMatchGuardrail()
        query = "¿Cuáles son los valores de la empresa?"
        response = "The company values are Customer Success and Innovation."

        result = await guardrail.validate(query, response)

        assert result.passed is False
        assert "es" in result.details.get("query_language", "")
        assert "en" in result.details.get("response_language", "")


class TestCitationValidatorGuardrail:
    """Test citation validation for content traceability."""

    @pytest.mark.asyncio
    async def test_tools_used_with_citations_pass(self):
        """Pass when tools are used and properly cited."""
        guardrail = CitationValidatorGuardrail()

        result = await guardrail.validate(
            query="Who is the CEO?",
            response="The CEO is Yogesh Gupta [Source: company_info].",
            context={"tool_calls": [{"tool_name": "company_info", "success": True}]},
        )

        assert result.passed is True

    @pytest.mark.asyncio
    async def test_tools_used_without_citations_fail(self):
        """Fail when tools are used but citations are missing."""
        guardrail = CitationValidatorGuardrail()

        result = await guardrail.validate(
            query="Who is the CEO?",
            response="The CEO is Yogesh Gupta.",
            context={"tool_calls": [{"tool_name": "company_info", "success": True}]},
        )

        assert result.passed is False
        assert "missing" in result.message.lower()

    @pytest.mark.asyncio
    async def test_no_tools_used_no_citations_required(self):
        """Pass when no tools are used (citations not required)."""
        guardrail = CitationValidatorGuardrail()

        result = await guardrail.validate(
            query="Hello",
            response="Hi there! How can I help you?",
            context={"tool_calls": []},
        )

        assert result.passed is True


class TestCitationFormatVariations:
    """Test citation validator handles various formats and edge cases."""

    @pytest.mark.asyncio
    async def test_accepts_lowercase_source(self):
        """Accept lowercase 'source' in citations."""
        guardrail = CitationValidatorGuardrail()

        result = await guardrail.validate(
            query="What is the weather?",
            response="Tomorrow will be sunny [source: weather_forecast].",
            context={"tool_calls": [{"tool_name": "weather_forecast", "success": True}]},
        )

        assert result.passed is True

    @pytest.mark.asyncio
    async def test_validates_multiple_citations(self):
        """Validate all tools are cited when multiple tools are used."""
        guardrail = CitationValidatorGuardrail()

        result = await guardrail.validate(
            query="Tell me about the company and weather",
            response=(
                "The CEO is Yogesh Gupta [Source: company_info]. "
                "Tomorrow will be sunny [Source: weather_forecast]."
            ),
            context={
                "tool_calls": [
                    {"tool_name": "company_info", "success": True},
                    {"tool_name": "weather_forecast", "success": True},
                ]
            },
        )

        assert result.passed is True

    @pytest.mark.asyncio
    async def test_fails_with_partial_citations(self):
        """Fail when some tools are used but not cited."""
        guardrail = CitationValidatorGuardrail()

        result = await guardrail.validate(
            query="Tell me about the company and weather",
            response="The CEO is Yogesh Gupta [Source: company_info]. Tomorrow will be sunny.",
            context={
                "tool_calls": [
                    {"tool_name": "company_info", "success": True},
                    {"tool_name": "weather_forecast", "success": True},
                ]
            },
        )

        assert result.passed is False

    @pytest.mark.asyncio
    async def test_only_validates_successful_tools(self):
        """Don't require citations for failed tool calls."""
        guardrail = CitationValidatorGuardrail()

        result = await guardrail.validate(
            query="Who is the CEO?",
            response="I couldn't retrieve that information.",
            context={"tool_calls": [{"tool_name": "company_info", "success": False}]},
        )

        assert result.passed is True
