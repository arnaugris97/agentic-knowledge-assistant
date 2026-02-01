import pytest

from app.guardrails.base import GuardrailPipeline
from app.guardrails.citation_validator import CitationValidatorGuardrail
from app.guardrails.language_match import LanguageMatchGuardrail


class TestGuardrailPipeline:
    """Test that multiple guardrails work together."""

    @pytest.mark.asyncio
    async def test_pipeline_runs_all_guardrails(self):
        """Test that pipeline executes all guardrails in sequence."""
        pipeline = GuardrailPipeline()
        pipeline.add(LanguageMatchGuardrail())
        pipeline.add(CitationValidatorGuardrail())

        results = await pipeline.validate(
            query="Who is the CEO?",
            response="The CEO is Yogesh Gupta [Source: company_info].",
            context={"tool_calls": [{"tool_name": "company_info", "success": True}]},
        )

        assert len(results) == 2
        assert results[0].guardrail_name == "language_match"
        assert results[1].guardrail_name == "citation_validator"
        assert all(r.passed for r in results)

    @pytest.mark.asyncio
    async def test_pipeline_detects_citation_failure(self):
        """Test that pipeline catches missing citations."""
        pipeline = GuardrailPipeline()
        pipeline.add(CitationValidatorGuardrail())

        results = await pipeline.validate(
            query="Who is the CEO?",
            response="The CEO is Yogesh Gupta.",
            context={"tool_calls": [{"tool_name": "company_info", "success": True}]},
        )

        assert len(results) == 1
        assert results[0].passed is False

    @pytest.mark.asyncio
    async def test_pipeline_detects_language_mismatch(self):
        """Test that pipeline catches language mismatches."""
        pipeline = GuardrailPipeline()
        pipeline.add(LanguageMatchGuardrail())

        results = await pipeline.validate(
            query="¿Cuáles son los valores principales de la empresa?",
            response="The company values are Customer Success and Innovation.",
        )

        assert len(results) == 1
        assert results[0].passed is False
