from __future__ import annotations

import logging
import re
from typing import Any, Optional

from app.core.protocols import GuardrailResult
from app.guardrails.base import BaseGuardrail

logger = logging.getLogger(__name__)


class CitationValidatorGuardrail(BaseGuardrail):
    """
    Guardrail that validates citations in the response.

    Checks that:
    1. Responses that used tools have citations
    2. Citations reference actual tools that were called
    3. Citation format is correct: [Source: tool_name]
    """

    # Regex pattern for citations
    CITATION_PATTERN = re.compile(r"\[Source:\s*([^\]]+)\]", re.IGNORECASE)

    @property
    def name(self) -> str:
        return "citation_validator"

    def extract_citations(self, text: str) -> list[str]:
        matches = self.CITATION_PATTERN.findall(text)
        # Normalize and deduplicate citations
        return list(set(match.strip().lower() for match in matches))

    def _get_tools_used(self, context: Optional[dict[str, Any]]) -> list[str]:
        if not context:
            return []

        tool_calls = context.get("tool_calls", [])
        tools: list[str] = []

        for tc in tool_calls:
            tool_name = (
                tc.get("tool_name")
                if isinstance(tc, dict)
                else getattr(tc, "tool_name", None)
            )
            success = (
                tc.get("success")
                if isinstance(tc, dict)
                else getattr(tc, "success", False)
            )

            if success and tool_name:
                tools.append(tool_name.lower())

        # Deduplicate while preserving normalized tool names
        return list(set(tools))

    async def validate(
        self,
        query: str,
        response: str,
        context: Optional[dict[str, Any]] = None,
    ) -> GuardrailResult:
        citations = self.extract_citations(response)
        tools_used = self._get_tools_used(context)

        details: dict[str, Any] = {
            "citations_found": citations,
            "tools_called": tools_used,
            "citation_count": len(citations),
        }

        if not tools_used:
            return GuardrailResult(
                passed=True,
                guardrail_name=self.name,
                message="No tools used - citations not required",
                details=details,
            )

        if not citations:
            missing_citations = tools_used
            details["missing_citations"] = missing_citations

            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                message=(
                    f"Missing citations for tools: {', '.join(missing_citations)}. "
                    f"Expected [Source: tool_name] format."
                ),
                details=details,
            )

        citations_normalized = set(
            c.replace("_", "").replace("-", "") for c in citations
        )
        tools_normalized = {t.replace("_", "").replace("-", ""): t for t in tools_used}

        # Find citations that don't match any tool
        invalid_citations = []
        for citation in citations:
            citation_norm = citation.replace("_", "").replace("-", "")
            if citation_norm not in tools_normalized:
                invalid_citations.append(citation)

        # Find tools without citations
        missing_citations = []
        for tool_norm, tool_original in tools_normalized.items():
            if tool_norm not in citations_normalized:
                missing_citations.append(tool_original)

        details["invalid_citations"] = invalid_citations
        details["missing_citations"] = missing_citations

        tools_cited = len(tools_used) - len(missing_citations)
        coverage = tools_cited / len(tools_used) if tools_used else 1.0
        details["citation_coverage"] = coverage

        if invalid_citations:
            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                message=f"Invalid citations found: {', '.join(invalid_citations)}",
                details=details,
            )

        if missing_citations:
            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                message=f"Missing citations for tools: {', '.join(missing_citations)}",
                details=details,
            )

        return GuardrailResult(
            passed=True,
            guardrail_name=self.name,
            message=f"All {len(tools_used)} tools properly cited",
            details=details,
        )
