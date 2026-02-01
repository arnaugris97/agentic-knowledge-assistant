from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Optional

# Protocols
from app.core.protocols import GuardrailResult

logger = logging.getLogger(__name__)


class BaseGuardrail(ABC):
    """
    Abstract base class for guardrails.

    Guardrails validate agent responses against specific rules.
    """

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    async def validate(
        self,
        query: str,
        response: str,
        context: Optional[dict[str, Any]] = None,
    ) -> GuardrailResult:
        """
        Validate the response against guardrail rules.

        Args:
            query: Original user query
            response: Agent's response to validate
            context: Optional context (tool calls, session info, etc.)

        Returns:
            GuardrailResult indicating pass/fail and details
        """
        ...


class GuardrailPipeline:
    """
    Pipeline for running multiple guardrails.

    Executes guardrails in order and collects results.
    Can be configured to stop on first failure or run all.
    """

    def __init__(
        self,
        guardrails: Optional[list[BaseGuardrail]] = None,
        stop_on_failure: bool = False,
    ) -> None:
        self._guardrails = guardrails or []
        self._stop_on_failure = stop_on_failure

    def add(self, guardrail: BaseGuardrail) -> "GuardrailPipeline":
        self._guardrails.append(guardrail)
        return self

    async def validate(
        self,
        query: str,
        response: str,
        context: Optional[dict[str, Any]] = None,
    ) -> list[GuardrailResult]:
        results: list[GuardrailResult] = []

        for guardrail in self._guardrails:
            try:
                result = await guardrail.validate(query, response, context)
                results.append(result)

                if not result.passed:
                    logger.warning(
                        f"Guardrail '{guardrail.name}' failed: {result.message}"
                    )
                    if self._stop_on_failure:
                        break
                else:
                    logger.debug(f"Guardrail '{guardrail.name}' passed")

            except Exception as e:
                logger.error(f"Error in guardrail '{guardrail.name}': {e}")
                results.append(
                    GuardrailResult(
                        passed=False,
                        guardrail_name=guardrail.name,
                        message=f"Guardrail error: {str(e)}",
                    )
                )
                if self._stop_on_failure:
                    break

        return results

    @property
    def guardrail_names(self) -> list[str]:
        return [g.name for g in self._guardrails]

    def __len__(self) -> int:
        return len(self._guardrails)


def create_default_guardrails() -> GuardrailPipeline:
    from app.guardrails.citation_validator import CitationValidatorGuardrail
    from app.guardrails.language_match import LanguageMatchGuardrail

    pipeline = GuardrailPipeline()
    pipeline.add(LanguageMatchGuardrail())
    pipeline.add(CitationValidatorGuardrail())

    return pipeline
