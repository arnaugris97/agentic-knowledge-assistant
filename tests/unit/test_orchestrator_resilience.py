import asyncio

import pytest
from unittest.mock import AsyncMock

from app.agent.orchestrator import AgentOrchestrator
from app.core.exceptions import ToolExecutionError, LLMError
from tests.conftest import create_llm_response
from app.guardrails.base import GuardrailPipeline
from app.guardrails.citation_validator import CitationValidatorGuardrail


class TestOrchestratorResilience:

    @pytest.mark.asyncio
    async def test_tool_execution_error_does_not_crash(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):

        guardrails = GuardrailPipeline()
        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        original_execute = tool_registry.execute

        async def failing_execute(tool_name: str, **kwargs):
            raise ToolExecutionError("Simulated tool failure", tool_name=tool_name)

        tool_registry.execute = failing_execute

        tool_call_response = create_llm_response(
            content=None,
            tool_calls=[
                {
                    "id": "call_fail",
                    "type": "function",
                    "function": {
                        "name": "company_info",
                        "arguments": '{"query_type": "ceo", "company_name": "Progress Software"}',
                    },
                }
            ],
        )
        final_response = create_llm_response(
            content="I couldn't retrieve that information.",
        )

        mock_llm_client.complete = AsyncMock(
            side_effect=[tool_call_response, final_response]
        )

        try:
            response = await orchestrator.process_message(
                session_id="test-session",
                user_message="Test query",
            )
            assert response.answer == "I couldn't retrieve that information."
            assert len(response.tool_calls) == 1
            assert response.tool_calls[0].success is False
            assert "Simulated tool failure" in response.tool_calls[0].error

        finally:
            tool_registry.execute = original_execute

    @pytest.mark.asyncio
    async def test_llm_error_propagates(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):

        guardrails = GuardrailPipeline()
        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        async def mock_complete_error(*args, **kwargs):
            raise LLMError("API rate limit exceeded")

        mock_llm_client.complete = mock_complete_error

        with pytest.raises(LLMError) as exc_info:
            await orchestrator.process_message(
                session_id="test-session",
                user_message="Test query",
            )

        assert "API rate limit exceeded" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_max_iterations_returns_fallback_message(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):

        guardrails = GuardrailPipeline()

        test_settings.max_agent_iterations = 2

        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        # Mock LLM to always request tools (never provide final answer)
        tool_call_response = create_llm_response(
            content=None,
            tool_calls=[
                {
                    "id": "call_abc",
                    "function": {
                        "name": "company_info",
                        "arguments": '{"query_type": "ceo", "company_name": "Progress Software"}',
                    },
                }
            ],
        )

        async def mock_complete(*args, **kwargs):
            return tool_call_response

        mock_llm_client.complete = mock_complete

        response = await orchestrator.process_message(
            session_id="test-session",
            user_message="Test query",
        )

        answer_lower = response.answer.lower()
        assert "couldn't complete the request" in answer_lower
        assert "allowed number of steps" in answer_lower

    @pytest.mark.asyncio
    async def test_tool_execution_timeout_records_failure(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):

        guardrails = GuardrailPipeline()

        # Tighten timeout for the test
        test_settings.tool_timeout_seconds = 0.01

        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        # First call requests a tool; second returns final answer
        tool_call_response = create_llm_response(
            content=None,
            tool_calls=[
                {
                    "id": "call_timeout",
                    "function": {
                        "name": "company_info",
                        "arguments": '{"query_type": "ceo", "company_name": "Acme"}',
                    },
                }
            ],
        )
        final_response = create_llm_response(content="Final answer after timeout")

        mock_llm_client.complete = AsyncMock(
            side_effect=[tool_call_response, final_response]
        )

        original_execute = tool_registry.execute

        async def slow_execute(tool_name: str, **kwargs):
            await asyncio.sleep(0.05)

        tool_registry.execute = slow_execute

        try:
            response = await orchestrator.process_message(
                session_id="test-timeout",
                user_message="Trigger a slow tool",
            )

            assert response.answer == "Final answer after timeout"
            assert len(response.tool_calls) == 1
            record = response.tool_calls[0]
            assert record.success is False
            assert "timed out" in record.error.lower()
        finally:
            tool_registry.execute = original_execute

    @pytest.mark.asyncio
    async def test_no_answer_refusal_passes_through_unchanged(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):
        guardrails = GuardrailPipeline()
        guardrails.add(CitationValidatorGuardrail())

        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        refusal = (
            "I'm sorry, but I don't have access to any tools or information "
            "that can answer this question. Please try a different query."
        )

        mock_llm_client.complete = AsyncMock(
            return_value=create_llm_response(content=refusal)
        )

        response = await orchestrator.process_message(
            session_id="no-answer-session",
            user_message="What is the meaning of life according to quantum physics?",
        )

        # No tools should have been called
        assert len(response.tool_calls) == 0

        # Refusal passes through as-is
        assert response.answer == refusal

        # Citation guardrail passes — no tools called, so no citations required
        citation_results = [
            gr for gr in response.guardrail_results
            if gr.guardrail_name == "citation_validator"
        ]
        assert len(citation_results) == 1
        assert citation_results[0].passed is True

        # Refusal is persisted in memory for multi-turn context
        history = await memory.get_history("no-answer-session")
        assert len(history) == 2
        assert history[0].role.value == "user"
        assert history[1].role.value == "assistant"
        assert history[1].content == refusal
