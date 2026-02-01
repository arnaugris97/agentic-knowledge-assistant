"""
Integration tests for AgentOrchestrator.

Tests the orchestrator coordinating multiple components:
- Tool execution with real tool registry
- Memory management across turns
- Guardrail validation pipeline
- Full request-response flow
"""

import pytest
from unittest.mock import AsyncMock

from app.agent.orchestrator import AgentOrchestrator
from app.core.protocols import LLMResponse
from app.guardrails.base import GuardrailPipeline
from app.guardrails.citation_validator import CitationValidatorGuardrail


class TestOrchestratorIntegration:

    @pytest.mark.asyncio
    async def test_orchestrator_with_tool_execution(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):
        """Test orchestrator executes tools and produces final answer."""
        guardrails = GuardrailPipeline()
        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        tool_call_response = LLMResponse(
            content=None,
            tool_calls=[
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "company_info",
                        "arguments": '{"query_type": "ceo", "company_name": "Progress Software"}',
                    },
                }
            ],
            finish_reason="tool_calls",
            model="gpt-4o",
        )

        final_response = LLMResponse(
            content="The CEO is Yogesh Gupta [Source: company_info].",
            finish_reason="stop",
            model="gpt-4o",
        )

        call_count = 0

        async def mock_complete(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return tool_call_response
            return final_response

        mock_llm_client.complete = mock_complete
        mock_llm_client.model = "gpt-4o"

        response = await orchestrator.process_message(
            session_id="test-session",
            user_message="Who is the CEO of Progress Software?",
        )

        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].tool_name == "company_info"
        assert response.tool_calls[0].success is True

        assert "Yogesh Gupta" in response.answer
        assert response.session_id == "test-session"

    @pytest.mark.asyncio
    async def test_orchestrator_with_memory_persistence(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):
        """Test orchestrator stores conversation in memory."""
        guardrails = GuardrailPipeline()
        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        final_response = LLMResponse(
            content="The CEO is Yogesh Gupta.",
            finish_reason="stop",
            model="gpt-4o",
        )

        async def mock_complete(*args, **kwargs):
            return final_response

        mock_llm_client.complete = mock_complete
        mock_llm_client.model = "gpt-4o"

        await orchestrator.process_message(
            session_id="test-session",
            user_message="Who is the CEO?",
        )

        history = await memory.get_history("test-session")
        assert len(history) == 2
        assert history[0].role == "user"
        assert history[0].content == "Who is the CEO?"
        assert history[1].role == "assistant"
        assert "Yogesh Gupta" in history[1].content

    @pytest.mark.asyncio
    async def test_orchestrator_with_guardrail_validation(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):
        """Test orchestrator runs guardrails on final response."""
        guardrails = GuardrailPipeline()
        guardrails.add(CitationValidatorGuardrail())

        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        tool_call_response = LLMResponse(
            content=None,
            tool_calls=[
                {
                    "id": "call_xyz",
                    "type": "function",
                    "function": {
                        "name": "company_info",
                        "arguments": '{"query_type": "ceo", "company_name": "Progress Software"}',
                    },
                }
            ],
            finish_reason="tool_calls",
            model="gpt-4o",
        )

        final_response = LLMResponse(
            content="The CEO is Yogesh Gupta [Source: company_info].",
            finish_reason="stop",
            model="gpt-4o",
        )

        call_count = 0

        async def mock_complete(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return tool_call_response
            return final_response

        mock_llm_client.complete = mock_complete
        mock_llm_client.model = "gpt-4o"

        response = await orchestrator.process_message(
            session_id="test-session",
            user_message="Who is the CEO?",
        )

        assert len(response.guardrail_results) == 1
        assert response.guardrail_results[0].guardrail_name == "citation_validator"
        assert response.guardrail_results[0].passed is True

    @pytest.mark.asyncio
    async def test_orchestrator_multi_turn_conversation(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):
        """Test orchestrator maintains context across multiple turns."""
        guardrails = GuardrailPipeline()
        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        first_response = LLMResponse(
            content="The CEO is Yogesh Gupta.",
            finish_reason="stop",
            model="gpt-4o",
        )

        second_response = LLMResponse(
            content="He has been CEO since 2016.",
            finish_reason="stop",
            model="gpt-4o",
        )

        responses = [first_response, second_response]
        response_index = 0

        async def mock_complete(*args, **kwargs):
            nonlocal response_index
            result = responses[response_index]
            response_index += 1
            return result

        mock_llm_client.complete = mock_complete
        mock_llm_client.model = "gpt-4o"

        response1 = await orchestrator.process_message(
            session_id="multi-turn-session",
            user_message="Who is the CEO of Progress Software?",
        )

        assert "Yogesh Gupta" in response1.answer

        response2 = await orchestrator.process_message(
            session_id="multi-turn-session",
            user_message="How long has he been in that role?",
        )

        assert "2016" in response2.answer

        history = await memory.get_history("multi-turn-session")
        assert len(history) == 4

    @pytest.mark.asyncio
    async def test_orchestrator_tool_failure_continues(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):
        """Test orchestrator continues after tool failure."""
        guardrails = GuardrailPipeline()
        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        tool_call_response = LLMResponse(
            content=None,
            tool_calls=[
                {
                    "id": "call_fail",
                    "type": "function",
                    "function": {
                        "name": "company_info",
                        "arguments": '{"invalid_param": "test"}',
                    },
                }
            ],
            finish_reason="tool_calls",
            model="gpt-4o",
        )

        final_response = LLMResponse(
            content="I apologize, I couldn't retrieve that information.",
            finish_reason="stop",
            model="gpt-4o",
        )

        call_count = 0

        async def mock_complete(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                return tool_call_response
            return final_response

        mock_llm_client.complete = mock_complete
        mock_llm_client.model = "gpt-4o"

        response = await orchestrator.process_message(
            session_id="test-session",
            user_message="Test query",
        )

        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].success is False
        assert response.tool_calls[0].error is not None

        assert response.answer is not None
        assert len(response.answer) > 0

    @pytest.mark.asyncio
    async def test_orchestrator_handles_attachments_parameter(
        self,
        mock_llm_client: AsyncMock,
        tool_registry,
        memory,
        test_settings,
    ):
        """Test orchestrator handles image attachments with vision model."""
        guardrails = GuardrailPipeline()
        orchestrator = AgentOrchestrator(
            llm_client=mock_llm_client,
            tool_registry=tool_registry,
            memory=memory,
            guardrails=guardrails,
            settings=test_settings,
        )

        vision_response = LLMResponse(
            content=None,
            tool_calls=[
                {
                    "id": "call_currency",
                    "type": "function",
                    "function": {
                        "name": "currency_converter",
                        "arguments": '{"from_currency": "GBP", "to_currency": "EUR", "amount": 45.50}',
                    },
                }
            ],
            finish_reason="tool_calls",
            model="gpt-4o",
        )

        final_response = LLMResponse(
            content="The total amount of 45.50 GBP converts to 53.21 EUR [Source: currency_converter].",
            finish_reason="stop",
            model="gpt-4o",
        )

        async def mock_complete_with_vision(*args, **kwargs):
            return vision_response

        async def mock_complete(*args, **kwargs):
            return final_response

        mock_llm_client.complete_with_vision = AsyncMock(side_effect=mock_complete_with_vision)
        mock_llm_client.complete = AsyncMock(side_effect=mock_complete)
        mock_llm_client.model = "gpt-4o"

        response = await orchestrator.process_message(
            session_id="vision-session",
            user_message="Convert the total to EUR",
            attachments=[{"type": "img", "content_base64": "base64_image_data"}],
        )

        assert len(response.tool_calls) == 1
        assert response.tool_calls[0].tool_name == "currency_converter"

        assert "EUR" in response.answer
        assert response.answer is not None
