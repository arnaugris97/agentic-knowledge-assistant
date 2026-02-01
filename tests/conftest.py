from typing import Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest
from pydantic import SecretStr

# Settings
from app.core.config import Settings
from app.core.protocols import LLMResponse
# Adapters
from app.adapters.session.in_memory import InMemorySessionRepository
# Memory
from app.memory.conversation import ConversationMemory
# Tools
from app.tools.registry import ToolRegistry
from app.tools.company_info import CompanyInfoTool
from app.tools.weather import WeatherTool
from app.tools.currency import CurrencyTool


# =============================================================================
# Core Fixtures
# =============================================================================


@pytest.fixture
def test_settings() -> Settings:
    return Settings(
        openai_api_key=SecretStr("test-api-key"),
        openai_model="gpt-4o",
        openai_max_tokens=1000,
        openai_temperature=0.0,
        app_env="development",
        log_level="DEBUG",
        debug=True,
        max_conversation_tokens=4000,
        max_agent_iterations=5,
        tool_timeout_seconds=10.0,
    )


@pytest.fixture
def session_store() -> InMemorySessionRepository:
    return InMemorySessionRepository()


@pytest.fixture
def memory(session_store: InMemorySessionRepository) -> ConversationMemory:
    """Create conversation memory with dummy token counter."""

    class DummyLLMClient:
        model = "gpt-4"

        def count_tokens(self, messages):
            total = 0
            for msg in messages:
                total += 4  # Base overhead
                if isinstance(msg.content, str):
                    total += len(msg.content.split())
            return total

    return ConversationMemory(
        store=session_store,
        llm_client=DummyLLMClient(),
        max_tokens=4000,
    )


@pytest.fixture
def tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(CompanyInfoTool())
    registry.register(WeatherTool())
    registry.register(CurrencyTool())
    return registry


# =============================================================================
# Mock LLM Client
# =============================================================================


@pytest.fixture
def mock_llm_client() -> AsyncMock:
    """Bare AsyncMock LLM client. Tests set .complete via side_effect or return_value."""
    client = AsyncMock()
    client.count_tokens = MagicMock(return_value=100)
    type(client).max_input_tokens = PropertyMock(return_value=8000)
    return client


# =============================================================================
# Test Helpers
# =============================================================================


def create_llm_response(
    content: Optional[str] = None,
    tool_calls: Optional[List[Dict]] = None,
    finish_reason: str = "stop",
    model: str = "gpt-4o",
) -> LLMResponse:
    """
    Helper to build an LLMResponse matching the orchestrator interface.

    Mirrors the fields used by the agent loop while keeping tests concise.
    """
    return LLMResponse(
        content=content,
        tool_calls=tool_calls,
        finish_reason=finish_reason if not tool_calls else "tool_calls",
        model=model,
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        },
    )
