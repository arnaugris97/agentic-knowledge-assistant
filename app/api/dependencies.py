"""
Dependency injection for FastAPI.

Provides factory functions for creating and accessing shared resources.
Uses the Port and Adapter pattern for abstraction using global singletons.
"""

import logging
from typing import Annotated, Optional

from fastapi import Depends

# LLM Ports and Adapters
from app.ports.llm_client import LLMClient
from app.adapters.llm.openai_client import OpenAILLMClient

# Storage Ports and Adapters
from app.ports.session_repository import SessionRepository
from app.adapters.session.in_memory import InMemorySessionRepository

# Orchestrator
from app.agent.orchestrator import AgentOrchestrator

# Config and Settings
from app.core.config import Settings, get_settings

# Guardrails
from app.guardrails.base import create_default_guardrails, GuardrailPipeline

# Memory
from app.memory.conversation import ConversationMemory


from app.tools.registry import ToolRegistry, create_default_registry

logger = logging.getLogger(__name__)


_llm_client: Optional[LLMClient] = None
_session_repository: Optional[SessionRepository] = None
_tool_registry: Optional[ToolRegistry] = None


def get_session_repository() -> SessionRepository:
    global _session_repository
    if _session_repository is None:
        settings = get_settings()

        if settings.storage_backend == "memory":
            _session_repository = InMemorySessionRepository()
            logger.info("Created in-memory session repository")
        else:
            raise ValueError(f"Unsupported storage_backend: {settings.storage_backend}")

    return _session_repository


def get_llm_client() -> LLMClient:
    global _llm_client
    if _llm_client is None:
        settings = get_settings()
        if settings.llm_provider == "openai":
            if not settings.openai_api_key:
                raise ValueError("openai_api_key is required when llm_provider=openai")
            _llm_client = OpenAILLMClient(settings=settings)
            logger.info(f"Created OpenAI LLM client (model: {settings.openai_model})")
        else:
            raise ValueError(f"Unsupported llm_provider: {settings.llm_provider}")

    return _llm_client


def get_tool_registry() -> ToolRegistry:
    global _tool_registry
    if _tool_registry is None:
        _tool_registry = create_default_registry()
        logger.info(
            f"Created tool registry with tools: {_tool_registry.get_tool_names()}"
        )
    return _tool_registry


def get_memory(
    session_repository: Annotated[SessionRepository, Depends(get_session_repository)],
    settings: Annotated[Settings, Depends(get_settings)],
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
) -> ConversationMemory:
    return ConversationMemory(
        store=session_repository,
        llm_client=llm_client,
        max_tokens=settings.max_conversation_tokens,
    )


def get_guardrails() -> GuardrailPipeline:
    return create_default_guardrails()


def get_orchestrator(
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    tool_registry: Annotated[ToolRegistry, Depends(get_tool_registry)],
    memory: Annotated[ConversationMemory, Depends(get_memory)],
    guardrails: Annotated[GuardrailPipeline, Depends(get_guardrails)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> AgentOrchestrator:
    return AgentOrchestrator(
        llm_client=llm_client,
        tool_registry=tool_registry,
        memory=memory,
        guardrails=guardrails,
        settings=settings,
    )


SettingsDep = Annotated[Settings, Depends(get_settings)]
OrchestratorDep = Annotated[AgentOrchestrator, Depends(get_orchestrator)]
SessionRepositoryDep = Annotated[SessionRepository, Depends(get_session_repository)]
MemoryDep = Annotated[ConversationMemory, Depends(get_memory)]
ToolRegistryDep = Annotated[ToolRegistry, Depends(get_tool_registry)]
