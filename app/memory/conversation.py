from __future__ import annotations

import logging

# Protocols
from app.core.protocols import Message, MessageRole

# Ports
from app.ports.llm_client import LLMClient
from app.ports.session_repository import SessionRepository

logger = logging.getLogger(__name__)


class ConversationMemory:
    def __init__(
        self,
        store: SessionRepository,
        llm_client: LLMClient,
        max_tokens: int = 8000,
    ) -> None:
        self._store = store
        self._llm_client = llm_client
        self._max_tokens = max_tokens

    async def get_history(self, session_id: str) -> list[Message]:
        return await self._store.get_messages(session_id)

    async def add_message(self, session_id: str, message: Message) -> None:
        await self._store.add_message(session_id, message)

        messages = await self._store.get_messages(session_id)
        token_count = self._count_tokens(messages)

        if token_count > self._max_tokens:
            truncated = self._truncate_to_limit(messages)
            await self._store.set_messages(session_id, truncated)
            logger.debug(
                f"Truncated session {session_id}: {token_count} -> "
                f"{self._count_tokens(truncated)} tokens"
            )

    async def add_messages(self, session_id: str, messages: list[Message]) -> None:
        for message in messages:
            await self.add_message(session_id, message)

    async def session_exists(self, session_id: str) -> bool:
        return await self._store.exists(session_id)

    async def get_token_count(self, session_id: str) -> int:
        messages = await self.get_history(session_id)
        return self._count_tokens(messages)

    def _count_tokens(self, messages: list[Message]) -> int:
        return self._llm_client.count_tokens(messages)

    def _truncate_to_limit(self, messages: list[Message]) -> list[Message]:
        if not messages:
            return messages

        system_messages = [m for m in messages if m.role == MessageRole.SYSTEM]
        other_messages = [m for m in messages if m.role != MessageRole.SYSTEM]

        system_tokens = self._count_tokens(system_messages)

        available_tokens = self._max_tokens - system_tokens

        if available_tokens <= 0:
            logger.warning("System messages exceed token limit")
            return system_messages

        while other_messages and self._count_tokens(other_messages) > available_tokens:
            removed = other_messages.pop(0)
            logger.debug(f"Removed message: role={removed.role}, tokens saved")

            if len(other_messages) <= 2:
                break

        return system_messages + other_messages

    @property
    def max_tokens(self) -> int:
        return self._max_tokens
