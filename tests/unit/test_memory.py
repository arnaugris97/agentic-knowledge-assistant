import pytest

from app.memory.conversation import ConversationMemory
from app.core.protocols import Message, MessageRole


class TestConversationMemory:
    """Test conversation memory for multi-turn context (contextual logic scenario)."""

    @pytest.mark.asyncio
    async def test_add_and_retrieve_messages(self, memory: ConversationMemory):
        """Store and retrieve messages in chronological order."""
        session_id = "test-session"

        await memory.add_message(
            session_id,
            Message(role=MessageRole.USER, content="Hello"),
        )
        await memory.add_message(
            session_id,
            Message(role=MessageRole.ASSISTANT, content="Hi there!"),
        )

        history = await memory.get_history(session_id)

        assert len(history) == 2
        assert history[0].role == MessageRole.USER
        assert history[1].role == MessageRole.ASSISTANT

    @pytest.mark.asyncio
    async def test_session_isolation(self, memory: ConversationMemory):
        """Maintain separate histories for different sessions."""
        await memory.add_message(
            "session-1",
            Message(role=MessageRole.USER, content="Session 1 message"),
        )
        await memory.add_message(
            "session-2",
            Message(role=MessageRole.USER, content="Session 2 message"),
        )

        history_1 = await memory.get_history("session-1")
        history_2 = await memory.get_history("session-2")

        assert len(history_1) == 1
        assert len(history_2) == 1
        assert history_1[0].content != history_2[0].content

    @pytest.mark.asyncio
    async def test_token_limit_truncation(self, session_store):
        """Truncate old messages when token limit is exceeded."""

        class DummyLLMClient:
            model = "gpt-4"

            def count_tokens(self, messages):
                return len(messages) * 10

        memory = ConversationMemory(
            store=session_store,
            llm_client=DummyLLMClient(),
            max_tokens=50,
        )

        session_id = "test-session"

        for i in range(10):
            await memory.add_message(
                session_id,
                Message(role=MessageRole.USER, content=f"Message {i}"),
            )

        history = await memory.get_history(session_id)
        assert len(history) < 10

    @pytest.mark.asyncio
    async def test_system_message_preserved_during_truncation(self, session_store):
        """Always preserve system message during truncation."""

        class DummyLLMClient:
            model = "gpt-4"

            def count_tokens(self, messages):
                return len(messages) * 10

        memory = ConversationMemory(
            store=session_store,
            llm_client=DummyLLMClient(),
            max_tokens=50,
        )

        session_id = "test-session"

        await memory.add_message(
            session_id,
            Message(role=MessageRole.SYSTEM, content="You are a helpful assistant."),
        )

        for i in range(10):
            await memory.add_message(
                session_id,
                Message(role=MessageRole.USER, content=f"Message {i}"),
            )

        history = await memory.get_history(session_id)
        assert history[0].role == MessageRole.SYSTEM
        assert len(history) < 11
