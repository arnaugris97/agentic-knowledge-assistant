"""
Port (interface) for session storage.

This defines the contract that all session storage adapters must implement.
The domain layer depends only on this interface, not on specific implementations.
"""

from abc import ABC, abstractmethod
from typing import Any, Optional

from app.core.protocols import Message


class SessionRepository(ABC):
    """
    Abstract repository for managing conversation sessions.

    This port defines the interface for session storage operations.
    Adapters (implementations) can use different backends:
    - In-memory storage
    - PostgreSQL
    - Redis
    - Any other storage mechanism
    """

    @abstractmethod
    async def get(self, session_id: str) -> Optional[dict[str, Any]]:
        """
        Get raw session data by ID.

        Args:
            session_id: Unique identifier for the session

        Returns:
            Session data dictionary or None if not found/expired
        """
        pass

    @abstractmethod
    async def set(self, session_id: str, data: dict[str, Any]) -> None:
        """
        Store session data.

        Args:
            session_id: Unique identifier for the session
            data: Session data to store (should include created_at, last_access)
        """
        pass

    @abstractmethod
    async def delete(self, session_id: str) -> bool:
        """
        Delete a session by ID.

        Args:
            session_id: Unique identifier for the session

        Returns:
            True if the session was deleted, False if it didn't exist
        """
        pass

    @abstractmethod
    async def exists(self, session_id: str) -> bool:
        """
        Check if a session exists and is valid (not expired).

        Args:
            session_id: Unique identifier for the session

        Returns:
            True if session exists and is valid, False otherwise
        """
        pass

    @abstractmethod
    async def get_messages(self, session_id: str) -> list[Message]:
        """
        Get conversation messages for a session.

        Args:
            session_id: Unique identifier for the session

        Returns:
            List of messages in the conversation
        """
        pass

    @abstractmethod
    async def add_message(self, session_id: str, message: Message) -> None:
        """
        Add a single message to a session.

        Args:
            session_id: Unique identifier for the session
            message: Message to add
        """
        pass

    @abstractmethod
    async def set_messages(self, session_id: str, messages: list[Message]) -> None:
        """
        Replace all messages in a session.

        Args:
            session_id: Unique identifier for the session
            messages: New list of messages
        """
        pass

    @abstractmethod
    async def clear_messages(self, session_id: str) -> None:
        """
        Clear all messages from a session but keep the session alive.

        Args:
            session_id: Unique identifier for the session
        """
        pass

    @abstractmethod
    async def get_stats(self) -> dict[str, Any]:
        """
        Get storage statistics.

        Returns:
            Dictionary with stats like total_sessions, total_messages, etc.
        """
        pass
