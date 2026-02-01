from __future__ import annotations

import asyncio
import time
from typing import Any, Optional

# Protocols
from app.core.protocols import Message

# Ports
from app.ports.session_repository import SessionRepository


class InMemorySessionRepository(SessionRepository):
    """
    Thread-safe in-memory session storage adapter.

    Features:
    - Thread-safe operations using asyncio locks
    - Interface compatible with database backends

    """

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._global_lock = asyncio.Lock()

    async def _get_lock(self, session_id: str) -> asyncio.Lock:
        async with self._global_lock:
            if session_id not in self._locks:
                self._locks[session_id] = asyncio.Lock()
            return self._locks[session_id]

    async def get(self, session_id: str) -> Optional[dict[str, Any]]:
        lock = await self._get_lock(session_id)
        async with lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None

            session["last_access"] = time.time()
            return session

    async def set(
        self,
        session_id: str,
        data: dict[str, Any],
    ) -> None:
        lock = await self._get_lock(session_id)
        async with lock:
            now = time.time()
            self._sessions[session_id] = {
                **data,
                "created_at": self._sessions.get(session_id, {}).get("created_at", now),
                "last_access": now,
            }

    async def delete(self, session_id: str) -> bool:
        lock = await self._get_lock(session_id)
        async with lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                return True
            return False

    async def exists(self, session_id: str) -> bool:
        session = await self.get(session_id)
        return session is not None

    async def get_messages(self, session_id: str) -> list[Message]:
        session = await self.get(session_id)
        if session is None:
            return []
        return session.get("messages", [])

    async def add_message(self, session_id: str, message: Message) -> None:
        lock = await self._get_lock(session_id)
        async with lock:
            now = time.time()
            if session_id not in self._sessions:
                self._sessions[session_id] = {
                    "messages": [],
                    "created_at": now,
                    "last_access": now,
                }

            self._sessions[session_id]["messages"].append(message)
            self._sessions[session_id]["last_access"] = now

    async def set_messages(self, session_id: str, messages: list[Message]) -> None:
        lock = await self._get_lock(session_id)
        async with lock:
            now = time.time()
            if session_id not in self._sessions:
                self._sessions[session_id] = {
                    "created_at": now,
                }
            self._sessions[session_id]["messages"] = messages
            self._sessions[session_id]["last_access"] = now

    async def clear_messages(self, session_id: str) -> None:
        lock = await self._get_lock(session_id)
        async with lock:
            if session_id in self._sessions:
                self._sessions[session_id]["messages"] = []
                self._sessions[session_id]["last_access"] = time.time()

    @property
    def session_count(self) -> int:
        return len(self._sessions)

    async def get_stats(self) -> dict[str, Any]:
        async with self._global_lock:
            total_messages = sum(
                len(s.get("messages", [])) for s in self._sessions.values()
            )
            return {
                "total_sessions": len(self._sessions),
                "total_messages": total_messages,
            }
