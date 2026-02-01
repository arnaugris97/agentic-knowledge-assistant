"""
Port (interface) for LLM clients.

This defines the contract that all LLM client adapters must implement.
The domain layer depends only on this interface, not on specific implementations.
"""

from abc import ABC, abstractmethod
from typing import Optional

from app.core.protocols import LLMResponse, Message, ToolSpec


class LLMClient(ABC):
    """
    Abstract client for Language Model interactions.

    This port defines the interface for LLM operations.
    Adapters (implementations) can use different providers:
    - OpenAI (GPT-4, GPT-3.5, etc.)
    - Anthropic (Claude)
    - Local models (Ollama, LM Studio)
    - Any other LLM provider
    """

    @abstractmethod
    async def complete(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSpec]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """
        Generate a completion from the LLM.

        Args:
            messages: Conversation messages
            tools: Optional tool definitions for function calling
            temperature: Sampling temperature (0-2, higher = more random)
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse with content and/or tool calls

        Raises:
            LLMError: If completion fails after retries
        """
        pass

    @abstractmethod
    async def complete_with_vision(
        self,
        messages: list[Message],
        images: list[str],
        tools: Optional[list[ToolSpec]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """
        Generate a completion with image inputs (multimodal).

        Args:
            messages: Conversation messages
            images: List of base64-encoded images
            tools: Optional tool definitions for function calling
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            LLMResponse with content and/or tool calls

        Raises:
            LLMError: If completion fails
            NotImplementedError: If provider doesn't support vision
        """
        pass

    @property
    @abstractmethod
    def model(self) -> str:
        """Get the model identifier."""
        pass

    @abstractmethod
    def count_tokens(self, messages: list[Message]) -> int:
        """Estimate provider-specific token usage for a list of messages."""
        pass

    @property
    @abstractmethod
    def max_tokens(self) -> int:
        """Get the default max tokens."""
        pass

    @property
    @abstractmethod
    def temperature(self) -> float:
        """Get the default temperature."""
        pass
