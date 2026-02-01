from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Optional

import tiktoken
import random

from openai import AsyncOpenAI, APIConnectionError, APIStatusError, RateLimitError

from app.core.config import Settings
from app.core.exceptions import LLMError
from app.core.protocols import LLMResponse, Message, ToolSpec
from app.ports.llm_client import LLMClient

logger = logging.getLogger(__name__)


class OpenAILLMClient(LLMClient):
    """
    OpenAI LLM client adapter.

    Features:
    - Chat completion
    - Automatic retry with exponential backoff
    - Proper error handling and logging
    - Token usage tracking
    - Tool/function calling support
    - Vision (multimodal) support
    """

    def __init__(
        self,
        settings: Settings,
        client: Optional[AsyncOpenAI] = None,
    ) -> None:
        self.settings = settings
        self._client = client or AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
        )
        self._model = settings.openai_model
        self._max_tokens = settings.openai_max_tokens
        self._temperature = settings.openai_temperature
        self.max_retries = settings.max_retries
        self.retry_base_delay = settings.retry_base_delay
        # Token encoder depends on model; fallback keeps compatibility with newer models.
        try:
            self._encoder = tiktoken.encoding_for_model(self._model)
        except KeyError:
            self._encoder = tiktoken.get_encoding("cl100k_base")

    @property
    def model(self) -> str:
        return self._model

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def temperature(self) -> float:
        return self._temperature

    def count_tokens(self, messages: list[Message]) -> int:
        total = 0

        for message in messages:
            # OpenAI message format overhead. Source: OpenAI
            total += 4

            content = message.content
            if isinstance(content, str):
                total += len(self._encoder.encode(content))
            elif isinstance(content, list):
                # Multimodal content - count text parts; images approximated
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        total += len(self._encoder.encode(part.get("text", "")))
                    elif isinstance(part, dict) and part.get("type") == "image_url":
                        total += 85  # rough estimate for image tokens

            if message.tool_calls:
                for tc in message.tool_calls:
                    func = tc.get("function", {})
                    total += len(self._encoder.encode(func.get("name", "")))
                    total += len(self._encoder.encode(func.get("arguments", "")))

        return total

    async def complete(
        self,
        messages: list[Message],
        tools: Optional[list[ToolSpec]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        formatted_messages = [msg.to_openai_format() for msg in messages]

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": formatted_messages,
            "temperature": temperature or self._temperature,
            "max_tokens": max_tokens or self._max_tokens,
        }

        if tools:
            kwargs["tools"] = [self._to_openai_tool(spec) for spec in tools]
            kwargs["tool_choice"] = "auto"

        return await self._complete_with_retry(**kwargs)

    async def _complete_with_retry(self, **kwargs: Any) -> LLMResponse:
        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                start_time = time.perf_counter()

                response = await self._client.chat.completions.create(**kwargs)

                elapsed = (time.perf_counter() - start_time) * 1000
                logger.debug(f"LLM completion took {elapsed:.2f}ms")

                return self._parse_response(response)

            except RateLimitError as e:
                last_error = e
                wait_time = self._get_retry_delay(attempt, e)
                logger.warning(
                    f"Rate limited, waiting {wait_time:.2f}s (attempt {attempt + 1})"
                )
                await asyncio.sleep(wait_time)

            except APIConnectionError as e:
                last_error = e
                if attempt < self.max_retries:
                    wait_time = self._get_retry_delay(attempt)
                    logger.warning(f"Connection error, retrying in {wait_time:.2f}s")
                    await asyncio.sleep(wait_time)

            except APIStatusError as e:
                if 400 <= e.status_code < 500 and e.status_code != 429:
                    raise LLMError(
                        f"OpenAI API error: {e.message}",
                        model=kwargs.get("model"),
                        status_code=e.status_code,
                        cause=e,
                    )
                last_error = e
                if attempt < self.max_retries:
                    wait_time = self._get_retry_delay(attempt)
                    logger.warning(
                        f"API error {e.status_code}, retrying in {wait_time:.2f}s"
                    )
                    await asyncio.sleep(wait_time)

        raise LLMError(
            f"LLM completion failed after {self.max_retries + 1} attempts",
            model=kwargs.get("model"),
            cause=last_error,
        )

    def _get_retry_delay(
        self,
        attempt: int,
        error: Optional[Exception] = None,
    ) -> float:
        base_delay = self.retry_base_delay * (2**attempt)

        if isinstance(error, RateLimitError) and hasattr(error, "response"):
            retry_after = error.response.headers.get("Retry-After")
            if retry_after:
                try:
                    return float(retry_after)
                except ValueError:
                    pass

        # Add jitter (±25%)

        jitter = base_delay * 0.25 * (random.random() * 2 - 1)
        return min(base_delay + jitter, 60.0)

    def _parse_response(self, response: Any) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message

        tool_calls = None
        if message.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": tc.type,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]

        usage = None
        if response.usage:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            finish_reason=choice.finish_reason,
            model=response.model,
            usage=usage,
        )

    async def complete_with_vision(
        self,
        messages: list[Message],
        images: list[str],
        tools: Optional[list[ToolSpec]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        formatted_messages = []
        for msg in messages:
            formatted = msg.to_openai_format()

            if msg.role.value == "user" and msg == messages[-1]:
                content = formatted["content"]

                if isinstance(content, str):
                    multimodal_content: list[dict[str, Any]] = [
                        {"type": "text", "text": content}
                    ]
                else:
                    multimodal_content = (
                        content if isinstance(content, list) else [content]
                    )

                for img_b64 in images:
                    if img_b64.startswith("data:"):
                        image_url = img_b64
                    else:
                        image_url = f"data:image/jpeg;base64,{img_b64}"

                    multimodal_content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": image_url},
                        }
                    )

                formatted["content"] = multimodal_content

            formatted_messages.append(formatted)

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": formatted_messages,
            "temperature": temperature or self._temperature,
            "max_tokens": max_tokens or self._max_tokens,
        }

        if tools:
            kwargs["tools"] = [self._to_openai_tool(spec) for spec in tools]
            kwargs["tool_choice"] = "auto"

        return await self._complete_with_retry(**kwargs)

    @staticmethod
    def _to_openai_tool(spec: ToolSpec) -> dict[str, Any]:
        parameters = dict(spec.parameters) if spec.parameters is not None else {}

        parameters.pop("title", None)
        parameters.setdefault("type", "object")

        return {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": parameters,
            },
        }
