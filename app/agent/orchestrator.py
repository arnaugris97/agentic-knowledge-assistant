from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

# Agent components
from app.agent.prompt_builder import PromptBuilder
from app.agent.response_parser import ResponseParser

# LLM Client
from app.ports.llm_client import LLMClient

# Settings
from app.core.config import Settings

# Exceptions
from app.core.exceptions import LLMError, ToolExecutionError

# Protocols
from app.core.protocols import (
    GuardrailResult,
    Message,
    ToolExecutionRecord,
    ToolSpec,
)

# Guardrails
from app.guardrails.base import GuardrailPipeline

# Memory
from app.memory.conversation import ConversationMemory

# Tools
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


@dataclass
class AgentResponse:
    answer: str
    tool_calls: list[ToolExecutionRecord]
    session_id: str
    detected_language: str
    guardrail_results: list[GuardrailResult] = field(default_factory=list)


class AgentOrchestrator:
    """
    Main agent orchestrator implementing the ReAct pattern.

    The orchestrator manages:
    - Agent reasoning loop
    - Tool execution and result handling
    - Conversation memory management
    - Guardrail validation
    - Execution tracing

    ReAct Pattern:
    1. Reason: LLM analyzes the query and context
    2. Act: LLM decides to call a tool or provide final answer
    3. Observe: Tool results are added to context
    4. Repeat until final answer or max iterations
    """

    def __init__(
        self,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        memory: ConversationMemory,
        guardrails: GuardrailPipeline,
        settings: Settings,
    ) -> None:
        self.llm = llm_client
        self.tools = tool_registry
        self.memory = memory
        self.guardrails = guardrails
        self.settings = settings
        self.prompt_builder = PromptBuilder()
        self.response_parser = ResponseParser()
        self.max_iterations = settings.max_agent_iterations

    async def process_message(
        self,
        session_id: str,
        user_message: str,
        attachments: Optional[list[dict[str, Any]]] = None
    ) -> AgentResponse:
        vision_images = self._extract_images_from_attachments(attachments)
        pdf_attachments = self._extract_pdfs_from_attachments(attachments)

        tool_executions: list[ToolExecutionRecord] = []

        try:
            tools = self.tools.get_specs()
            messages = await self._build_messages(
                session_id, user_message, tools, pdf_attachments
            )

            if vision_images:
                vision_images = self._limit_images_for_token_safety(
                    messages, vision_images
                )

            final_answer = None
            for iteration in range(self.max_iterations):
                logger.debug(f"Agent iteration {iteration + 1}/{self.max_iterations}")

                if vision_images and iteration == 0:
                    response = await self.llm.complete_with_vision(
                        messages=messages,
                        images=vision_images,
                        tools=tools if tools else None,
                    )
                else:
                    response = await self.llm.complete(
                        messages=messages,
                        tools=tools if tools else None,
                    )

                if response.has_tool_calls:
                    tool_messages, tool_records = await self._execute_tool_calls(
                        response.tool_calls,
                        pdf_attachments,
                    )
                    tool_executions.extend(tool_records)

                    assistant_msg = self.prompt_builder.build_assistant_message(
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                    # Current turn LLM output
                    messages.append(assistant_msg)
                    # Tool outputs for next LLM turn
                    messages.extend(tool_messages)

                else:
                    final_answer = response.content or ""
                    break

            else:
                # Max iterations reached
                final_answer = (
                    "I apologize, but I couldn't complete the request within "
                    "the allowed number of steps. Please try a simpler query."
                )
                logger.warning(f"Max iterations reached for session {session_id}")

            guardrail_results = await self.guardrails.validate(
                query=user_message,
                response=final_answer,
                context={"tool_calls": tool_executions},
            )

            user_msg = self.prompt_builder.build_user_message(
                user_message, vision_images
            )
            assistant_msg = self.prompt_builder.build_assistant_message(final_answer)
            await self.memory.add_message(session_id, user_msg)
            await self.memory.add_message(session_id, assistant_msg)

            detected_language = "en"
            for gr in guardrail_results:
                if gr.guardrail_name == "language_match":
                    detected_language = gr.details.get("query_language", "en")
                    break

            return AgentResponse(
                answer=final_answer,
                tool_calls=tool_executions,
                session_id=session_id,
                detected_language=detected_language,
                guardrail_results=guardrail_results,
            )

        except LLMError as e:
            logger.error(f"LLM error: {e}")
            raise

        except Exception as e:
            logger.error(f"Unexpected error in orchestrator: {e}")
            raise

    async def _build_messages(
        self,
        session_id: str,
        user_message: str,
        tools: list[ToolSpec],
        pdfs: Optional[list[str]] = None,
    ) -> list[Message]:
        messages: list[Message] = []

        system_msg = self.prompt_builder.build_system_message(tools)
        messages.append(system_msg)

        history = await self.memory.get_history(session_id)
        messages.extend(history)

        enhanced_message = user_message
        if pdfs:
            pdf_count = len(pdfs)
            pdf_note = (
                f"\n\n[System: {pdf_count} PDF document{'s' if pdf_count > 1 else ''} attached. "
                f"If the user wants to extract or analyze images from the PDF, call the pdf_image_extractor tool. "
                f"The PDF content will be automatically provided to the tool - you don't need to pass pdf_base64.]"
            )
            enhanced_message = user_message + pdf_note

        user_msg = self.prompt_builder.build_user_message(enhanced_message)
        messages.append(user_msg)

        return messages

    def _extract_images_from_attachments(
        self, attachments: Optional[list[dict[str, Any]]]
    ) -> list[str]:
        """
        Keep current behavior (list[str]) by filtering attachments of type 'img'.
        Unknown types are ignored to avoid unexpected payloads hitting the vision API.
        """
        if not attachments:
            return []

        images: list[str] = []
        for item in attachments:
            if isinstance(item, dict):
                att_type = item.get("type")
                content = item.get("content_base64")
            else:
                att_type = getattr(item, "type", None)
                content = getattr(item, "content_base64", None)

            if att_type == "img" and content:
                images.append(content)

        return images

    def _extract_pdfs_from_attachments(
        self, attachments: Optional[list[dict[str, Any]]]
    ) -> list[str]:
        """
        Extract PDF attachments as base64 strings.
        These PDFs can be passed to the pdf_image_extractor tool.
        """
        if not attachments:
            return []

        pdfs: list[str] = []
        for item in attachments:
            if isinstance(item, dict):
                att_type = item.get("type")
                content = item.get("content_base64")
            else:
                att_type = getattr(item, "type", None)
                content = getattr(item, "content_base64", None)

            if att_type == "pdf" and content:
                pdfs.append(content)

        return pdfs

    def _limit_images_for_token_safety(
        self, messages: list[Message], images: list[str]
    ) -> list[str]:
        """
        Limit the number of images to prevent token overflow.

        Checks if the message + images would exceed the max_input_tokens limit.
        If so, reduces the number of images to stay within limits.
        """
        message_tokens = self.llm.count_tokens(messages)

        # Estimate tokens per image (conservative estimate)
        # High-res images can be 1000+ tokens, low-res ~85 tokens
        # I use 800 as a conservative average
        tokens_per_image = 800

        available_tokens = self.settings.max_input_tokens - message_tokens
        max_images_by_tokens = max(1, available_tokens // tokens_per_image)

        max_images = min(
            max_images_by_tokens,
            self.settings.max_images_per_request,
        )

        if len(images) > max_images:
            logger.warning(
                f"Limiting images from {len(images)} to {max_images} to prevent token overflow. "
                f"Message tokens: {message_tokens}, Available for images: {available_tokens}"
            )
            return images[:max_images]

        estimated_total = message_tokens + (len(images) * tokens_per_image)
        logger.info(
            f"Token estimate - Messages: {message_tokens}, "
            f"Images: {len(images)}x{tokens_per_image}={len(images)*tokens_per_image}, "
            f"Total: ~{estimated_total}"
        )

        return images

    async def _execute_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        pdf_attachments: Optional[list[str]] = None,
    ) -> tuple[list[Message], list[ToolExecutionRecord]]:
        tool_messages: list[Message] = []
        tool_records: list[ToolExecutionRecord] = []

        for tc in tool_calls:
            tool_name = tc["function"]["name"]
            tool_call_id = tc["id"]

            try:
                args_str = tc["function"].get("arguments", "{}")
                args = self.response_parser.parse_tool_arguments(args_str)

                # Auto-inject PDF if calling pdf_image_extractor without pdf_base64
                if (
                    tool_name == "pdf_image_extractor"
                    and "pdf_base64" not in args
                    and pdf_attachments
                ):
                    args["pdf_base64"] = pdf_attachments[0]
                    logger.info(
                        f"Auto-injected PDF attachment into {tool_name} tool call"
                    )

                log_args = {
                    k: f"<base64 data {len(v)} chars>" if k == "pdf_base64" and v else v
                    for k, v in args.items()
                }
                logger.info(f"Executing tool: {tool_name} with args: {log_args}")

                result = await asyncio.wait_for(
                    self.tools.execute(tool_name, **args),
                    timeout=self.settings.tool_timeout_seconds,
                )

                tool_records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        input_params=args,
                        output=result.data if result.success else None,
                        error=result.error,
                        success=result.success,
                        source_id=result.source_id,
                        source_description=result.source_description,
                    )
                )

                # Get LLM-safe result (tool decides what to strip for token efficiency)
                llm_safe_data = result.data
                if result.success and result.data:
                    tool_instance = self.tools.get(tool_name)
                    llm_safe_data = tool_instance.get_llm_safe_result(result.data)

                llm_result = result.to_dict()
                llm_result["data"] = llm_safe_data
                tool_content = json.dumps(llm_result, default=str)

            except asyncio.TimeoutError:
                error_msg = (
                    f"Tool '{tool_name}' timed out after "
                    f"{self.settings.tool_timeout_seconds} seconds"
                )
                logger.error(error_msg)
                tool_content = json.dumps(
                    {
                        "error": error_msg,
                        "tool_name": tool_name,
                    }
                )
                tool_records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        input_params=args if "args" in locals() else {},
                        output=None,
                        error=error_msg,
                        success=False,
                    )
                )

            except ToolExecutionError as e:
                logger.error(f"Tool execution error for {tool_name}: {e}")
                tool_content = json.dumps(
                    {
                        "error": str(e),
                        "tool_name": tool_name,
                    }
                )
                tool_records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        input_params={"raw": args_str},
                        output=None,
                        error=str(e),
                        success=False,
                    )
                )

            except Exception as e:
                logger.error(f"Unexpected error executing {tool_name}: {e}")
                tool_content = json.dumps(
                    {
                        "error": f"Unexpected error: {str(e)}",
                        "tool_name": tool_name,
                    }
                )
                tool_records.append(
                    ToolExecutionRecord(
                        tool_name=tool_name,
                        input_params={"raw": args_str}
                        if "args_str" in locals()
                        else {},
                        output=None,
                        error=str(e),
                        success=False,
                    )
                )

            tool_msg = self.prompt_builder.build_tool_message(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                content=tool_content,
            )
            tool_messages.append(tool_msg)

        return tool_messages, tool_records
