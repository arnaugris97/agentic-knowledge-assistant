from __future__ import annotations

from datetime import date
from typing import Any, Optional

# Protocols
from app.core.protocols import Message, MessageRole


class PromptBuilder:
    """
    Builds prompts for the agent with proper context and instructions.

    Includes:
    - Current date for temporal awareness
    - Citation format instructions
    - Tool usage guidelines
    - Language matching instructions
    """

    SYSTEM_PROMPT_TEMPLATE = """You are a helpful AI app with access to tools.

CURRENT DATE: {current_date}

CRITICAL INSTRUCTIONS:

1. TOOL USAGE:
   - Use tools to answer factual questions. NEVER make up information.
   - If you cannot answer a question with the available tools, clearly say so.
   - For date-relative queries ("tomorrow", "next week"), calculate the actual date before calling tools.

2. CITATIONS (MANDATORY):
   - EVERY factual claim MUST include a citation using the format: [Source: tool_name]
   - Place the citation immediately after the fact it supports.
   - Example: "The CEO is Yogesh Gupta [Source: company_info], who has been in the role since 2016 [Source: company_info]."
   - If you cannot verify information with a tool, state "Based on my general knowledge (unverified)".

3. LANGUAGE:
   - ALWAYS respond in the SAME LANGUAGE as the user's query.
   - If the user asks in Spanish, respond in Spanish.
   - If the user asks in French, respond in French.
   - Do not switch languages mid-response.

4. REFUSAL:
   - If the user asks something that cannot be answered using available tools or provided information, politely decline.
   - Do not guess or fabricate answers.
   - Example: "I don't have access to a tool that can answer that question."

5. MULTI-STEP REASONING:
   - For complex questions, think through which tools to use in sequence.
   - You can call multiple tools if needed to fully answer a question.
   - Explain your reasoning briefly when using multiple tools.

AVAILABLE TOOLS:
{tool_descriptions}

Remember: Every factual statement needs a [Source: tool_name] citation!"""

    def build_system_message(
        self,
        tools: Optional[list[Any]] = None,
    ) -> Message:
        if tools:
            tool_desc_lines = []
            for tool in tools:
                name = getattr(tool, "name", "unknown")
                desc = getattr(tool, "description", "No description")
                tool_desc_lines.append(f"- {name}: {desc}")
            tool_descriptions = "\n".join(tool_desc_lines)
        else:
            tool_descriptions = "No tools available"

        content = self.SYSTEM_PROMPT_TEMPLATE.format(
            current_date=date.today().isoformat(),
            tool_descriptions=tool_descriptions,
        )

        return Message(
            role=MessageRole.SYSTEM,
            content=content,
        )

    def build_user_message(
        self,
        text: str,
        images: Optional[list[str]] = None,
    ) -> Message:
        if images:
            content: list[dict[str, Any]] = [{"type": "text", "text": text}]

            for img_b64 in images:
                image_url = f"data:image/jpeg;base64,{img_b64}"

                if img_b64.startswith("data:"):
                    image_url = img_b64

                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": image_url},
                    }
                )

            return Message(
                role=MessageRole.USER,
                content=content,
            )
        else:
            return Message(
                role=MessageRole.USER,
                content=text,
            )

    def build_assistant_message(
        self,
        content: Optional[str] = None,
        tool_calls: Optional[list[dict[str, Any]]] = None,
    ) -> Message:
        return Message(
            role=MessageRole.ASSISTANT,
            content=content or "",
            tool_calls=tool_calls,
        )

    def build_tool_message(
        self,
        tool_call_id: str,
        tool_name: str,
        content: str,
    ) -> Message:
        return Message(
            role=MessageRole.TOOL,
            content=content,
            name=tool_name,
            tool_call_id=tool_call_id,
        )
