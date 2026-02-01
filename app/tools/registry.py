from __future__ import annotations

import logging
from typing import Any, Optional

# Exceptions
from app.core.exceptions import ToolExecutionError, ToolNotFoundError

# Protocols
from app.core.protocols import ToolResult, ToolSpec

# Base Tool
from app.tools.base import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    """
    Central registry for tool management.

    Features:
    - Tool registration and discovery
    - Cached spec generation for performance
    - Safe tool execution with error handling
    - Provider-agnostic tool specifications

    Example:
        registry = ToolRegistry()
        registry.register(WeatherTool())
        registry.register(CurrencyTool())

        # Get all tools for LLM
        tools = registry.get_specs()

        # Execute a tool
        result = await registry.execute("weather", location="London")
    """

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool[Any]] = {}
        self._spec_cache: Optional[list[ToolSpec]] = None

    def register(self, tool: BaseTool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")

        self._tools[tool.name] = tool
        self._spec_cache = None
        logger.info(f"Registered tool: {tool.name}")

    def unregister(self, tool_name: str) -> None:
        if tool_name not in self._tools:
            raise ToolNotFoundError(tool_name)

        del self._tools[tool_name]
        self._spec_cache = None
        logger.info(f"Unregistered tool: {tool_name}")

    def get(self, tool_name: str) -> BaseTool[Any]:
        if tool_name not in self._tools:
            raise ToolNotFoundError(tool_name)
        return self._tools[tool_name]

    def get_all(self) -> list[BaseTool[Any]]:
        return list(self._tools.values())

    def get_tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def has_tool(self, tool_name: str) -> bool:
        """Check whether a tool name is registered."""
        return tool_name in self._tools

    def get_specs(self) -> list[ToolSpec]:
        """Return provider-agnostic tool specs (cached)."""
        if self._spec_cache is None:
            self._spec_cache = [tool.to_spec() for tool in self._tools.values()]
        return self._spec_cache

    async def execute(self, tool_name: str, **params: Any) -> ToolResult:
        tool = self.get(tool_name)

        logger.debug(f"Executing tool '{tool_name}' with params: {params}")

        try:
            result = await tool.execute(**params)
            logger.debug(
                f"Tool '{tool_name}' completed: success={result.success}, "
                f"time={result.execution_time_ms:.2f}ms"
            )
            return result

        except Exception as e:
            logger.error(f"Tool '{tool_name}' failed: {e}")
            raise ToolExecutionError(
                f"Tool execution failed: {e}",
                tool_name=tool_name,
                input_params=params,
                cause=e,
            ) from e

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, tool_name: str) -> bool:
        return self.has_tool(tool_name)

    def __iter__(self):
        return iter(self._tools.values())

    def __repr__(self) -> str:
        tools = ", ".join(self._tools.keys())
        return f"<ToolRegistry(tools=[{tools}])>"


def create_default_registry() -> ToolRegistry:
    from app.tools.company_info import CompanyInfoTool
    from app.tools.currency import CurrencyTool
    from app.tools.pdf_extractor import PDFImageExtractorTool
    from app.tools.weather import WeatherTool

    registry = ToolRegistry()
    registry.register(CompanyInfoTool())
    registry.register(WeatherTool())
    registry.register(CurrencyTool())
    registry.register(PDFImageExtractorTool())

    return registry
