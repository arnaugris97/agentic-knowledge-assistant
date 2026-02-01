from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, Generic, TypeVar
from uuid import uuid4

from pydantic import BaseModel, ValidationError

from app.core.exceptions import ToolExecutionError, ToolValidationError
from app.core.protocols import ToolResult

# Type variables for generic tool input model
InputT = TypeVar("InputT", bound=BaseModel)


class BaseTool(ABC, Generic[InputT]):
    """
    Abstract base class for all tools.

    Provides:
    - Automatic JSON Schema generation from Pydantic input model
    - Input validation with detailed error messages
    - Execution timing and tracing
    - Standardized error handling

    Example:
        class MyToolInput(BaseModel):
            query: str = Field(description="The search query")
            limit: int = Field(default=10, description="Max results")

        class MyTool(BaseTool[MyToolInput]):
            name = "my_tool"
            description = "Searches for something"
            input_model = MyToolInput

            async def _execute(self, params: MyToolInput) -> dict[str, Any]:
                return {"results": [...]}
    """

    name: str
    description: str
    input_model: type[InputT]

    def __init__(self) -> None:
        if not hasattr(self, "name") or not self.name:
            raise ValueError(f"{self.__class__.__name__} must define 'name' attribute")
        if not hasattr(self, "description") or not self.description:
            raise ValueError(
                f"{self.__class__.__name__} must define 'description' attribute"
            )
        if not hasattr(self, "input_model"):
            raise ValueError(
                f"{self.__class__.__name__} must define 'input_model' attribute"
            )

    def get_parameters_schema(self) -> dict[str, Any]:
        return self.input_model.model_json_schema()

    def to_spec(self):
        """Return provider-agnostic tool specification."""
        from app.core.protocols import ToolSpec

        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.get_parameters_schema(),
        )

    def validate_input(self, params: dict[str, Any]) -> InputT:
        try:
            return self.input_model.model_validate(params)
        except ValidationError as e:
            errors = [
                {
                    "field": ".".join(str(loc) for loc in err["loc"]),
                    "message": err["msg"],
                    "type": err["type"],
                }
                for err in e.errors()
            ]
            raise ToolValidationError(
                f"Invalid parameters for tool '{self.name}'",
                tool_name=self.name,
                validation_errors=errors,
            ) from e

    async def execute(self, **params: Any) -> ToolResult:
        start_time = time.perf_counter()
        source_id = str(uuid4())[:8]

        try:
            validated_params = self.validate_input(params)

            result_data = await self._execute(validated_params)

            execution_time = (time.perf_counter() - start_time) * 1000

            return ToolResult(
                success=True,
                data=result_data,
                error=None,
                source_name=self.name,
                source_description=self._get_source_description(
                    validated_params, result_data
                ),
                source_id=source_id,
                execution_time_ms=execution_time,
                timestamp=datetime.now(timezone.utc),
            )

        except ToolValidationError:
            # Re-raise validation errors
            raise

        except ToolExecutionError:
            # Re-raise tool execution errors
            raise

        except Exception as e:
            execution_time = (time.perf_counter() - start_time) * 1000

            return ToolResult(
                success=False,
                data=None,
                error=str(e),
                source_name=self.name,
                source_description=f"Error in {self.name}",
                source_id=source_id,
                execution_time_ms=execution_time,
                timestamp=datetime.now(timezone.utc),
            )

    @abstractmethod
    async def _execute(self, params: InputT) -> dict[str, Any]:
        """
        Execute the tool implementation.

        Must be implemented by subclasses.

        Args:
            params: Validated input parameters

        Returns:
            Dictionary containing the tool's output data

        Raises:
            ToolExecutionError: If execution fails
        """
        ...

    def _get_source_description(
        self,
        params: InputT,
        result: dict[str, Any],
    ) -> str:
        """
        Generate a human-readable source description for citations.

        Can be overridden by subclasses for custom descriptions.

        Args:
            params: The input parameters used
            result: The output result

        Returns:
            Human-readable description of the data source
        """
        return f"{self.name} tool"

    def get_llm_safe_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """
        Get an LLM-safe version of the tool result.

        By default, returns the full result. Tools that return large data
        (like base64 images/files) should override this to strip that data
        and prevent token overflow when sending results to the LLM.

        The full result is still preserved in the trace and API response.

        Args:
            result: The full tool result

        Returns:
            LLM-safe version of the result (may be stripped/summarized)
        """
        return result

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}(name='{self.name}')>"
