from __future__ import annotations

import logging
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import APIRouter, HTTPException, status

# Dependencies
from app.api.dependencies import (
    OrchestratorDep,
    SettingsDep,
)

# Schemas
from app.api.schemas import (
    ChatRequest,
    ChatResponse,
    ErrorResponse,
    GuardrailResultSchema,
    HealthResponse,
    ToolCallRecord,
)

# Exceptions
from app.core.exceptions import AssistantError, LLMError

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad request"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
    summary="Send a message to the agent",
    description=(
        "Process a user message and return the agent's response with citations. "
        "Supports multimodal input with optional attachments (images or PDFs). "
        "All inside a session for context retention."
    ),
)
async def chat(
    request: ChatRequest,
    orchestrator: OrchestratorDep,
    settings: SettingsDep,
) -> ChatResponse:
    session_id = request.session_id or str(uuid4())

    try:

        result = await orchestrator.process_message(
            session_id=session_id,
            user_message=request.message,
            attachments=request.attachments
        )

        response = ChatResponse(
            answer=result.answer,
            tool_calls=[
                ToolCallRecord(
                    tool_name=tc.tool_name,
                    input_params=tc.input_params,
                    output=tc.output,
                    error=tc.error,
                    success=tc.success,
                    source_id=tc.source_id or "",
                    source_description=tc.source_description or "",
                )
                for tc in result.tool_calls
            ],
            session_id=session_id,
            detected_language=result.detected_language,
            guardrail_results=[
                GuardrailResultSchema(
                    passed=gr.passed,
                    guardrail_name=gr.guardrail_name,
                    message=gr.message,
                    details=gr.details,
                )
                for gr in result.guardrail_results
            ],
        )

        return response

    except LLMError as e:
        logger.error(f"LLM error: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=ErrorResponse(
                error_type="LLMError",
                message=str(e),
                details=e.details,
            ).model_dump(),
        )
    except AssistantError as e:
        logger.error(f"Assistant error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error_type=e.__class__.__name__,
                message=str(e),
                details=e.details,
            ).model_dump(),
        )
    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=ErrorResponse(
                error_type="InternalError",
                message="An unexpected error occurred",
                details={"error": str(e)} if settings.debug else {},
            ).model_dump(),
        )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
)
async def health_check() -> HealthResponse:
    from app import __version__

    return HealthResponse(
        status="healthy",
        version=__version__,
        timestamp=datetime.now(timezone.utc),
    )
