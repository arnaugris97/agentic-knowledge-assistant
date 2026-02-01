# Agentic Knowledge Assistant

Production-grade FastAPI service that pairs a ReAct-style agent with tool orchestration, guardrails, and multimodal support.

## Setup and Run (API + Tests)

- **Prereqs**: Python 3.9+, OpenAI API key, optional Docker. Copy env template: `cp .env.example .env` and fill `OPENAI_API_KEY`.
- **Install**: `python -m venv venv && source venv/bin/activate && pip install -r requirements.txt` (or `make install`).
- **Run API**: `make run` (uvicorn on `0.0.0.0:8000`). Health: `GET /api/v1/health`. Chat: `POST /api/v1/chat` with `message`, optional `session_id`, `attachments`. API docs: `http://localhost:8000/docs`.
- **Docker**: `docker build -t agentic-assistant .` then `docker run --env-file .env -p 8000:8000 agentic-assistant`.
- **Tests**: run unit tests `make test-unit`; run integration tests `make test-integration`; run E2E tests with API key `OPENAI_API_KEY=... make test-e2e`; run all tests `make test`.

## Architecture (Brief)

- **API layer**: FastAPI in `app/main.py` + `app/api/*`; dependency factories wire ports to adapters.
- **Agent**: `AgentOrchestrator` (ReAct loop) builds prompts, executes tools, collects traces, and applies guardrails; capped iterations from settings.
- **Tools**: `BaseTool` + `ToolRegistry` in `app/tools`; specs cached for LLM tool calls; current tools: company info (mock), weather (Open-Meteo), currency (Frankfurter), PDF image extractor (PyMuPDF).
- **Ports/Adapters**: `app/ports` define LLM and session storage contracts; OpenAI adapter and in-memory session repo live under `app/adapters/*` as specific implementations.
- **Memory**: `ConversationMemory` trims history by token budget to keep recent context without overflow.
- **Guardrails**: `GuardrailPipeline` with language-match and citation validation; results surface in responses and tests.
- **Tracing**: `ToolExecutionRecord` records tool calls, timings, guardrail outcomes for tracing and tests.

## Design Reasoning and Trade-offs

### 1. Hexagonal Architecture (Ports & Adapters)

**Decision**: Abstract LLM and storage dependencies behind port interfaces ([app/ports/llm_client.py](app/ports/llm_client.py), [app/ports/session_repository.py](app/ports/session_repository.py)) with concrete adapters in [app/adapters/](app/adapters/).

**Rationale**: Enables swapping LLM providers (OpenAI → Anthropic → local models) or storage backends (in-memory → Redis → PostgreSQL) without modifying domain logic. Dependency injection via FastAPI [app/api/dependencies.py](app/api/dependencies.py) makes this explicit at runtime.

**Trade-off**: Additional abstraction layer adds boilerplate, but production systems inevitably need provider flexibility and testability via mocks.

### 2. Structure-Based Validation in Tests (No LLM-as-Judge)

**Decision**: E2E test assertions use deterministic checks (regex for citations, `langdetect` for language matching, direct tool execution verification) rather than LLM-based evaluation of response quality.

**Rationale**: Focuses evaluation on system behavior (tool selection, orchestration, guardrail compliance) instead of subjective answer quality. Avoids LLM-as-judge cost and development complexity given time constraints.

**Trade-off**: Cannot automatically assess semantic correctness or answer helpfulness. For production, consider adding LLM-based evaluations as offline quality metrics.

### 3. Resilience & Error Handling

**Decision**: Tool execution failures return structured errors to the LLM for retry/recovery ([app/agent/orchestrator.py](app/agent/orchestrator.py:288-324)), with a hard cap on agent iterations (configurable via `Settings.max_agent_iterations`).

**Rationale**: LLMs can often self-correct when given error context (e.g., invalid parameters, API timeouts). Iteration limits prevent infinite loops from malformed tool calls or reasoning errors.

**Trade-off**: Relies on the LLM's ability to interpret error messages, which varies by model capability. For production, automatic retries with delays could handle temporary API failures (not implemented due to scope).

### 4. Testing Strategy: Unit → Integration → E2E

**Decision**: Three-tier test pyramid—unit tests with mocked LLM responses ([tests/unit/](tests/unit/)), integration tests with real tools + mocked LLM ([tests/integration/](tests/integration/)), E2E tests with real LLM API calls ([tests/e2e/](tests/e2e/)).

**Rationale**: Unit tests ensure deterministic logic coverage (response parsing, guardrails, memory trimming). Integration tests validate tool orchestration without LLM cost/latency. E2E tests verify real-world behavior against assignment scenarios but are slow/nondeterministic.

**Trade-off**: E2E tests require API keys, incur costs, and may flake due to model stochasticity. Mitigation: run E2E separately (`make test-e2e`) and use low temperatures (0.0-0.1) for more consistent outputs. For production, add contract testing with fixed LLM response snapshots.

### 5. Token-Based Memory Truncation

**Decision**: Conversation history is trimmed using provider-specific token counting when exceeding `max_conversation_tokens` ([app/memory/conversation.py](app/memory/conversation.py:35-41)), preserving recent messages via a sliding window.

**Rationale**: Token limits are hard constraints for LLM APIs—exceeding them causes request failures. Equally important, tokens directly translate to API costs. Truncating oldest messages prevents context overflow while controlling per-request expenses and retaining immediate conversation state for follow-up queries.

**Trade-off**: Naive FIFO truncation loses long-term context. Production improvements: semantic compression (summarize old messages), hybrid retrieval (vector DB for old context), or conversation branching.

### 6. ReAct Loop Simplicity

**Decision**: Synchronous iteration loop (Reason → Act → Observe) without advanced patterns like chain-of-thought prompting or parallel tool execution ([app/agent/orchestrator.py](app/agent/orchestrator.py:115-148)).

**Rationale**: ReAct pattern is sufficient for assignment requirements and keeps orchestration logic readable. Sequential tool execution ensures deterministic traces for debugging.

**Trade-off**: No parallel tool calls (e.g., fetching weather + currency simultaneously), which would reduce latency for multi-tool queries. Future: support OpenAI's parallel tool calling via batch execution.

### 7. Tool Evaluation via Execution Traces

**Decision**: Every tool invocation is logged in [ExecutionTrace](app/core/protocols.py) with input/output/timing/error details, surfaced in API responses and test assertions.

**Rationale**: Observability is critical for debugging production issues. Traces enable analysis of which tools were called, parameter values, and failure modes without reproducing user sessions.

**Trade-off**: Increases response payload size. For production, traces could be async-logged to monitoring systems (DataDog, ...) rather than returned inline.

### 8. PDF Image Extraction: Two-Stage Base64 Filtering

**Decision**: The PDF image extractor tool ([app/tools/pdf_extractor.py](app/tools/pdf_extractor.py)) implements two separate mechanisms to prevent base64 data from reaching the LLM: (1) PDF attachments are stored separately and auto-injected only into tool call arguments ([app/agent/orchestrator.py](app/agent/orchestrator.py:321-329)), never included in conversation context, and (2) extracted image base64 data is stripped via `get_llm_safe_result()` ([app/tools/pdf_extractor.py](app/tools/pdf_extractor.py:149-168)) before tool results are sent back to the LLM, preserving only metadata (dimensions, format, page numbers).

**Rationale**: Base64-encoded PDFs and images consume massive token counts—a single PDF or high-resolution image can exceed 100K+ tokens. Sending this data to the LLM would cause: (a) immediate token limit failures, (b) exponential cost increases (potentially $10-50 per request), and (c) degraded reasoning performance as the context window fills with irrelevant binary data.

**Trade-off**: Adds complexity through dual filtering layers (attachment injection + result sanitization). However, this aligns with requirements, receive complete base64 image data in the API response's tool execution section for download/processing, while the conversational answer remains clean and readable without massive base64 strings interrupting the response text. Alternative approach of sending all base64 to the LLM would make responses unreadable and prohibitively expensive with no functional benefit for the extraction use case.

## How to Add a New Tool

- **Implement**: add `app/tools/<name>.py` subclassing `BaseTool`; define `name`, `description`, `input_model` (Pydantic schema), and async `_execute` returning a dict. Override `_get_source_description` if you want nicer citations.
- **Register**: import and register in `create_default_registry()` inside `app/tools/registry.py` or create a new registry with desired tools in `app/api/dependencies.py`. Registry specs are cached, so no other wiring needed.
- **Expose**: the FastAPI dependency `get_tool_registry` auto-injects the updated registry into the agent. No route changes required.
- **Test**: add unit tests under `tests/unit/` for input validation and happy-path execution; add integration/E2E coverage if the tool calls external services.
