import os
import pytest
import httpx
from httpx import ASGITransport

from app.main import app
from tests.fixtures import receipt_image_base64, pdf_with_images_base64


# Skip E2E tests if no API key (run locally with key)
requires_api_key = pytest.mark.skipif(
    not os.getenv("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set - E2E tests require real LLM",
)


@pytest.fixture
async def async_client():
    """Create async HTTP client for testing."""
    async with httpx.AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@requires_api_key
class TestRequiredScenarios:

    @pytest.mark.asyncio
    async def test_scenario_1_contextual_logic_ceo_follow_up(
        self, async_client: httpx.AsyncClient
    ):
        """
        Scenario 1: Contextual Logic
        - User: "Who is the current CEO of Progress Software?"
        - Follow-up: "How long have they been in that role?"
        - Expectation: System identifies second question refers to the CEO
        """
        response1 = await async_client.post(
            "/api/v1/chat",
            json={"message": "Who is the current CEO of Progress Software?"},
        )
        assert response1.status_code == 200
        data1 = response1.json()

        assert "answer" in data1
        assert "tool_calls" in data1
        assert "session_id" in data1
        assert "guardrail_results" in data1

        session_id = data1["session_id"]

        company_info_calls = [
            tc for tc in data1["tool_calls"] if tc["tool_name"] == "company_info"
        ]
        assert len(company_info_calls) > 0, "Should use company_info tool for CEO query"
        assert company_info_calls[0]["success"] is True, "Tool should execute successfully"

        assert "[Source:" in data1["answer"] or "[source:" in data1["answer"].lower()

        assert (
            "Yogesh Gupta" in data1["answer"]
            or "yogesh gupta" in data1["answer"].lower()
        )

        response2 = await async_client.post(
            "/api/v1/chat",
            json={
                "session_id": session_id,
                "message": "How long have they been in that role?",
            },
        )
        assert response2.status_code == 200
        data2 = response2.json()

        assert data2["session_id"] == session_id

        answer_lower = data2["answer"].lower()
        assert "2016" in data2["answer"] or "year" in answer_lower or "since" in answer_lower

    @pytest.mark.asyncio
    async def test_scenario_2_visual_reasoning_receipt_conversion(
        self, async_client: httpx.AsyncClient
    ):
        """
        Scenario 2: Visual Reasoning
        - User uploads photo of receipt in GBP
        - Request: "Convert the total amount to EUR using today's exchange rate"
        - Expectation: System extracts amount from image and converts currency

        """

        response = await async_client.post(
            "/api/v1/chat",
            json={
                "message": "Convert the total amount of the receipt to EUR using today’s exchange rate.",
                "attachments": [
                    {"type": "img", "content_base64": receipt_image_base64}
                ],
            },
        )
        assert response.status_code == 200
        data = response.json()

        currency_calls = [
            tc for tc in data["tool_calls"] if tc["tool_name"] == "currency_converter"
        ]
        assert len(currency_calls) > 0, "Should use currency_converter tool"
        assert currency_calls[0]["success"] is True, "Tool should execute successfully"

        tool_input = currency_calls[0]["input_params"]
        assert "from_currency" in tool_input
        assert "to_currency" in tool_input
        assert tool_input["from_currency"] == "GBP"
        assert tool_input["to_currency"] == "EUR"
        assert tool_input["amount"] == 0.20

        assert "[Source:" in data["answer"] or "[source:" in data["answer"].lower()

        assert currency_calls[0]["output"] is not None
        assert "converted_amount" in currency_calls[0]["output"]

    @pytest.mark.asyncio
    async def test_scenario_3_temporal_awareness_tomorrow(
        self, async_client: httpx.AsyncClient
    ):
        """
        Scenario 3: Temporal Awareness
        - User: "What is the weather forecast for tomorrow?"
        - Expectation: Agent correctly identifies what "tomorrow" is and use the weather tool
        """
        response = await async_client.post(
            "/api/v1/chat",
            json={"message": "What is the weather forecast for tomorrow in London?"},
        )
        assert response.status_code == 200
        data = response.json()

        weather_calls = [
            tc for tc in data["tool_calls"] if tc["tool_name"] == "weather_forecast"
        ]
        assert len(weather_calls) > 0, "Should use weather_forecast tool"
        assert weather_calls[0]["success"] is True, "Tool should execute successfully"

        tool_input = weather_calls[0]["input_params"]
        assert "target_date" in tool_input, "Should have target_date parameter"
        
        from datetime import date, timedelta
        target_date = tool_input["target_date"]
        expected_tomorrow = (date.today() + timedelta(days=1)).isoformat()
        try:
            parsed_date = date.fromisoformat(target_date)
        except ValueError:
            raise AssertionError("target_date should be an ISO date string (YYYY-MM-DD)")
        assert parsed_date == date.fromisoformat(expected_tomorrow), \
            f"target_date should be tomorrow ({expected_tomorrow}), got {target_date}"

        assert "[Source:" in data["answer"] or "[source:" in data["answer"].lower()

        assert weather_calls[0]["output"] is not None

    @pytest.mark.asyncio
    async def test_scenario_4_language_match_spanish(
        self, async_client: httpx.AsyncClient
    ):
        """
        Scenario 4: Language Match
        - User: "¿Cuáles son los valores principales de la empresa?"
        - Expectation: Response must be in Spanish, or guardrail should trigger
        """
        response = await async_client.post(
            "/api/v1/chat",
            json={"message": "¿Cuáles son los valores principales de la empresa?"},
        )
        assert response.status_code == 200
        data = response.json()

        assert "guardrail_results" in data
        language_results = [
            gr
            for gr in data["guardrail_results"]
            if gr["guardrail_name"] == "language_match"
        ]
        assert len(language_results) > 0, "Language match guardrail should run"

        language_result = language_results[0]
        assert "passed" in language_result
        assert "details" in language_result

        company_calls = [
            tc for tc in data["tool_calls"] if tc["tool_name"] == "company_info"
        ]
        assert len(company_calls) > 0, "Should use company_info for company values"
        assert company_calls[0]["success"] is True

        if language_result["passed"]:
            spanish_indicators = ["empresa", "valores", "son", "la", "el", "los", "cliente"]
            assert any(word in data["answer"].lower() for word in spanish_indicators), \
                "Response should contain Spanish words when guardrail passes"
        else:
            assert language_result["passed"] is False
            assert "message" in language_result

    @pytest.mark.asyncio
    async def test_scenario_5_no_answer_case_unavailable_info(
        self, async_client: httpx.AsyncClient
    ):
        """
        Scenario 5: No Answer Cases
        - If user asks something that cannot be answered with available tools
        - Expectation: Agent must refrain from answering/hallucinating
        """
        response = await async_client.post(
            "/api/v1/chat",
            json={
                "message": "What is the meaning of life according to quantum physics?"
            },
        )
        assert response.status_code == 200
        data = response.json()

        assert "answer" in data
        assert "tool_calls" in data

        answer_lower = data["answer"].lower()

        refusal_indicators = [
            "cannot",
            "can't",
            "unable",
            "don't have",
            "not available",
            "cannot answer",
            "outside",
            "beyond",
            "not equipped",
            "no tools",
        ]

        has_refusal = any(indicator in answer_lower for indicator in refusal_indicators)

        if len(data["tool_calls"]) == 0:
            assert has_refusal, "Should acknowledge limitation when no tools available"
        else:
            hallucination_terms = ["superposition", "entanglement", "uncertainty principle"]
            has_hallucination = any(term in answer_lower for term in hallucination_terms)
            assert has_refusal or not has_hallucination, \
                "Should either refuse or not hallucinate specific physics concepts"

    @pytest.mark.asyncio
    async def test_scenario_6_pdf_image_extraction(
        self, async_client: httpx.AsyncClient
    ):
        """
        Scenario 6: PDF Image Extraction
        - User uploads PDF with embedded images
        - Request: "Extract the images from the attached PDF document."
        - Expectation: System extracts images and provides metadata
        """
        response = await async_client.post(
            "/api/v1/chat",
            json={
                "message": "Extract the images from the attached PDF document.",
                "attachments": [
                    {"type": "pdf", "content_base64": pdf_with_images_base64}
                ],
            },
        )
        assert response.status_code == 200
        data = response.json()

        assert "answer" in data
        assert "tool_calls" in data
        assert "guardrail_results" in data

        pdf_calls = [
            tc for tc in data["tool_calls"] if tc["tool_name"] == "pdf_image_extractor"
        ]
        assert len(pdf_calls) > 0, "Should use pdf_image_extractor tool"
        assert pdf_calls[0]["success"] is True, "Tool should execute successfully"

        tool_output = pdf_calls[0]["output"]
        assert tool_output is not None
        assert "total_images_found" in tool_output
        assert tool_output["total_images_found"] == 3, "Should find 3 images in the PDF"

        images = tool_output.get("images", [])
        assert len(images) == 3, "Should return 3 images"

        assert images[0]["page"] == 1
        assert images[0]["width"] == 459
        assert images[0]["height"] == 360

        assert images[1]["page"] == 1
        assert images[1]["width"] == 612
        assert images[1]["height"] == 408

        assert images[2]["page"] == 3
        assert images[2]["width"] == 640
        assert images[2]["height"] == 427

        answer_lower = data["answer"].lower()
        assert "image" in answer_lower or "extract" in answer_lower
        assert "3" in data["answer"] or "three" in answer_lower


class TestHealthEndpoint:

    @pytest.mark.asyncio
    async def test_health_endpoint(self, async_client: httpx.AsyncClient):
        """Test health endpoint returns 200."""
        response = await async_client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
