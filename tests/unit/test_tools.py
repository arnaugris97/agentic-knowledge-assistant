import pytest
import asyncio
from datetime import date, timedelta
from pydantic import BaseModel, Field

from app.tools.company_info import CompanyInfoTool
from app.tools.weather import WeatherTool
from app.tools.currency import CurrencyTool
from app.tools.pdf_extractor import PDFImageExtractorTool
from app.tools.registry import ToolRegistry
from app.tools.base import BaseTool
from app.core.exceptions import ToolNotFoundError
from tests.fixtures import pdf_with_images_base64


class TestCompanyInfoTool:
    """Test company info tool (CEO queries for contextual logic scenario)."""

    @pytest.mark.asyncio
    async def test_get_ceo_info(self):
        """Return CEO information."""
        tool = CompanyInfoTool()
        result = await tool.execute(
            query_type="ceo",
            company_name="Progress Software",
        )

        assert result.success is True
        assert result.data["data"]["name"] == "Yogesh Gupta"
        assert result.source_name == "company_info"

    @pytest.mark.asyncio
    async def test_get_company_values(self):
        """Return company values."""
        tool = CompanyInfoTool()
        result = await tool.execute(
            query_type="values",
            company_name="Progress Software",
        )

        assert result.success is True
        values = result.data["data"]
        assert isinstance(values, list)
        assert len(values) == 5

    @pytest.mark.asyncio
    async def test_invalid_query_type(self):
        """Reject invalid query types with validation error."""
        from app.core.exceptions import ToolValidationError

        tool = CompanyInfoTool()

        with pytest.raises(ToolValidationError):
            await tool.execute(
                query_type="invalid_type",
                company_name="Progress Software",
            )


class TestWeatherTool:
    """Test weather tool (temporal awareness scenario with 'tomorrow' resolution)."""

    @pytest.mark.asyncio
    async def test_get_weather_forecast(self):
        """Return weather forecast for future dates."""
        tool = WeatherTool()
        tomorrow = (date.today() + timedelta(days=1)).isoformat()

        result = await tool.execute(
            location="London",
            target_date=tomorrow,
        )

        assert result.success is True
        assert "forecast" in result.data
        assert result.source_name == "weather_forecast"

    @pytest.mark.asyncio
    async def test_weather_accepts_today_keyword(self):
        """Accept 'today' keyword and resolve to current date."""
        tool = WeatherTool()

        result = await tool.execute(
            location="London",
            target_date="today",
        )

        assert result.success is True
        assert result.data["date"] == date.today().isoformat()

    @pytest.mark.asyncio
    async def test_weather_invalid_date(self):
        """Reject malformed dates with validation error."""
        from app.core.exceptions import ToolValidationError

        tool = WeatherTool()

        with pytest.raises(ToolValidationError):
            await tool.execute(
                location="London",
                target_date="invalid-date",
            )


class TestCurrencyTool:
    """Test currency converter (visual reasoning scenario with receipt conversion)."""

    @pytest.mark.asyncio
    async def test_convert_currency(self):
        """Convert between currencies."""
        tool = CurrencyTool()

        result = await tool.execute(
            amount=100.0,
            from_currency="GBP",
            to_currency="EUR",
        )

        assert result.success is True
        assert "converted_amount" in result.data
        assert "exchange_rate" in result.data
        assert result.source_name == "currency_converter"

    @pytest.mark.asyncio
    async def test_currency_same_currency(self):
        """Handle same-currency conversion (1:1 rate)."""
        tool = CurrencyTool()

        result = await tool.execute(
            amount=100.0,
            from_currency="USD",
            to_currency="USD",
        )

        assert result.success is True
        assert result.data["converted_amount"] == 100.0
        assert result.data["exchange_rate"] == 1.0

    @pytest.mark.asyncio
    async def test_currency_invalid_currency(self):
        """Reject invalid currency codes."""
        from app.core.exceptions import ToolExecutionError

        tool = CurrencyTool()

        with pytest.raises(ToolExecutionError):
            await tool.execute(
                amount=100.0,
                from_currency="INVALID",
                to_currency="EUR",
            )


class TestToolRegistry:
    """Test tool registry for discovery and execution."""

    def test_register_and_get_tool(self):
        """Register and retrieve tools by name."""
        registry = ToolRegistry()
        tool = CompanyInfoTool()
        registry.register(tool)
        retrieved = registry.get("company_info")
        assert retrieved is tool

    def test_get_nonexistent_tool_raises_error(self):
        """Raise error for non-existent tools."""
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError):
            registry.get("nonexistent_tool")

    def test_list_tool_schemas(self, tool_registry: ToolRegistry):
        """Provide tool schemas for LLM."""
        specs = tool_registry.get_specs()
        assert len(specs) == 3
        assert all(hasattr(spec, "name") for spec in specs)
        assert all(hasattr(spec, "parameters") for spec in specs)

    @pytest.mark.asyncio
    async def test_execute_tool_through_registry(self, tool_registry: ToolRegistry):
        """Execute tools by name through registry."""
        result = await tool_registry.execute(
            "company_info",
            query_type="ceo",
            company_name="Progress Software",
        )
        assert result.success is True
        assert result.source_name == "company_info"


class TestToolTimeout:
    """Test tool timeout handling for resilience."""

    @pytest.mark.asyncio
    async def test_slow_tool_can_be_cancelled(self):
        """Cancel slow tool execution with timeout."""

        class SlowToolInput(BaseModel):
            delay: float = Field(description="Delay in seconds")

        class SlowTool(BaseTool[SlowToolInput]):
            name = "slow_tool"
            description = "Simulates slow execution"
            input_model = SlowToolInput

            async def _execute(self, params: SlowToolInput) -> dict:
                await asyncio.sleep(params.delay)
                return {"completed": True}

        tool = SlowTool()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(tool.execute(delay=5.0), timeout=0.1)

    @pytest.mark.asyncio
    async def test_fast_tool_completes_within_timeout(self):
        """Fast tools complete normally within timeout."""

        class FastToolInput(BaseModel):
            value: int = Field(description="A value")

        class FastTool(BaseTool[FastToolInput]):
            name = "fast_tool"
            description = "Executes quickly"
            input_model = FastToolInput

            async def _execute(self, params: FastToolInput) -> dict:
                return {"value": params.value * 2}

        tool = FastTool()
        result = await asyncio.wait_for(tool.execute(value=5), timeout=1.0)

        assert result.success is True
        assert result.data["value"] == 10


class TestPDFImageExtractorTool:
    """Test PDF image extractor tool."""

    @pytest.mark.asyncio
    async def test_extract_images_from_pdf(self):
        """Extract images from valid PDF."""
        tool = PDFImageExtractorTool()

        result = await tool.execute(pdf_base64=pdf_with_images_base64)

        assert result.success is True
        assert result.data["total_pages"] == 3
        assert result.data["total_images_found"] == 3
        assert len(result.data["images"]) == 3

        assert result.data["images"][0]["page"] == 1
        assert result.data["images"][0]["width"] == 459
        assert result.data["images"][0]["height"] == 360
        assert "base64" in result.data["images"][0]

        assert result.data["images"][1]["page"] == 1
        assert result.data["images"][1]["width"] == 612
        assert result.data["images"][1]["height"] == 408

        assert result.data["images"][2]["page"] == 3
        assert result.data["images"][2]["width"] == 640
        assert result.data["images"][2]["height"] == 427

    @pytest.mark.asyncio
    async def test_missing_pdf_content(self):
        """Reject execution when no PDF content provided."""
        from app.core.exceptions import ToolExecutionError

        tool = PDFImageExtractorTool()

        with pytest.raises(ToolExecutionError):
            await tool.execute()

    @pytest.mark.asyncio
    async def test_invalid_base64(self):
        """Reject invalid base64-encoded content."""
        from app.core.exceptions import ToolExecutionError

        tool = PDFImageExtractorTool()

        with pytest.raises(ToolExecutionError):
            await tool.execute(pdf_base64="not-valid-base64!!!")

    @pytest.mark.asyncio
    async def test_llm_safe_result_strips_base64(self):
        """Strip base64 data from LLM-facing results."""
        tool = PDFImageExtractorTool()

        result = await tool.execute(pdf_base64=pdf_with_images_base64)
        llm_safe = tool.get_llm_safe_result(result.data)

        assert "images" in llm_safe
        assert len(llm_safe["images"]) == 3
        assert "base64" not in llm_safe["images"][0]
        assert "base64" not in llm_safe["images"][1]
        assert "base64" not in llm_safe["images"][2]
        assert "note" in llm_safe
        assert llm_safe["images"][0]["width"] == 459
        assert llm_safe["images"][1]["width"] == 612
        assert llm_safe["images"][2]["width"] == 640
