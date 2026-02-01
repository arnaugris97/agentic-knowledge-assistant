from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field, field_validator

# Exceptions
from app.core.exceptions import ToolExecutionError

# Base
from app.tools.base import BaseTool

logger = logging.getLogger(__name__)


class WeatherInput(BaseModel):
    location: str = Field(
        description="City name or location to get weather for (e.g., 'London', 'New York', 'Tokyo')"
    )
    target_date: str = Field(
        description=(
            "Date for the forecast in YYYY-MM-DD format. "
            "IMPORTANT: Before calling this tool, resolve relative dates like "
            "'tomorrow', 'next Monday', etc. to actual YYYY-MM-DD format. "
            "Use 'today' for current weather."
        )
    )

    @field_validator("target_date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        if v.lower() == "today":
            return date.today().isoformat()

        try:
            parsed_date = datetime.strptime(v, "%Y-%m-%d").date()
            today = date.today()
            days_diff = (parsed_date - today).days

            if days_diff < 0:
                raise ValueError("Cannot get weather for past dates")
            if days_diff > 14:
                raise ValueError("Forecast only available up to 14 days ahead")

            return v
        except ValueError as e:
            if "does not match format" in str(e) or "unconverted data" in str(e):
                raise ValueError(
                    f"Invalid date format: '{v}'. Use YYYY-MM-DD format or 'today'"
                )
            raise


class WeatherTool(BaseTool[WeatherInput]):
    """
    Weather forecast tool using Open-Meteo API.

    Features:
    - Geocoding: Automatically converts city names to coordinates
    - Multi-day forecasts: Up to 14 days ahead
    - Real-time data: Uses live Open-Meteo API (free, no key required)
    - Detailed metrics: Temperature, precipitation, humidity, wind

    The LLM should resolve relative dates (tomorrow, next week) before calling.
    """

    name = "weather_forecast"
    description = (
        "Get weather forecast for a specific location and date. "
        "IMPORTANT: Before calling this tool, you MUST resolve relative dates like "
        "'tomorrow', 'next week', 'this weekend' to actual YYYY-MM-DD format using "
        "the current date provided in the system message. "
        "Supports forecasts up to 14 days ahead. "
        "Returns temperature, precipitation chance, humidity, and conditions."
    )
    input_model = WeatherInput

    GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
    FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

    TIMEOUT = 10.0

    async def _execute(self, params: WeatherInput) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.TIMEOUT) as client:
            coords = await self._geocode_location(client, params.location)

            forecast = await self._get_forecast(
                client,
                coords["latitude"],
                coords["longitude"],
                coords["timezone"],
            )

            target_date = params.target_date
            weather_data = self._extract_date_forecast(forecast, target_date)

            return {
                "location": {
                    "name": coords["name"],
                    "country": coords["country"],
                    "latitude": coords["latitude"],
                    "longitude": coords["longitude"],
                },
                "date": target_date,
                "forecast": weather_data,
            }

    async def _geocode_location(
        self,
        client: httpx.AsyncClient,
        location: str,
    ) -> dict[str, Any]:
        try:
            response = await client.get(
                self.GEOCODING_URL,
                params={"name": location, "count": 1, "language": "en"},
            )
            response.raise_for_status()
            data = response.json()

            if not data.get("results"):
                raise ToolExecutionError(
                    f"Location not found: '{location}'. Try a more specific city name.",
                    tool_name=self.name,
                )

            result = data["results"][0]
            return {
                "name": result.get("name", location),
                "country": result.get("country", "Unknown"),
                "latitude": result["latitude"],
                "longitude": result["longitude"],
                "timezone": result.get("timezone", "UTC"),
            }

        except httpx.HTTPStatusError as e:
            raise ToolExecutionError(
                f"Geocoding API error: {e.response.status_code}",
                tool_name=self.name,
                cause=e,
            )
        except httpx.RequestError as e:
            raise ToolExecutionError(
                f"Network error during geocoding: {e}",
                tool_name=self.name,
                cause=e,
            )

    async def _get_forecast(
        self,
        client: httpx.AsyncClient,
        latitude: float,
        longitude: float,
        timezone: str,
    ) -> dict[str, Any]:
        try:
            response = await client.get(
                self.FORECAST_URL,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "daily": [
                        "temperature_2m_max",
                        "temperature_2m_min",
                        "precipitation_probability_max",
                        "precipitation_sum",
                        "weathercode",
                        "windspeed_10m_max",
                        "relative_humidity_2m_mean",
                    ],
                    "timezone": timezone,
                    "forecast_days": 14,
                },
            )
            response.raise_for_status()
            return response.json()

        except httpx.HTTPStatusError as e:
            raise ToolExecutionError(
                f"Weather API error: {e.response.status_code}",
                tool_name=self.name,
                cause=e,
            )
        except httpx.RequestError as e:
            raise ToolExecutionError(
                f"Network error fetching weather: {e}",
                tool_name=self.name,
                cause=e,
            )

    def _extract_date_forecast(
        self,
        forecast: dict[str, Any],
        target_date: str,
    ) -> dict[str, Any]:
        daily = forecast.get("daily", {})
        dates = daily.get("time", [])

        try:
            index = dates.index(target_date)
        except ValueError:
            available_range = f"{dates[0]} to {dates[-1]}" if dates else "unknown"
            raise ToolExecutionError(
                f"Date {target_date} not in forecast range ({available_range})",
                tool_name=self.name,
            )

        weather_code = daily.get("weathercode", [None])[index]

        return {
            "temperature": {
                "max_celsius": daily.get("temperature_2m_max", [None])[index],
                "min_celsius": daily.get("temperature_2m_min", [None])[index],
            },
            "precipitation": {
                "probability_percent": daily.get(
                    "precipitation_probability_max", [None]
                )[index],
                "amount_mm": daily.get("precipitation_sum", [None])[index],
            },
            "humidity_percent": daily.get("relative_humidity_2m_mean", [None])[index],
            "wind_speed_kmh": daily.get("windspeed_10m_max", [None])[index],
            "condition": self._weather_code_to_description(weather_code),
            "weather_code": weather_code,
        }

    def _weather_code_to_description(self, code: Optional[int]) -> str:
        if code is None:
            return "Unknown"

        # WMO Weather interpretation codes (WW)
        weather_codes = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Foggy",
            48: "Depositing rime fog",
            51: "Light drizzle",
            53: "Moderate drizzle",
            55: "Dense drizzle",
            61: "Slight rain",
            63: "Moderate rain",
            65: "Heavy rain",
            71: "Slight snow fall",
            73: "Moderate snow fall",
            75: "Heavy snow fall",
            77: "Snow grains",
            80: "Slight rain showers",
            81: "Moderate rain showers",
            82: "Violent rain showers",
            85: "Slight snow showers",
            86: "Heavy snow showers",
            95: "Thunderstorm",
            96: "Thunderstorm with slight hail",
            99: "Thunderstorm with heavy hail",
        }

        return weather_codes.get(code, f"Unknown (code: {code})")

    def _get_source_description(
        self,
        params: WeatherInput,
        result: dict[str, Any],
    ) -> str:
        location_name = result.get("location", {}).get("name", params.location)
        return f"Open-Meteo Weather API - forecast for {location_name} on {params.target_date}"
