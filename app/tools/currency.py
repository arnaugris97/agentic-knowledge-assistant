from __future__ import annotations

import logging
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

# Exceptions
from app.core.exceptions import ToolExecutionError

# Base
from app.tools.base import BaseTool

logger = logging.getLogger(__name__)


class CurrencyInput(BaseModel):
    amount: float = Field(
        gt=0,
        description="Amount to convert (must be positive)",
    )
    from_currency: str = Field(
        description="Source currency code (e.g., 'GBP', 'USD', 'EUR')",
    )
    to_currency: str = Field(
        description="Target currency code (e.g., 'EUR', 'USD', 'GBP')",
    )

    @field_validator("from_currency", "to_currency")
    @classmethod
    def validate_currency_code(cls, v: str) -> str:
        """Normalize currency codes to uppercase."""
        return v.upper().strip()


class CurrencyTool(BaseTool[CurrencyInput]):
    """
    Currency conversion tool using the Frankfurter API.

    Features:
    - Real-time exchange rates from European Central Bank
    - Supports 30+ major currencies
    - Free API, no key required
    - Precise decimal calculations

    Supported currencies include: EUR, USD, GBP, JPY, CHF, CAD, AUD, NZD,
    CNY, INR, MXN, BRL, ZAR, and more.
    """

    name = "currency_converter"
    description = (
        "Converts monetary amounts between currencies using current exchange rates. "
        "Supports major world currencies including: USD, EUR, GBP, JPY, CHF, CAD, AUD, "
        "CNY, INR, and 20+ others. Uses real-time ECB (European Central Bank) rates. "
        "Returns the converted amount, exchange rate, and timestamp."
    )
    input_model = CurrencyInput

    API_URL = "https://api.frankfurter.app/latest"

    TIMEOUT = 10.0

    FALLBACK_RATES: dict[str, float] = {
        "EUR": 1.0,
        "USD": 1.08,
        "GBP": 0.86,
        "JPY": 162.5,
        "CHF": 0.94,
        "CAD": 1.47,
        "AUD": 1.65,
        "CNY": 7.82,
        "INR": 90.5,
    }

    async def _execute(self, params: CurrencyInput) -> dict[str, Any]:
        from_curr = params.from_currency
        to_curr = params.to_currency

        if from_curr == to_curr:
            return {
                "original_amount": params.amount,
                "original_currency": from_curr,
                "converted_amount": params.amount,
                "target_currency": to_curr,
                "exchange_rate": 1.0,
                "rate_date": date.today().isoformat(),
                "note": "Same currency - no conversion needed",
            }

        try:
            rate_data = await self._fetch_exchange_rate(from_curr, to_curr)
            rate = rate_data["rate"]
            rate_date = rate_data["date"]
            source = "European Central Bank via Frankfurter API"
        except Exception as e:
            logger.warning(f"API call failed, using fallback rates: {e}")
            rate = self._calculate_fallback_rate(from_curr, to_curr)
            rate_date = date.today().isoformat()
            source = "Fallback rates (API unavailable)"

        amount_decimal = Decimal(str(params.amount))
        rate_decimal = Decimal(str(rate))
        converted = amount_decimal * rate_decimal
        converted_rounded = float(
            converted.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        )

        return {
            "original_amount": params.amount,
            "original_currency": from_curr,
            "converted_amount": converted_rounded,
            "target_currency": to_curr,
            "exchange_rate": round(rate, 6),
            "rate_date": rate_date,
            "source": source,
        }

    async def _fetch_exchange_rate(
        self,
        from_currency: str,
        to_currency: str,
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.TIMEOUT) as client:
            try:
                response = await client.get(
                    self.API_URL,
                    params={
                        "from": from_currency,
                        "to": to_currency,
                    },
                )
                response.raise_for_status()
                data = response.json()

                if to_currency not in data.get("rates", {}):
                    raise ToolExecutionError(
                        f"Currency '{to_currency}' not supported or rate unavailable",
                        tool_name=self.name,
                    )

                return {
                    "rate": data["rates"][to_currency],
                    "date": data.get("date", date.today().isoformat()),
                }

            except httpx.HTTPStatusError as e:
                if e.response.status_code == 404:
                    raise ToolExecutionError(
                        f"Unsupported currency code: '{from_currency}' or '{to_currency}'",
                        tool_name=self.name,
                    )
                raise ToolExecutionError(
                    f"Currency API error: {e.response.status_code}",
                    tool_name=self.name,
                    cause=e,
                )
            except httpx.RequestError as e:
                raise ToolExecutionError(
                    f"Network error fetching exchange rate: {e}",
                    tool_name=self.name,
                    cause=e,
                )

    def _calculate_fallback_rate(
        self,
        from_currency: str,
        to_currency: str,
    ) -> float:
        if from_currency not in self.FALLBACK_RATES:
            raise ToolExecutionError(
                f"Unsupported currency: '{from_currency}'",
                tool_name=self.name,
            )
        if to_currency not in self.FALLBACK_RATES:
            raise ToolExecutionError(
                f"Unsupported currency: '{to_currency}'",
                tool_name=self.name,
            )

        from_rate = self.FALLBACK_RATES[from_currency]
        to_rate = self.FALLBACK_RATES[to_currency]

        return to_rate / from_rate

    def _get_source_description(
        self,
        params: CurrencyInput,
        result: dict[str, Any],
    ) -> str:
        rate_date = result.get("rate_date", "current")
        source = result.get("source", "Exchange Rate API")
        return (
            f"{source} - {params.from_currency}/{params.to_currency} "
            f"rate as of {rate_date}"
        )
