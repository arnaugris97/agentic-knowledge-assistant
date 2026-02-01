from __future__ import annotations

import logging
from typing import Any, Optional

# Langdetect library for language detection
from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException

# Protocols
from app.core.protocols import GuardrailResult

# Base guardrail class
from app.guardrails.base import BaseGuardrail

logger = logging.getLogger(__name__)

DetectorFactory.seed = 42


class LanguageMatchGuardrail(BaseGuardrail):
    """
    Guardrail that validates response language matches query language.

    Uses langdetect for language detection.
    """

    LANGUAGE_NAMES = {
        "en": "English",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "it": "Italian",
        "pt": "Portuguese",
        "nl": "Dutch",
        "pl": "Polish",
        "ru": "Russian",
        "ja": "Japanese",
        "ko": "Korean",
        "zh-cn": "Chinese (Simplified)",
        "zh-tw": "Chinese (Traditional)",
        "ar": "Arabic",
        "hi": "Hindi",
        "tr": "Turkish",
        "vi": "Vietnamese",
        "th": "Thai",
        "sv": "Swedish",
        "da": "Danish",
        "no": "Norwegian",
        "fi": "Finnish",
        "cs": "Czech",
        "el": "Greek",
        "he": "Hebrew",
        "id": "Indonesian",
        "ms": "Malay",
        "ro": "Romanian",
        "hu": "Hungarian",
        "uk": "Ukrainian",
        "ca": "Catalan",
    }

    # Minimum text length for reliable detection
    MIN_TEXT_LENGTH = 20

    @property
    def name(self) -> str:
        return "language_match"

    def detect_language(self, text: str) -> str:
        if not text or len(text.strip()) < self.MIN_TEXT_LENGTH:
            return "en"

        try:
            detected = detect(text)
            return detected.lower()
        except LangDetectException:
            logger.warning(f"Could not detect language for text: {text[:50]}...")
            return "en"

    def get_language_name(self, code: str) -> str:
        base_code = code.split("-")[0]
        return self.LANGUAGE_NAMES.get(code, self.LANGUAGE_NAMES.get(base_code, code))

    async def validate(
        self,
        query: str,
        response: str,
        context: Optional[dict[str, Any]] = None,
    ) -> GuardrailResult:
        query_lang = self.detect_language(query)
        response_lang = self.detect_language(response)

        query_base = query_lang.split("-")[0]
        response_base = response_lang.split("-")[0]

        is_match = query_base == response_base
        query_lang_name = self.get_language_name(query_lang)
        response_lang_name = self.get_language_name(response_lang)

        details = {
            "query_language": query_lang,
            "query_language_name": query_lang_name,
            "response_language": response_lang,
            "response_language_name": response_lang_name,
        }

        if is_match:
            return GuardrailResult(
                passed=True,
                guardrail_name=self.name,
                message=f"Language match: {self.get_language_name(query_lang)}",
                details=details,
            )
        else:
            return GuardrailResult(
                passed=False,
                guardrail_name=self.name,
                message=(
                    f"Language mismatch: query in {query_lang_name}, "
                    f"response in {response_lang_name}"
                ),
                details=details,
            )
