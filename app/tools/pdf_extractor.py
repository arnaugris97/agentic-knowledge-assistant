from __future__ import annotations

import base64
import logging
from typing import Any, Optional

from pydantic import BaseModel, Field

# Exceptions
from app.core.exceptions import ToolExecutionError

# Base
from app.tools.base import BaseTool

logger = logging.getLogger(__name__)


class PDFExtractInput(BaseModel):
    pdf_base64: Optional[str] = Field(
        default=None,
        description=(
            "Base64-encoded PDF content. "
            "When a PDF is attached to the conversation, this is automatically provided."
        ),
    )


class PDFImageExtractorTool(BaseTool[PDFExtractInput]):
    """
    PDF Image Extractor Tool.

    Extracts embedded images from base64-encoded PDF documents using PyMuPDF.

    Features:
    - Extracts actual embedded images (photos, charts, diagrams)
    - Returns image metadata (dimensions, format, page) and base64 data
    - Handles corrupted PDFs gracefully
    """

    name = "pdf_image_extractor"
    description = (
        "Extracts embedded images from PDF documents. "
        "When a PDF is attached to the conversation, call this tool to extract images. "
        "The PDF content is automatically provided - no need to pass pdf_base64 parameter. "
        "Returns actual embedded images (photos, charts, diagrams). "
        "Returns image metadata (dimensions, format, page) and base64-encoded image data."
    )
    input_model = PDFExtractInput

    async def _execute(self, params: PDFExtractInput) -> dict[str, Any]:
        try:
            import fitz  # PyMuPDF
        except ImportError as e:
            raise ToolExecutionError(
                "PyMuPDF is not installed. Install with: pip install PyMuPDF",
                tool_name=self.name,
                cause=e,
            )

        doc = None
        try:
            if not params.pdf_base64:
                raise ToolExecutionError(
                    "No PDF content provided. Ensure a PDF is attached to the conversation.",
                    tool_name=self.name,
                )

            try:
                pdf_bytes = base64.b64decode(params.pdf_base64)
            except Exception as e:
                raise ToolExecutionError(
                    "Invalid base64-encoded PDF content",
                    tool_name=self.name,
                    cause=e,
                )

            doc = fitz.open(stream=pdf_bytes, filetype="pdf")

            images = self._extract_images(doc)

            return {
                "total_pages": len(doc),
                "total_images_found": len(images),
                "images": images,
            }

        except fitz.FileDataError as e:
            raise ToolExecutionError(
                "Invalid or corrupted PDF file",
                tool_name=self.name,
                cause=e,
            )
        except Exception as e:
            if isinstance(e, ToolExecutionError):
                raise
            raise ToolExecutionError(
                f"Failed to process PDF: {str(e)}",
                tool_name=self.name,
                cause=e,
            )
        finally:
            if doc:
                doc.close()

    def _extract_images(self, doc: Any) -> list[dict[str, Any]]:
        images = []

        for page_num in range(len(doc)):
            page = doc[page_num]
            image_list = page.get_images(full=True)

            for img_index, img_info in enumerate(image_list):
                try:
                    xref = img_info[0]
                    base_image = doc.extract_image(xref)

                    if not base_image:
                        continue

                    image_data: dict[str, Any] = {
                        "page": page_num + 1,
                        "index": img_index,
                        "width": base_image["width"],
                        "height": base_image["height"],
                        "format": base_image["ext"],
                        "size_bytes": len(base_image["image"]),
                        "base64": base64.b64encode(base_image["image"]).decode("utf-8"),
                    }

                    images.append(image_data)

                except Exception as e:
                    logger.warning(
                        f"Failed to extract image {img_index} from page {page_num + 1}: {e}"
                    )
                    continue

        return images

    def _get_source_description(
        self,
        params: PDFExtractInput,
        result: dict[str, Any],
    ) -> str:
        total_images = result.get("total_images_found", 0)
        total_pages = result.get("total_pages", 0)
        return f"PyMuPDF Image Extractor - extracted {total_images} image{'s' if total_images != 1 else ''} from {total_pages} page{'s' if total_pages != 1 else ''} of attached PDF"

    def get_llm_safe_result(self, result: dict[str, Any]) -> dict[str, Any]:
        """
        Strip base64 image data from results to prevent token overflow.

        The LLM only needs metadata (dimensions, format, etc.) to answer user questions.
        The full base64 data is preserved in the trace and API response for the user.
        """
        safe_result = result.copy()

        if "images" in safe_result and isinstance(safe_result["images"], list):
            safe_result["images"] = [
                {k: v for k, v in img.items() if k != "base64"}
                for img in safe_result["images"]
            ]
            safe_result["note"] = (
                "Image base64 data omitted from this response to conserve tokens. "
                "Full image data is available in the API response for the user, don't provide any base64 data."
            )

        return safe_result
