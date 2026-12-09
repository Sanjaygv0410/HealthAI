import json
import os
from typing import Any, Dict, List, Optional, Tuple

from django.conf import settings
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field


class GeminiConfigurationError(Exception):
    """Raised when GEMINI_API_KEY or GEMINI_MODEL is missing or invalid."""


class GeminiExtractionError(Exception):
    """Raised when Gemini API fails, times out, rate-limits, or returns invalid output."""


class ReferenceRangeSchema(BaseModel):
    low: Optional[float] = Field(default=None, description="Lower bound of reference range, or null if absent.")
    high: Optional[float] = Field(default=None, description="Upper bound of reference range, or null if absent.")
    text: Optional[str] = Field(default=None, description="Exact printed reference range string, or null if absent.")


class ExtractedParameterSchema(BaseModel):
    name: str = Field(description="Laboratory parameter or test name.")
    value: Optional[float] = Field(default=None, description="Numeric patient measurement, or null if unreadable/non-numeric.")
    unit: Optional[str] = Field(default=None, description="Printed unit string, or null if absent. Never invent.")
    reference_range: Optional[ReferenceRangeSchema] = Field(
        default=None,
        description="Printed reference range for this test, or null if absent.",
    )
    flag: Optional[str] = Field(
        default=None,
        description="Printed flag ('normal', 'low', 'high', or 'unknown'). Leave 'unknown' if range is absent.",
    )
    page: Optional[int] = Field(default=1, description="1-based page number where this parameter appears.")
    confidence: str = Field(default="medium", description="Extraction confidence: 'high', 'medium', or 'low'.")
    source_text: Optional[str] = Field(default=None, description="Exact verbatim snippet from the document.")


class ExtractedReportSchema(BaseModel):
    document_type: str = Field(default="laboratory_report")
    patient_name: Optional[str] = Field(default=None, description="Only if explicitly printed; otherwise null.")
    report_date: Optional[str] = Field(default=None, description="Only if explicitly printed; otherwise null.")
    parameters: List[ExtractedParameterSchema] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


EXTRACTION_PROMPT = """
You are a precise medical laboratory document parser.
Inspect the attached medical laboratory report image(s) and extract ONLY the factual information visibly printed in the document.

Strict rules:
1. Identify laboratory test tables and extract each test's name, patient result value, unit, and printed reference range.
2. Distinguish clearly between the patient's measured value and the reference range limits.
3. NEVER invent, guess, or extrapolate missing values, missing units, missing reference ranges, or patient demographics. Use null when missing.
4. NEVER convert units; preserve the exact printed value and unit.
5. Do NOT classify a result as normal, low, or high if the printed reference range is missing—use "unknown".
6. Mark uncertain or blurry readings with confidence="low" and add an explanatory note in warnings.
7. Include the exact verbatim source_text snippet and 1-based page number for each extracted parameter.
8. Do NOT diagnose medical conditions or add clinical advice.
""".strip()


def _get_gemini_config() -> Tuple[str, str]:
    api_key = (getattr(settings, "GEMINI_API_KEY", "") or os.environ.get("GEMINI_API_KEY", "")).strip()
    model_name = (getattr(settings, "GEMINI_MODEL", "") or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")).strip()
    if not api_key:
        raise GeminiConfigurationError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in your .env file to enable Gemini Vision extraction."
        )
    if not model_name:
        raise GeminiConfigurationError("GEMINI_MODEL is not configured.")
    return api_key, model_name


def _sanitize_error_message(exc: Exception, api_key: str = "") -> str:
    msg = str(exc) or exc.__class__.__name__
    if api_key and api_key in msg:
        msg = msg.replace(api_key, "[REDACTED]")
    return msg


def create_gemini_client(timeout_ms: int = 60000) -> Tuple[genai.Client, str, str]:
    api_key, model_name = _get_gemini_config()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
    return client, model_name, api_key


def _call_gemini_multimodal(
    parts: List[types.Part],
    prompt: str,
    timeout_ms: int = 60000,
) -> Dict[str, Any]:
    client, model_name, api_key = create_gemini_client(timeout_ms=timeout_ms)
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=[prompt, *parts],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExtractedReportSchema,
                temperature=0.0,
            ),
        )
    except genai_errors.ClientError as exc:
        code = getattr(exc, "code", None)
        if code in (401, 403):
            raise GeminiConfigurationError(
                "Gemini API authentication failed. Please verify your GEMINI_API_KEY."
            ) from exc
        if code == 429:
            raise GeminiExtractionError(
                "Gemini API rate limit reached. Please wait a moment and try again."
            ) from exc
        raise GeminiExtractionError(
            f"Gemini API client error: {_sanitize_error_message(exc, api_key)}"
        ) from exc
    except genai_errors.ServerError as exc:
        raise GeminiExtractionError(
            f"Gemini service is temporarily unavailable: {_sanitize_error_message(exc, api_key)}"
        ) from exc
    except genai_errors.APIError as exc:
        raise GeminiExtractionError(
            f"Gemini API error: {_sanitize_error_message(exc, api_key)}"
        ) from exc
    except TimeoutError as exc:
        raise GeminiExtractionError("Gemini API request timed out.") from exc
    except Exception as exc:
        raise GeminiExtractionError(
            f"Unexpected error calling Gemini Vision: {_sanitize_error_message(exc, api_key)}"
        ) from exc

    parsed_obj = getattr(response, "parsed", None)
    if isinstance(parsed_obj, BaseModel):
        return parsed_obj.model_dump()

    raw_text = getattr(response, "text", None)
    if not raw_text or not isinstance(raw_text, str):
        raise GeminiExtractionError("Gemini returned an empty response.")

    try:
        decoded = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise GeminiExtractionError("Gemini returned invalid JSON.") from exc

    if not isinstance(decoded, dict):
        raise GeminiExtractionError("Gemini JSON response must be an object.")
    return decoded


def extract_from_image_bytes(
    image_bytes: bytes,
    mime_type: str,
    page: int = 1,
) -> Dict[str, Any]:
    """Extract structured laboratory parameters from a single image via Gemini Vision."""
    part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
    prompt = f"{EXTRACTION_PROMPT}\n\nThis image corresponds to page {page}."
    result = _call_gemini_multimodal([part], prompt)
    # Ensure default page number is populated if model omitted it
    for param in result.get("parameters", []) if isinstance(result.get("parameters"), list) else []:
        if isinstance(param, dict) and param.get("page") is None:
            param["page"] = page
    return result


def extract_from_pdf_pages(
    page_images: List[Tuple[int, bytes, str]],
) -> Dict[str, Any]:
    """Extract structured laboratory parameters from rendered scanned PDF page images."""
    if not page_images:
        raise GeminiExtractionError("No rendered PDF pages were provided for Gemini Vision extraction.")

    combined_parameters: List[Dict[str, Any]] = []
    combined_warnings: List[str] = []
    doc_type = "laboratory_report"
    patient_name: Optional[str] = None
    report_date: Optional[str] = None

    for page_num, img_bytes, mime_type in page_images:
        page_result = extract_from_image_bytes(img_bytes, mime_type=mime_type, page=page_num)
        if page_result.get("document_type"):
            doc_type = page_result["document_type"]
        if not patient_name and page_result.get("patient_name"):
            patient_name = page_result["patient_name"]
        if not report_date and page_result.get("report_date"):
            report_date = page_result["report_date"]

        for p in page_result.get("parameters", []) or []:
            if isinstance(p, dict):
                p["page"] = page_num
                combined_parameters.append(p)
        for w in page_result.get("warnings", []) or []:
            if isinstance(w, str) and w.strip():
                combined_warnings.append(w.strip())

    return {
        "document_type": doc_type,
        "patient_name": patient_name,
        "report_date": report_date,
        "parameters": combined_parameters,
        "warnings": list(dict.fromkeys(combined_warnings)),
    }
