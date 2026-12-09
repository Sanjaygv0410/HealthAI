import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pypdfium2 as pdfium
from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone
from PIL import Image, UnidentifiedImageError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from aura.models import Report

from .gemini_service import (
    GeminiConfigurationError,
    GeminiExtractionError,
    extract_from_image_bytes,
    extract_from_pdf_pages,
)
from .medical_data_validator import ValidationOutcome, validate_extracted_payload

MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}
MAX_DIGITAL_PDF_PAGES = 20
MAX_VISION_PAGES = 5
MIN_EXTRACTABLE_TEXT_CHARS = 30

EXPECTED_IMAGE_FORMATS = {
    "png": {"PNG"},
    "jpg": {"JPEG"},
    "jpeg": {"JPEG"},
}

METADATA_PREFIXES = (
    "patient",
    "name",
    "age",
    "sex",
    "gender",
    "dob",
    "date",
    "report date",
    "collected",
    "printed",
    "page",
    "phone",
    "fax",
    "id",
    "mrn",
    "lab",
    "laboratory",
    "address",
    "doctor",
    "physician",
    "clinician",
    "specimen",
    "sample id",
    "test name",
    "parameter",
    "reference",
)

# Matches patterns like:
# "Hemoglobin: 13.5 g/dL (12.0 - 16.0)"
# "Vitamin D (25-OH)   16 ng/mL   20 - 50"
# "Cholesterol, Total: 210 mg/dL (< 200)"
# "Calcium: 9.4 mg/dL"
LAB_LINE_RE = re.compile(
    r"^\s*(?P<name>[A-Za-z][A-Za-z0-9\s\-\(\)/,\.%]{1,55}?)"
    r"(?:\s*:\s*|\s+|\t+)"
    r"(?P<value>-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)"
    r"(?:\s+(?P<unit>(?:10\^\d+/[A-Za-zµμ]+|/?[A-Za-z%µμ][A-Za-z0-9%µμ/\.\-\^\*]{0,25})))?"
    r"(?:\s+(?P<tail>.*))?$"
)

RANGE_NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
RANGE_PAIR_RE = re.compile(
    rf"(?:ref(?:erence)?(?:\s*range)?\s*:?\s*)?[\(\[]?\s*(?P<low>{RANGE_NUMBER})\s*(?:-|–|—|to)\s*(?P<high>{RANGE_NUMBER})\s*[\)\]]?",
    re.IGNORECASE,
)
RANGE_UPPER_RE = re.compile(
    rf"[\(\[]?\s*(?:<|<=|≤|up\s*to|below|under|less\s+than)\s*(?P<high>{RANGE_NUMBER})\s*[\)\]]?",
    re.IGNORECASE,
)
RANGE_LOWER_RE = re.compile(
    rf"[\(\[]?\s*(?:>|>=|≥|above|over|greater\s+than)\s*(?P<low>{RANGE_NUMBER})\s*[\)\]]?",
    re.IGNORECASE,
)


class ReportValidationError(Exception):
    """Raised when an uploaded report fails size, format, or content validation."""


class PDFExtractionError(Exception):
    """Raised when a PDF cannot be read (encrypted, malformed, or empty)."""


@dataclass
class ReportProcessingResult:
    report: Report
    extracted: bool
    extraction_status: str
    extraction_method: str
    message: str
    warnings: List[str] = field(default_factory=list)
    error: str = ""
    unextracted_fields: List[str] = field(default_factory=list)


def _reset_file_pointer(uploaded_file: Any, position: int = 0) -> None:
    try:
        uploaded_file.seek(position)
    except Exception:
        pass


def _validate_pdf_content(uploaded_file: Any) -> None:
    """Verify PDF signature without trusting extension alone."""
    _reset_file_pointer(uploaded_file, 0)
    header = uploaded_file.read(1024)
    _reset_file_pointer(uploaded_file, 0)

    if not header:
        raise ReportValidationError("The uploaded PDF file is empty.")

    stripped = header.lstrip(b"\xef\xbb\xbf \t\r\n")
    if not stripped.startswith(b"%PDF-"):
        raise ReportValidationError(
            "Invalid PDF content. The file does not appear to be a valid PDF document."
        )


def _validate_image_content(uploaded_file: Any, ext: str) -> None:
    """Verify image integrity and actual format using Pillow."""
    _reset_file_pointer(uploaded_file, 0)
    try:
        with Image.open(uploaded_file) as img:
            actual_format = (img.format or "").upper()
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        _reset_file_pointer(uploaded_file, 0)
        raise ReportValidationError(
            "Malformed or unreadable image file. Please upload a valid PNG, JPG, or JPEG image."
        ) from exc
    finally:
        _reset_file_pointer(uploaded_file, 0)

    expected = EXPECTED_IMAGE_FORMATS.get(ext, set())
    if actual_format not in expected:
        raise ReportValidationError(
            f"File content ({actual_format or 'unknown'}) does not match the '.{ext}' extension."
        )


def validate_uploaded_file(uploaded_file: Any) -> str:
    """
    Validate presence, file size (<= 10 MB), extension, and actual file content.
    Returns the normalized lowercase extension.
    """
    if uploaded_file is None:
        raise ReportValidationError("No file was provided. Please select a PDF, PNG, JPG, or JPEG file.")

    filename = getattr(uploaded_file, "name", "") or ""
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ReportValidationError(
            "Unsupported file format. Only PDF, PNG, JPG, and JPEG files are allowed."
        )

    size = getattr(uploaded_file, "size", None)
    if size is None:
        _reset_file_pointer(uploaded_file, 0)
        data = uploaded_file.read()
        size = len(data)
        _reset_file_pointer(uploaded_file, 0)

    if size <= 0:
        raise ReportValidationError("The uploaded file is empty and cannot be processed.")

    if size > MAX_UPLOAD_SIZE_BYTES:
        raise ReportValidationError(
            f"File size ({size / (1024 * 1024):.1f} MB) exceeds the 10 MB maximum limit."
        )

    if ext == "pdf":
        _validate_pdf_content(uploaded_file)
    else:
        _validate_image_content(uploaded_file, ext)

    return ext


def calc_health_score_from_parameters(parameters: List[Dict[str, Any]]) -> float:
    """Transparent numeric score based solely on verified parameters with valid ranges."""
    if not parameters:
        return 0.0
    score = 100
    scored_any = False
    for param in parameters:
        val = param.get("value")
        ref = param.get("reference_range") or {}
        low = ref.get("low")
        high = ref.get("high")
        if val is None or (low is None and high is None):
            continue
        scored_any = True
        if low is not None and val < low:
            score -= int(((low - val) / max(1.0, abs(low))) * 18)
        elif high is not None and val > high:
            score -= int(((val - high) / max(1.0, abs(high))) * 18)
    if not scored_any:
        return 0.0
    return float(max(10, score))


def extract_text_from_pdf(file_path: str) -> Tuple[List[Tuple[int, str]], int, List[str]]:
    """
    Extract embedded text page-by-page using pypdf.
    Returns (pages_text, total_pages, warnings).
    """
    warnings: List[str] = []
    try:
        reader = PdfReader(file_path)
    except (PdfReadError, OSError, ValueError, Exception) as exc:
        raise PDFExtractionError("Malformed or unreadable PDF document.") from exc

    if reader.is_encrypted:
        try:
            decrypt_status = reader.decrypt("")
        except Exception as exc:
            raise PDFExtractionError("PDF document is encrypted and cannot be read.") from exc
        if decrypt_status == 0:
            raise PDFExtractionError("PDF document is password-protected and cannot be read.")

    try:
        total_pages = len(reader.pages)
    except Exception as exc:
        raise PDFExtractionError("Unable to inspect PDF pages; document may be malformed.") from exc

    if total_pages == 0:
        raise PDFExtractionError("PDF document contains zero pages.")

    pages_to_read = min(total_pages, MAX_DIGITAL_PDF_PAGES)
    if total_pages > MAX_DIGITAL_PDF_PAGES:
        warnings.append(
            f"PDF has {total_pages} pages; only the first {MAX_DIGITAL_PDF_PAGES} pages were processed."
        )

    pages_text: List[Tuple[int, str]] = []
    for idx in range(pages_to_read):
        try:
            text = reader.pages[idx].extract_text() or ""
        except Exception:
            text = ""
            warnings.append(f"Could not extract text from PDF page {idx + 1}.")
        pages_text.append((idx + 1, text))

    return pages_text, total_pages, warnings


def _parse_range_from_tail(tail: str) -> Optional[Dict[str, Any]]:
    if not tail:
        return None
    normalized_tail = tail.replace("\x7f", "-").replace("\ufffd", "-")
    pair = RANGE_PAIR_RE.search(normalized_tail)
    if pair:
        return {
            "low": float(pair.group("low").replace(",", "")),
            "high": float(pair.group("high").replace(",", "")),
            "text": pair.group(0).strip("()[] "),
        }
    upper = RANGE_UPPER_RE.search(normalized_tail)
    if upper:
        return {
            "low": None,
            "high": float(upper.group("high").replace(",", "")),
            "text": upper.group(0).strip("()[] "),
        }
    lower = RANGE_LOWER_RE.search(normalized_tail)
    if lower:
        return {
            "low": float(lower.group("low").replace(",", "")),
            "high": None,
            "text": lower.group(0).strip("()[] "),
        }
    return None


def parse_lab_text_locally(
    pages_text: List[Tuple[int, str]],
    initial_warnings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Deterministic local parser for digital PDFs with embedded text.
    Never invents missing units or reference ranges.
    """
    parameters: List[Dict[str, Any]] = []
    warnings: List[str] = list(initial_warnings or [])

    for page_num, text in pages_text:
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or len(line) < 4:
                continue

            lower_line = line.lower()
            if any(lower_line.startswith(prefix) for prefix in METADATA_PREFIXES):
                continue

            match = LAB_LINE_RE.match(line)
            if not match:
                continue

            name = match.group("name").strip(" :-\t")
            if not name or name.lower() in METADATA_PREFIXES:
                continue

            val_str = match.group("value").replace(",", "")
            unit = match.group("unit")
            tail = (match.group("tail") or "").strip()

            # Check if a unit started with '(' or '[' meaning no unit, tail holds range
            if unit and unit.startswith(("(", "[")):
                tail = f"{unit} {tail}".strip()
                unit = None

            # Ignore standalone unit tokens like "Ref:" or "Normal"
            if unit and unit.lower().rstrip(":") in {"ref", "reference", "range", "normal", "low", "high"}:
                tail = f"{unit} {tail}".strip()
                unit = None

            ref_range = _parse_range_from_tail(tail)
            # Require either a unit or a reference range to avoid false-positive numeric lines
            if unit is None and ref_range is None:
                continue

            confidence = "low" if ("?" in line or "uncertain" in lower_line) else "high"
            parameters.append({
                "name": name,
                "value": float(val_str),
                "unit": unit,
                "reference_range": ref_range,
                "flag": "unknown",
                "page": page_num,
                "confidence": confidence,
                "source_text": line,
            })

    return {
        "document_type": "laboratory_report",
        "patient_name": None,
        "report_date": None,
        "parameters": parameters,
        "warnings": warnings,
    }


def render_pdf_pages_to_images(file_path: str) -> Tuple[List[Tuple[int, bytes, str]], List[str]]:
    """Render scanned PDF pages into PNG images using pypdfium2 within page limits."""
    warnings: List[str] = []
    rendered: List[Tuple[int, bytes, str]] = []
    try:
        doc = pdfium.PdfDocument(file_path)
    except Exception as exc:
        raise PDFExtractionError("Unable to render scanned PDF pages; file may be malformed.") from exc

    try:
        total_pages = len(doc)
        if total_pages == 0:
            raise PDFExtractionError("PDF document contains zero pages.")

        pages_to_render = min(total_pages, MAX_VISION_PAGES)
        if total_pages > MAX_VISION_PAGES:
            warnings.append(
                f"Scanned PDF has {total_pages} pages; Gemini Vision processed the first {MAX_VISION_PAGES} pages."
            )

        for idx in range(pages_to_render):
            page = doc[idx]
            bitmap = page.render(scale=2.0)
            pil_img = bitmap.to_pil()
            buf = io.BytesIO()
            pil_img.save(buf, format="PNG")
            rendered.append((idx + 1, buf.getvalue(), "image/png"))
    finally:
        doc.close()

    return rendered, warnings


def extract_report_parameters(report: Report) -> Tuple[Optional[ValidationOutcome], str, str]:
    """
    Phase 2 extraction router:
    - Digital PDF with usable embedded text -> pypdf + local deterministic parser
    - Scanned PDF (< 30 non-whitespace chars) -> pypdfium2 + Gemini Vision
    - Image (PNG/JPG/JPEG) -> Gemini Vision directly
    Returns (ValidationOutcome | None, extraction_method, error_message).
    """
    file_path = report.file.path
    ext = Path(report.file_name or file_path).suffix.lstrip(".").lower()

    if ext == "pdf":
        try:
            pages_text, _, pdf_warnings = extract_text_from_pdf(file_path)
        except PDFExtractionError as exc:
            return None, "pypdf_text", str(exc)

        non_ws_chars = sum(len("".join(t.split())) for _, t in pages_text)
        if non_ws_chars >= MIN_EXTRACTABLE_TEXT_CHARS:
            raw_payload = parse_lab_text_locally(pages_text, initial_warnings=pdf_warnings)
            outcome = validate_extracted_payload(raw_payload)
            if not outcome.payload["parameters"]:
                outcome.warnings.append(
                    "Embedded PDF text was extracted locally, but no recognizable laboratory parameters were found."
                )
                outcome.payload["warnings"] = list(dict.fromkeys(outcome.warnings))
            return outcome, "pypdf_text", ""

        # Insufficient embedded text -> scanned PDF fallback via Gemini Vision
        try:
            rendered_pages, render_warnings = render_pdf_pages_to_images(file_path)
        except PDFExtractionError as exc:
            return None, "gemini_vision_pdf", str(exc)

        try:
            raw_payload = extract_from_pdf_pages(rendered_pages)
        except (GeminiConfigurationError, GeminiExtractionError) as exc:
            return None, "gemini_vision_pdf", str(exc)

        raw_warnings = list(raw_payload.get("warnings") or []) + pdf_warnings + render_warnings
        raw_payload["warnings"] = list(dict.fromkeys(raw_warnings))
        outcome = validate_extracted_payload(raw_payload)
        return outcome, "gemini_vision_pdf", ""

    # Image upload (PNG / JPG / JPEG)
    mime_type = "image/png" if ext == "png" else "image/jpeg"
    try:
        with open(file_path, "rb") as fh:
            image_bytes = fh.read()
    except OSError as exc:
        return None, "gemini_vision_image", "Unable to read uploaded image file from storage."

    try:
        raw_payload = extract_from_image_bytes(image_bytes, mime_type=mime_type, page=1)
    except (GeminiConfigurationError, GeminiExtractionError) as exc:
        return None, "gemini_vision_image", str(exc)

    outcome = validate_extracted_payload(raw_payload)
    return outcome, "gemini_vision_image", ""


def process_uploaded_report(
    uploaded_file: Any,
    *,
    title: str = "",
    description: str = "",
    user: Any = None,
) -> ReportProcessingResult:
    """
    Single entry point for validating, storing, extracting, and persisting medical reports.
    Used by both HTML /upload/ and JSON /api/upload/ endpoints.
    """
    validate_uploaded_file(uploaded_file)

    clean_name = Path(getattr(uploaded_file, "name", "report")).name
    clean_title = (title or "").strip() or "Health Report"
    clean_description = (description or "").strip()
    report_user = user if (user is not None and getattr(user, "is_authenticated", False)) else None

    with transaction.atomic():
        report = Report(
            user=report_user,
            title=clean_title,
            description=clean_description,
            file=uploaded_file,
            file_name=clean_name,
            parsed=None,
            ai_summary=None,
            health_score=0.0,
            extraction_status="processing",
            extraction_method="",
            extraction_warnings=[],
            extraction_error="",
        )
        try:
            report.full_clean()
        except ValidationError as exc:
            raise ReportValidationError("; ".join(exc.messages)) from exc
        report.save()

    outcome, method, error_msg = extract_report_parameters(report)

    with transaction.atomic():
        report.extraction_method = method
        report.processed_at = timezone.now()

        if outcome is None or error_msg:
            report.extraction_status = "failed"
            report.extraction_error = error_msg or "Extraction failed."
            report.extraction_warnings = [report.extraction_error]
            report.parsed = None
            report.health_score = 0.0
            report.save()
            return ReportProcessingResult(
                report=report,
                extracted=False,
                extraction_status="failed",
                extraction_method=method,
                message=f"Report '{clean_name}' was stored, but extraction failed: {report.extraction_error}",
                warnings=report.extraction_warnings,
                error=report.extraction_error,
                unextracted_fields=["parsed", "health_score", "ai_summary"],
            )

        report.parsed = outcome.payload
        report.extraction_status = outcome.status
        report.extraction_warnings = outcome.warnings
        report.extraction_error = ""

        if outcome.can_score:
            report.health_score = calc_health_score_from_parameters(outcome.scorable_parameters)
        else:
            report.health_score = 0.0

        report.save()

    param_count = len(outcome.payload.get("parameters", []))
    unextracted = []
    if not outcome.can_score:
        unextracted.append("health_score")
    unextracted.append("ai_summary")

    if outcome.status == "completed":
        msg = f"Report '{clean_name}' processed successfully ({param_count} parameters extracted)."
    elif outcome.status == "needs_review":
        msg = (
            f"Report '{clean_name}' extracted {param_count} parameter(s) with warnings and is marked for review."
        )
    else:
        msg = f"Report '{clean_name}' was stored, but no laboratory parameters could be extracted."

    return ReportProcessingResult(
        report=report,
        extracted=param_count > 0,
        extraction_status=outcome.status,
        extraction_method=method,
        message=msg,
        warnings=outcome.warnings,
        error="",
        unextracted_fields=unextracted,
    )
