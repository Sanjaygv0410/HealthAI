import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

VALID_CONFIDENCE = {"high", "medium", "low"}
VALID_UNIT_PATTERN = re.compile(r"^(?=.*[A-Za-z%µμ])[A-Za-z0-9%µμ/\.\-\^\*\(\)\s]{1,32}$")


@dataclass
class ValidationOutcome:
    payload: Dict[str, Any]
    status: str  # completed | needs_review | failed
    warnings: List[str] = field(default_factory=list)
    can_score: bool = False
    scorable_parameters: List[Dict[str, Any]] = field(default_factory=list)


def _to_float(raw: Any) -> Optional[float]:
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(raw, str):
        cleaned = raw.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            val = float(cleaned)
            return None if (math.isnan(val) or math.isinf(val)) else val
        except ValueError:
            return None
    return None


def _normalize_unit(raw_unit: Any, param_name: str, warnings: List[str]) -> Optional[str]:
    if raw_unit is None:
        return None
    if not isinstance(raw_unit, str):
        warnings.append(f"Invalid unit type for '{param_name}'; unit set to null.")
        return None
    unit = raw_unit.strip()
    if not unit or unit.lower() in {"null", "none", "n/a", "-", "--"}:
        return None
    if not VALID_UNIT_PATTERN.match(unit):
        warnings.append(f"Unrecognized unit '{unit}' for '{param_name}'; marked for review.")
        return None
    return unit


def _normalize_reference_range(raw_range: Any, param_name: str, warnings: List[str]) -> Dict[str, Any]:
    if raw_range is None:
        return {"low": None, "high": None, "text": None, "valid": False}

    if not isinstance(raw_range, dict):
        warnings.append(f"Malformed reference range for '{param_name}'; ignored.")
        return {"low": None, "high": None, "text": None, "valid": False}

    low = _to_float(raw_range.get("low"))
    high = _to_float(raw_range.get("high"))
    text = raw_range.get("text")
    text = text.strip() if isinstance(text, str) and text.strip() else None

    if low is not None and high is not None and low >= high:
        warnings.append(
            f"Invalid reference range for '{param_name}' (low {low} >= high {high}); cannot classify result."
        )
        return {"low": None, "high": None, "text": text, "valid": False}

    if low is None and high is None:
        return {"low": None, "high": None, "text": text, "valid": False}

    if text is None:
        if low is not None and high is not None:
            text = f"{low:g}–{high:g}"
        elif low is not None:
            text = f">= {low:g}"
        else:
            text = f"<= {high:g}"

    return {"low": low, "high": high, "text": text, "valid": True}


def validate_extracted_payload(raw_data: Any) -> ValidationOutcome:
    """
    Validate and normalize structured extraction output from pypdf or Gemini Vision.
    Always computes reference-range flags deterministically in Python.
    """
    if not isinstance(raw_data, dict):
        return ValidationOutcome(
            payload={
                "document_type": "unknown",
                "patient_name": None,
                "report_date": None,
                "parameters": [],
                "warnings": ["Extraction response was not a JSON object."],
            },
            status="failed",
            warnings=["Extraction response was not a JSON object."],
            can_score=False,
        )

    warnings: List[str] = []
    raw_warnings = raw_data.get("warnings")
    if isinstance(raw_warnings, list):
        for w in raw_warnings:
            if isinstance(w, str) and w.strip():
                warnings.append(w.strip())

    raw_params = raw_data.get("parameters")
    if not isinstance(raw_params, list):
        warnings.append("No 'parameters' list was found in extraction output.")
        raw_params = []

    validated_params: List[Dict[str, Any]] = []
    scorable_params: List[Dict[str, Any]] = []
    any_needs_review = False

    for idx, item in enumerate(raw_params):
        if not isinstance(item, dict):
            warnings.append(f"Skipped malformed parameter entry at index {idx}.")
            any_needs_review = True
            continue

        raw_name = item.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        if not name:
            warnings.append(f"Skipped parameter entry at index {idx} with missing name.")
            any_needs_review = True
            continue

        value = _to_float(item.get("value"))
        unit = _normalize_unit(item.get("unit"), name, warnings)
        ref = _normalize_reference_range(item.get("reference_range"), name, warnings)

        raw_page = item.get("page")
        page: Optional[int] = None
        if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 1:
            page = raw_page
        elif raw_page is not None:
            warnings.append(f"Invalid page reference '{raw_page}' for '{name}'.")
            any_needs_review = True

        raw_conf = item.get("confidence")
        confidence = raw_conf.strip().lower() if isinstance(raw_conf, str) else "medium"
        if confidence not in VALID_CONFIDENCE:
            confidence = "medium"

        source_text = item.get("source_text")
        source_text = source_text.strip() if isinstance(source_text, str) and source_text.strip() else None

        param_needs_review = False
        if value is None:
            warnings.append(f"Missing or non-numeric value for '{name}'; marked for review.")
            param_needs_review = True

        if unit is None:
            warnings.append(f"Missing unit for '{name}'; unit preserved as null.")
            param_needs_review = True

        if not ref["valid"]:
            warnings.append(f"Missing or invalid reference range for '{name}'; cannot classify normal/abnormal.")
            param_needs_review = True

        if confidence == "low":
            warnings.append(f"Low extraction confidence for '{name}'; marked for review.")
            param_needs_review = True

        # Authoritative range comparison in Python (never trust model flag blindly)
        if value is not None and ref["valid"]:
            low = ref["low"]
            high = ref["high"]
            if low is not None and value < low:
                calculated_flag = "low"
            elif high is not None and value > high:
                calculated_flag = "high"
            else:
                calculated_flag = "normal"

            model_flag = item.get("flag")
            if isinstance(model_flag, str) and model_flag.strip().lower() in {"normal", "low", "high"}:
                if model_flag.strip().lower() != calculated_flag:
                    warnings.append(
                        f"Range flag for '{name}' corrected from '{model_flag}' to '{calculated_flag}' using reference limits."
                    )
        else:
            calculated_flag = "unknown"

        if param_needs_review:
            any_needs_review = True

        normalized_ref = (
            {"low": ref["low"], "high": ref["high"], "text": ref["text"]}
            if (ref["valid"] or ref["text"] is not None)
            else None
        )

        entry = {
            "name": name,
            "value": value,
            "unit": unit,
            "reference_range": normalized_ref,
            "flag": calculated_flag,
            "page": page,
            "confidence": confidence,
            "needs_review": param_needs_review,
            "source_text": source_text,
        }
        validated_params.append(entry)

        if not param_needs_review and value is not None and ref["valid"]:
            scorable_params.append(entry)

    # Deduplicate warnings preserving order
    unique_warnings = list(dict.fromkeys(warnings))

    if not validated_params:
        status = "failed"
        can_score = False
        if not unique_warnings:
            unique_warnings.append("No laboratory parameters could be extracted from the document.")
    elif any_needs_review or unique_warnings:
        status = "needs_review"
        # A partial score may use only individually verified parameters with valid ranges.
        can_score = len(scorable_params) > 0
    else:
        status = "completed"
        can_score = len(scorable_params) > 0

    doc_type = raw_data.get("document_type")
    doc_type = doc_type.strip() if isinstance(doc_type, str) and doc_type.strip() else "laboratory_report"

    report_date = raw_data.get("report_date")
    report_date = report_date.strip() if isinstance(report_date, str) and report_date.strip() else None

    # Do not infer patient demographics; only preserve explicit string if present
    patient_name = raw_data.get("patient_name")
    patient_name = patient_name.strip() if isinstance(patient_name, str) and patient_name.strip() else None

    payload = {
        "document_type": doc_type,
        "patient_name": patient_name,
        "report_date": report_date,
        "parameters": validated_params,
        "warnings": unique_warnings,
    }

    return ValidationOutcome(
        payload=payload,
        status=status,
        warnings=unique_warnings,
        can_score=can_score,
        scorable_parameters=scorable_params,
    )
