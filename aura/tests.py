import io
import json
import shutil
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse
from PIL import Image

from .models import ChatMessage, MoodEntry, Report, ScheduleItem
from .services.gemini_service import GeminiConfigurationError, GeminiExtractionError
from .services.medical_data_validator import validate_extracted_payload


def _make_valid_png_bytes() -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (40, 40), color=(166, 77, 255))
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_image_only_pdf_bytes() -> bytes:
    """Create a real scanned/image-only PDF with zero embedded text."""
    buf = io.BytesIO()
    img = Image.new("RGB", (200, 120), color=(255, 255, 255))
    img.save(buf, format="PDF")
    return buf.getvalue()


def _make_digital_lab_pdf_bytes() -> bytes:
    sample_path = Path(__file__).resolve().parent / "sample_reports" / "synthetic_lab_report.pdf"
    return sample_path.read_bytes()


class AuraPhase2Tests(TestCase):
    def setUp(self):
        self.temp_media = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_vercel_production_host_is_allowed(self):
        response = self.client.get("/", HTTP_HOST="health-ai-lovat.vercel.app")
        self.assertEqual(response.status_code, 200)

    def test_empty_database_dashboard_behavior(self):
        response = self.client.get(reverse("aura_app:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "/static/aura/style.css")
        self.assertContains(response, "Welcome to AURA.")
        self.assertContains(response, "No Data")
        self.assertContains(response, "No Recent Activity")

    def test_digital_pdf_extraction_via_both_endpoints_without_gemini(self):
        with override_settings(MEDIA_ROOT=self.temp_media):
            with patch("aura.services.report_processor.extract_from_pdf_pages") as mock_vision:
                pdf_file = SimpleUploadedFile(
                    "synthetic_panel.pdf",
                    _make_digital_lab_pdf_bytes(),
                    content_type="application/pdf",
                )
                resp_form = self.client.post(
                    reverse("aura_app:upload_report"),
                    {"title": "Digital Lab Panel", "description": "Synthetic digital PDF", "file": pdf_file},
                )
                report = Report.objects.first()
                self.assertRedirects(resp_form, reverse("aura_app:report_detail", args=[report.pk]))
                mock_vision.assert_not_called()

                self.assertEqual(report.extraction_method, "pypdf_text")
                self.assertEqual(report.extraction_status, "completed")
                self.assertGreater(report.health_score, 0)
                params = report.parsed["parameters"]
                self.assertEqual(len(params), 4)
                by_name = {p["name"]: p for p in params}
                self.assertEqual(by_name["Hemoglobin"]["flag"], "normal")
                self.assertEqual(by_name["Vitamin D"]["flag"], "low")
                self.assertEqual(by_name["Cholesterol"]["flag"], "high")
                self.assertEqual(by_name["Fasting Glucose"]["flag"], "normal")

                detail = self.client.get(reverse("aura_app:report_detail", args=[report.pk]))
                self.assertEqual(detail.status_code, 200)
                self.assertContains(detail, "Hemoglobin")
                self.assertContains(detail, "13.8")
                self.assertContains(detail, "p. 1")

                # Same digital PDF via /api/upload/
                api_pdf = SimpleUploadedFile(
                    "synthetic_api.pdf",
                    _make_digital_lab_pdf_bytes(),
                    content_type="application/pdf",
                )
                resp_api = self.client.post(reverse("aura_app:api_upload"), {"file": api_pdf})
                self.assertEqual(resp_api.status_code, 200)
                data = resp_api.json()
                self.assertEqual(data["extraction_status"], "completed")
                self.assertEqual(data["extraction_method"], "pypdf_text")
                self.assertIsNotNone(data["health_score"])
                self.assertEqual(len(data["parsed"]["parameters"]), 4)
                mock_vision.assert_not_called()

    def test_empty_and_malformed_pdf_handling(self):
        with override_settings(MEDIA_ROOT=self.temp_media):
            # 0-byte empty PDF is rejected at validation
            resp_zero = self.client.post(
                reverse("aura_app:api_upload"),
                {"file": SimpleUploadedFile("empty.pdf", b"", content_type="application/pdf")},
            )
            self.assertEqual(resp_zero.status_code, 400)
            self.assertEqual(Report.objects.count(), 0)

            # Malformed PDF body (valid header, corrupt body) stores file with failed status
            malformed = SimpleUploadedFile(
                "corrupt.pdf",
                b"%PDF-1.4\n%%%CORRUPT_NOT_A_REAL_XREF%%%",
                content_type="application/pdf",
            )
            resp_bad = self.client.post(reverse("aura_app:api_upload"), {"file": malformed})
            self.assertEqual(resp_bad.status_code, 200)
            data = resp_bad.json()
            self.assertEqual(data["extraction_status"], "failed")
            self.assertIsNone(data["parsed"])
            self.assertIsNone(data["health_score"])
            self.assertTrue(data["error"])

            detail = self.client.get(reverse("aura_app:report_detail", args=[data["id"]]))
            self.assertEqual(detail.status_code, 200)
            self.assertContains(detail, "Extraction Failed")

    def test_scanned_pdf_fallback_to_gemini_vision(self):
        mocked_payload = {
            "document_type": "laboratory_report",
            "patient_name": None,
            "report_date": "2026-12-01",
            "parameters": [
                {
                    "name": "TSH",
                    "value": 2.4,
                    "unit": "mIU/L",
                    "reference_range": {"low": 0.4, "high": 4.0, "text": "0.4–4.0"},
                    "flag": "normal",
                    "page": 1,
                    "confidence": "high",
                    "source_text": "TSH 2.4 mIU/L 0.4-4.0",
                }
            ],
            "warnings": [],
        }
        with override_settings(MEDIA_ROOT=self.temp_media):
            with patch(
                "aura.services.report_processor.extract_from_pdf_pages",
                return_value=mocked_payload,
            ) as mock_vision:
                scanned_pdf = SimpleUploadedFile(
                    "scanned_lab.pdf",
                    _make_image_only_pdf_bytes(),
                    content_type="application/pdf",
                )
                resp = self.client.post(reverse("aura_app:api_upload"), {"file": scanned_pdf})
                self.assertEqual(resp.status_code, 200)
                mock_vision.assert_called_once()
                rendered_pages = mock_vision.call_args[0][0]
                self.assertEqual(len(rendered_pages), 1)
                self.assertEqual(rendered_pages[0][0], 1)
                self.assertEqual(rendered_pages[0][2], "image/png")

                data = resp.json()
                self.assertEqual(data["extraction_method"], "gemini_vision_pdf")
                self.assertEqual(data["extraction_status"], "completed")
                self.assertEqual(data["parsed"]["parameters"][0]["name"], "TSH")

    def test_image_extraction_via_mocked_gemini_vision(self):
        mocked_payload = {
            "document_type": "laboratory_report",
            "patient_name": None,
            "report_date": None,
            "parameters": [
                {
                    "name": "Hemoglobin",
                    "value": 14.2,
                    "unit": "g/dL",
                    "reference_range": {"low": 12.0, "high": 16.0, "text": "12.0–16.0"},
                    "flag": "normal",
                    "page": 1,
                    "confidence": "high",
                    "source_text": "Hemoglobin 14.2 g/dL",
                }
            ],
            "warnings": [],
        }
        with override_settings(MEDIA_ROOT=self.temp_media):
            with patch(
                "aura.services.report_processor.extract_from_image_bytes",
                return_value=mocked_payload,
            ) as mock_img:
                png = SimpleUploadedFile("photo_lab.png", _make_valid_png_bytes(), content_type="image/png")
                resp = self.client.post(reverse("aura_app:api_upload"), {"file": png})
                self.assertEqual(resp.status_code, 200)
                mock_img.assert_called_once()
                data = resp.json()
                self.assertEqual(data["extraction_method"], "gemini_vision_image")
                self.assertEqual(data["extraction_status"], "completed")
                self.assertEqual(data["health_score"], 100.0)

    def test_missing_gemini_api_key_and_unavailable_api(self):
        with override_settings(MEDIA_ROOT=self.temp_media, GEMINI_API_KEY=""):
            with patch.dict("os.environ", {"GEMINI_API_KEY": ""}, clear=False):
                png = SimpleUploadedFile("no_key.png", _make_valid_png_bytes(), content_type="image/png")
                resp = self.client.post(reverse("aura_app:api_upload"), {"file": png})
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(data["extraction_status"], "failed")
                self.assertIn("GEMINI_API_KEY", data["error"])
                self.assertIsNone(data["parsed"])
                self.assertIsNone(data["health_score"])

        with override_settings(MEDIA_ROOT=self.temp_media):
            with patch(
                "aura.services.report_processor.extract_from_image_bytes",
                side_effect=GeminiExtractionError("Gemini service is temporarily unavailable"),
            ):
                png2 = SimpleUploadedFile("unavailable.png", _make_valid_png_bytes(), content_type="image/png")
                resp2 = self.client.post(reverse("aura_app:api_upload"), {"file": png2})
                self.assertEqual(resp2.status_code, 200)
                data2 = resp2.json()
                self.assertEqual(data2["extraction_status"], "failed")
                self.assertIn("unavailable", data2["error"].lower())

    def test_invalid_json_response_from_gemini(self):
        fake_client = SimpleNamespace(
            models=SimpleNamespace(
                generate_content=lambda **kwargs: SimpleNamespace(parsed=None, text="{invalid json!!!")
            )
        )
        with override_settings(MEDIA_ROOT=self.temp_media, GEMINI_API_KEY="fake-test-key"):
            with patch("aura.services.gemini_service.genai.Client", return_value=fake_client):
                png = SimpleUploadedFile("bad_json.png", _make_valid_png_bytes(), content_type="image/png")
                resp = self.client.post(reverse("aura_app:api_upload"), {"file": png})
                self.assertEqual(resp.status_code, 200)
                data = resp.json()
                self.assertEqual(data["extraction_status"], "failed")
                self.assertIn("invalid json", data["error"].lower())
                self.assertNotIn("fake-test-key", data["error"])

    def test_validator_edge_cases_and_authoritative_range_flags(self):
        raw = {
            "document_type": "laboratory_report",
            "parameters": [
                {
                    "name": "Cholesterol",
                    "value": 240,
                    "unit": "mg/dL",
                    "reference_range": {"low": 0, "high": 200, "text": "0-200"},
                    "flag": "normal",  # Deliberately wrong model flag; Python must override to 'high'
                    "page": 1,
                    "confidence": "high",
                },
                {
                    "name": "Missing Value Metric",
                    "value": None,
                    "unit": "mg/dL",
                    "reference_range": {"low": 10, "high": 50, "text": "10-50"},
                    "page": 1,
                    "confidence": "medium",
                },
                {
                    "name": "Missing Unit Metric",
                    "value": 15.0,
                    "unit": None,
                    "reference_range": {"low": 10, "high": 20, "text": "10-20"},
                    "page": 1,
                    "confidence": "high",
                },
                {
                    "name": "Missing Range Metric",
                    "value": 42.0,
                    "unit": "U/L",
                    "reference_range": None,
                    "flag": "normal",  # Must become 'unknown' because range is missing
                    "page": 1,
                    "confidence": "high",
                },
                {
                    "name": "Bad Bounds Metric",
                    "value": 10.0,
                    "unit": "mg/dL",
                    "reference_range": {"low": 100, "high": 50, "text": "100-50"},
                    "page": 1,
                    "confidence": "high",
                },
                {
                    "name": "Uncertain Metric",
                    "value": 5.2,
                    "unit": "%",
                    "reference_range": {"low": 4.0, "high": 5.6, "text": "4.0-5.6"},
                    "page": 1,
                    "confidence": "low",
                },
            ],
            "warnings": [],
        }
        outcome = validate_extracted_payload(raw)
        self.assertEqual(outcome.status, "needs_review")
        self.assertTrue(outcome.can_score)  # Only individually verified values are included in a partial score.
        self.assertEqual(
            [param["name"] for param in outcome.scorable_parameters],
            ["Cholesterol"],
        )

        by_name = {p["name"]: p for p in outcome.payload["parameters"]}
        self.assertEqual(by_name["Cholesterol"]["flag"], "high")
        self.assertEqual(by_name["Missing Value Metric"]["flag"], "unknown")
        self.assertTrue(by_name["Missing Value Metric"]["needs_review"])
        self.assertIsNone(by_name["Missing Unit Metric"]["unit"])
        self.assertEqual(by_name["Missing Range Metric"]["flag"], "unknown")
        self.assertEqual(by_name["Bad Bounds Metric"]["flag"], "unknown")
        self.assertTrue(by_name["Uncertain Metric"]["needs_review"])

    def test_upload_validation_and_report_history_and_404(self):
        with override_settings(MEDIA_ROOT=self.temp_media):
            # Unsupported extension
            bad_ext = SimpleUploadedFile("notes.txt", b"hello", content_type="text/plain")
            resp_bad = self.client.post(reverse("aura_app:upload_report"), {"title": "Bad", "file": bad_ext})
            self.assertEqual(resp_bad.status_code, 200)
            self.assertEqual(Report.objects.count(), 0)

            # Oversized (> 10 MB)
            oversized = SimpleUploadedFile(
                "huge.pdf",
                b"%PDF-1.4\n" + (b"0" * (10 * 1024 * 1024 + 1)),
                content_type="application/pdf",
            )
            resp_big = self.client.post(reverse("aura_app:api_upload"), {"file": oversized})
            self.assertEqual(resp_big.status_code, 400)
            self.assertEqual(Report.objects.count(), 0)

            # Report history on dashboard
            for idx in range(2):
                pdf = SimpleUploadedFile(
                    f"history_{idx}.pdf",
                    _make_digital_lab_pdf_bytes(),
                    content_type="application/pdf",
                )
                self.client.post(reverse("aura_app:upload_report"), {"title": f"Panel {idx}", "file": pdf})

            dash = self.client.get(reverse("aura_app:dashboard"))
            self.assertEqual(dash.status_code, 200)
            self.assertContains(dash, "Panel 0")
            self.assertContains(dash, "Panel 1")

            # Invalid detail ID
            self.assertEqual(self.client.get(reverse("aura_app:report_detail", args=[99999])).status_code, 404)

    def test_schedule_mood_and_chat_endpoints(self):
        self.client.post(
            reverse("aura_app:schedule"),
            {"title": "Morning Walk", "category": "wellness", "scheduled_date": "2026-12-15"},
        )
        item = ScheduleItem.objects.first()
        self.assertIsNotNone(item)
        self.client.post(reverse("aura_app:toggle_schedule", args=[item.pk]))
        item.refresh_from_db()
        self.assertTrue(item.completed)
        self.client.post(reverse("aura_app:delete_schedule", args=[item.pk]))
        self.assertEqual(ScheduleItem.objects.count(), 0)

        self.client.post(
            reverse("aura_app:mood_journal"),
            {"mood": "good", "energy_level": 4, "sleep_hours": 7.5, "notes": "Steady"},
        )
        self.assertEqual(MoodEntry.objects.count(), 1)

        with patch("aura.views.generate_general_response", return_value="I can explain verified report values."):
            resp_chat = self.client.post(
                reverse("aura_app:api_chat"),
                data=json.dumps({"message": "Summarize my report"}),
                content_type="application/json",
            )
        self.assertEqual(resp_chat.status_code, 200)
        self.assertEqual(resp_chat.json()["ai_status"], "ok")
        self.assertEqual(ChatMessage.objects.filter(role="user").count(), 1)
