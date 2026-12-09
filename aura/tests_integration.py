import os
import shutil
import tempfile
import unittest
from pathlib import Path

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from PIL import Image, ImageDraw

from aura.services.report_processor import process_uploaded_report


def _build_synthetic_lab_image_bytes() -> bytes:
    """Create a clearly labeled synthetic lab report image for manual Gemini Vision integration testing."""
    img = Image.new("RGB", (680, 280), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    lines = [
        "SYNTHETIC DEMO LAB REPORT - NOT REAL PATIENT DATA",
        "Parameter            Result     Unit     Reference Range",
        "Hemoglobin           13.4       g/dL     12.0 - 16.0",
        "Vitamin D (25-OH)    18         ng/mL    20 - 50",
        "Total Cholesterol    192        mg/dL    0 - 200",
    ]
    y = 24
    for line in lines:
        draw.text((24, y), line, fill=(20, 20, 20))
        y += 42

    import io

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class SyntheticIntegrationTests(TestCase):
    """
    Manual / synthetic integration tests.
    - Digital PDF test runs locally via pypdf with zero quota usage.
    - Gemini Vision test runs only when GEMINI_API_KEY is configured in the environment.
    """

    def setUp(self):
        self.temp_media = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.temp_media, ignore_errors=True)

    def test_synthetic_digital_pdf_end_to_end(self):
        sample_pdf = Path(__file__).resolve().parent / "sample_reports" / "synthetic_lab_report.pdf"
        self.assertTrue(sample_pdf.exists(), "Synthetic digital PDF fixture is missing.")

        with override_settings(MEDIA_ROOT=self.temp_media):
            uploaded = SimpleUploadedFile(
                "synthetic_lab_report.pdf",
                sample_pdf.read_bytes(),
                content_type="application/pdf",
            )
            result = process_uploaded_report(
                uploaded,
                title="Synthetic Digital Lab Panel",
                description="Manual Phase 2 integration check (synthetic data).",
            )
            self.assertEqual(result.extraction_method, "pypdf_text")
            self.assertEqual(result.extraction_status, "completed")
            self.assertGreater(result.report.health_score, 0)
            self.assertEqual(len(result.report.parsed["parameters"]), 4)

    @unittest.skipUnless(
        bool(os.environ.get("GEMINI_API_KEY")),
        "Set GEMINI_API_KEY to execute live Gemini Vision integration test.",
    )
    def test_synthetic_image_live_gemini_vision(self):
        with override_settings(MEDIA_ROOT=self.temp_media):
            uploaded = SimpleUploadedFile(
                "synthetic_vision_panel.png",
                _build_synthetic_lab_image_bytes(),
                content_type="image/png",
            )
            result = process_uploaded_report(
                uploaded,
                title="Synthetic Vision Lab Panel",
                description="Live Gemini Vision integration check (synthetic data).",
            )
            self.assertEqual(result.extraction_method, "gemini_vision_image")
            self.assertIn(result.extraction_status, {"completed", "needs_review"})
            self.assertGreater(len(result.report.parsed["parameters"]), 0)
