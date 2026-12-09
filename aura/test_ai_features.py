import json
import tempfile
import uuid
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from aura.models import ChatMessage, MoodEntry, Report
from aura.services.ai_service import (
    AIConfigurationError,
    AIResponseError,
    AIServiceError,
    generate_dashboard_insights,
    generate_mood_analysis,
    generate_report_explanation,
    generate_weekly_routine,
    prepare_report_context,
)
from aura.services.gemini_service import GeminiConfigurationError
from aura.services.medical_data_validator import validate_extracted_payload
from aura.services.report_processor import (
    extract_text_from_pdf,
    parse_lab_text_locally,
    process_uploaded_report,
)


def _verified_parameter(name="Vitamin D", value=24.0, flag="normal"):
    return {
        "name": name,
        "value": value,
        "unit": "ng/mL",
        "reference_range": {"low": 20.0, "high": 50.0, "text": "20-50"},
        "flag": flag,
        "confidence": "high",
        "needs_review": False,
    }


def _make_report(*, title="Panel", status="completed", parameters=None, report_date="2026-10-01"):
    return Report.objects.create(
        title=title,
        file_name=f"{title.lower().replace(' ', '_')}.pdf",
        file="reports/test.pdf",
        extraction_status=status,
        parsed={
            "report_date": report_date,
            "parameters": parameters if parameters is not None else [_verified_parameter()],
            "warnings": [],
        },
        extraction_warnings=[],
    )


def _routine_payload():
    return {
        "days": [
            {
                "day": f"Day {index}",
                "activity": f"Comfortable walk {index}",
                "habit": "Take a mindful screen break",
                "sleep": "Keep a consistent wind-down time",
                "recovery": "Choose a gentle rest period",
            }
            for index in range(1, 8)
        ]
    }


class AIContextAndGenerationTests(TestCase):
    def test_synthetic_pdf_table_rows_are_extracted_locally(self):
        sample_path = Path(__file__).resolve().parent / "sample_reports" / "synthetic_lab_report.pdf"
        self.assertTrue(sample_path.exists(), "The synthetic lab report fixture is missing.")
        pages, _, _ = extract_text_from_pdf(str(sample_path))

        payload = parse_lab_text_locally(pages)
        outcome = validate_extracted_payload(payload)

        parameters = {item["name"]: item for item in outcome.payload["parameters"]}
        self.assertEqual(len(parameters), 4)
        self.assertEqual(parameters["Hemoglobin"]["value"], 13.8)
        self.assertEqual(parameters["Hemoglobin"]["reference_range"]["low"], 12.0)
        self.assertEqual(parameters["Fasting Glucose"]["value"], 92.0)
        self.assertEqual(parameters["Fasting Glucose"]["reference_range"]["high"], 100.0)
        self.assertEqual(outcome.status, "completed")
        self.assertTrue(outcome.can_score)
        self.assertGreater(len(outcome.scorable_parameters), 0)

    def test_synthetic_pdf_upload_extracts_and_calculates_score(self):
        sample_path = Path(__file__).resolve().parent / "sample_reports" / "synthetic_lab_report.pdf"
        with tempfile.TemporaryDirectory() as media_root:
            with override_settings(MEDIA_ROOT=media_root):
                result = process_uploaded_report(
                    SimpleUploadedFile(
                        sample_path.name,
                        sample_path.read_bytes(),
                        content_type="application/pdf",
                    ),
                    title="Sample checkup",
                )

        self.assertEqual(result.report.extraction_status, "completed")
        self.assertGreater(result.report.health_score, 0)
        self.assertNotIn("health_score", result.unextracted_fields)

    def test_digital_table_text_and_textual_bounds_are_parsed(self):
        payload = parse_lab_text_locally([
            (1, "LABORATORY RESULTS\nHaemoglobin 15.0 g/dL 13.5-17.5 g/dL Within range\nLDL cholesterol 108 mg/dL Optimal: below 100 mg/dL")
        ])

        parameters = {item["name"]: item for item in payload["parameters"]}
        self.assertEqual(parameters["Haemoglobin"]["value"], 15.0)
        self.assertEqual(parameters["LDL cholesterol"]["reference_range"]["high"], 100.0)

    def test_report_context_includes_only_verified_values_and_metadata(self):
        report = _make_report(parameters=[
            _verified_parameter(),
            {
                **_verified_parameter(name="Uncertain result", value=99),
                "confidence": "low",
                "needs_review": True,
            },
            {
                **_verified_parameter(name="Needs review result", value=88),
                "needs_review": True,
            },
        ])

        context = prepare_report_context([report])

        self.assertEqual(len(context), 1)
        self.assertEqual(context[0]["report_date"], "2026-10-01")
        self.assertEqual(len(context[0]["verified_parameters"]), 1)
        self.assertEqual(context[0]["verified_parameters"][0]["name"], "Vitamin D")
        self.assertNotIn("source_text", context[0]["verified_parameters"][0])

    def test_failed_reports_never_contribute_values(self):
        report = _make_report(status="failed", parameters=[_verified_parameter()])

        context = prepare_report_context([report])

        self.assertEqual(context[0]["verified_parameters"], [])

    def test_missing_api_key_is_reported_as_configuration_error(self):
        with patch(
            "aura.services.ai_service.create_gemini_client",
            side_effect=GeminiConfigurationError("GEMINI_API_KEY is not configured."),
        ):
            from aura.services.ai_service import generate_general_response

            with self.assertRaises(AIConfigurationError):
                generate_general_response("Explain my result", reports=[])

    def test_invalid_gemini_json_is_rejected(self):
        report = _make_report()
        with patch("aura.services.ai_service._call_gemini", return_value="{invalid"):
            with self.assertRaises(AIResponseError):
                generate_report_explanation(report)

    def test_report_explanation_is_structured_and_requires_completed_extraction(self):
        report = _make_report(parameters=[_verified_parameter(value=15.0, flag="low")])
        response = json.dumps({
            "tests": [{
                "name": "Vitamin D",
                "explanation": "This test measures vitamin D in the blood.",
            }],
        })
        with patch("aura.services.ai_service._call_gemini", return_value=response):
            summary = generate_report_explanation(report)
        self.assertTrue(summary["overview"].startswith("This report contains 1 extracted parameter"))
        self.assertIn("Vitamin D: 15.0 ng/mL", summary["outside_range"][0])
        self.assertIn("Vitamin D result needs follow-up", summary["discuss_with_professional"][0])

        report.extraction_status = "needs_review"
        with self.assertRaises(AIServiceError):
            generate_report_explanation(report)

    def test_dashboard_insights_require_two_completed_reports(self):
        reports = [
            _make_report(title="Panel one", report_date="2026-01-01"),
            _make_report(title="Panel two", report_date="2026-06-01"),
        ]
        response = json.dumps({"overview": "Two reports are available.", "observations": ["Discuss changes with a clinician."]})
        with patch("aura.services.ai_service._call_gemini", return_value=response):
            insights = generate_dashboard_insights(reports)
        self.assertEqual(len(insights["observations"]), 1)

        with patch("aura.services.ai_service._call_gemini") as generate:
            with self.assertRaises(AIServiceError):
                generate_dashboard_insights(reports[:1])
            generate.assert_not_called()

    def test_weekly_routine_has_seven_reviewable_wellness_days(self):
        with patch("aura.services.ai_service._call_gemini", return_value=json.dumps(_routine_payload())):
            routine = generate_weekly_routine([], reports=[])
        self.assertEqual(len(routine["days"]), 7)
        self.assertEqual(routine["days"][0]["day"], "Day 1")
        self.assertTrue(all(day["activity"] and day["habit"] and day["sleep"] and day["recovery"] for day in routine["days"]))

    def test_mood_analysis_requires_history_and_uses_actual_entries(self):
        entries = [
            MoodEntry(
                mood=mood,
                energy_level=energy,
                sleep_hours=sleep,
                created_at=timezone.now() - timedelta(days=offset),
            )
            for offset, mood, energy, sleep in [
                (2, "good", 4, 7.5),
                (1, "neutral", 3, 6.5),
                (0, "great", 5, 8.0),
            ]
        ]
        with patch("aura.services.ai_service._call_gemini") as generate:
            insufficient = generate_mood_analysis(entries[:2])
            generate.assert_not_called()
        self.assertEqual(insufficient["status"], "insufficient_data")

        with patch(
            "aura.services.ai_service._call_gemini",
            return_value=json.dumps({"analysis": "Your recent check-ins include varying energy levels."}),
        ) as generate:
            result = generate_mood_analysis(entries)
        self.assertEqual(result["status"], "generated")
        self.assertIn("varying energy", result["analysis"])
        self.assertIn('"energy_level":4', generate.call_args.args[0])


class AIEndpointTests(TestCase):
    def setUp(self):
        self.chat_url = reverse("aura_app:api_chat")

    def _post_chat(self, message, request_id=None):
        return self.client.post(
            self.chat_url,
            data=json.dumps({"message": message, "request_id": request_id or str(uuid.uuid4())}),
            content_type="application/json",
        )

    def test_successful_chat_persists_history_and_avoids_duplicate_generation(self):
        request_id = str(uuid.uuid4())
        with patch("aura.views.generate_general_response", return_value="Here is an educational explanation.") as generate:
            first = self._post_chat("What is Vitamin D?", request_id)
            duplicate = self._post_chat("What is Vitamin D?", request_id)

        self.assertEqual(first.status_code, 200)
        self.assertEqual(first.json()["ai_status"], "ok")
        self.assertFalse(first.json()["duplicate"])
        self.assertTrue(duplicate.json()["duplicate"])
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(ChatMessage.objects.filter(role="user").count(), 1)
        self.assertEqual(ChatMessage.objects.filter(role="assistant").count(), 1)

        chat_page = self.client.get(reverse("aura_app:chat"))
        self.assertContains(chat_page, "What is Vitamin D?")
        self.assertContains(chat_page, "Here is an educational explanation.")

        with patch("aura.views.generate_general_response", return_value="Follow-up answer.") as second_generate:
            self._post_chat("Can you clarify?", str(uuid.uuid4()))
        history = second_generate.call_args.kwargs["history"]
        self.assertEqual([item["role"] for item in history], ["user", "assistant"])

    def test_gemini_failure_does_not_persist_chat_messages(self):
        with patch("aura.views.generate_general_response", side_effect=AIServiceError("Gemini is temporarily unavailable.")):
            response = self._post_chat("Please explain my report.")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["ai_status"], "unavailable")
        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_missing_api_key_is_returned_without_creating_messages(self):
        with patch(
            "aura.views.generate_general_response",
            side_effect=AIConfigurationError("GEMINI_API_KEY is not configured."),
        ):
            response = self._post_chat("Explain my report.")
        self.assertEqual(response.status_code, 503)
        self.assertIn("GEMINI_API_KEY", response.json()["error"])
        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_invalid_response_is_returned_without_creating_messages(self):
        with patch(
            "aura.views.generate_general_response",
            side_effect=AIResponseError("Gemini returned an empty response."),
        ):
            response = self._post_chat("Explain this result.")
        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json()["ai_status"], "invalid_response")
        self.assertEqual(ChatMessage.objects.count(), 0)

    def test_dashboard_insight_endpoint_uses_verified_report_history(self):
        _make_report(title="January Panel", report_date="2026-01-01")
        _make_report(title="June Panel", report_date="2026-06-01")
        expected = {"overview": "Two verified reports can be compared.", "observations": ["A cautious observation."]}
        with patch("aura.views.generate_dashboard_insights", return_value=expected) as generate:
            response = self.client.post(reverse("aura_app:api_dashboard_insights"), data="{}", content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["observations"], expected["observations"])
        self.assertEqual(len(generate.call_args.args[0]), 2)

    def test_dashboard_insight_endpoint_has_honest_empty_state(self):
        _make_report(title="Only Panel")
        with patch("aura.views.generate_dashboard_insights") as generate:
            response = self.client.post(reverse("aura_app:api_dashboard_insights"), data="{}", content_type="application/json")
        self.assertEqual(response.json()["status"], "insufficient_data")
        generate.assert_not_called()

    def test_dashboard_shows_partial_score_and_health_report_activity(self):
        report = _make_report(
            title="Checkup",
            status="needs_review",
            parameters=[
                _verified_parameter(name="Hemoglobin", value=15.0),
                {
                    **_verified_parameter(name="Uncertain test", value=99),
                    "needs_review": True,
                    "confidence": "low",
                },
            ],
        )
        report.health_score = 92.5
        report.save(update_fields=["health_score"])

        response = self.client.get(reverse("aura_app:dashboard"))

        self.assertContains(response, "Partial Score")
        self.assertContains(response, "92")
        self.assertContains(response, "Health Report Added: Checkup")
        self.assertContains(response, "See score breakdown")

    def test_api_upload_returns_partial_score_for_verified_results(self):
        sample_path = Path(__file__).resolve().parent.parent / "media" / "reports" / "sample_basic_health_checkup_report.pdf"
        with tempfile.TemporaryDirectory() as media_root:
            with override_settings(MEDIA_ROOT=media_root):
                response = self.client.post(
                    reverse("aura_app:api_upload"),
                    {
                        "file": SimpleUploadedFile(
                            sample_path.name,
                            sample_path.read_bytes(),
                            content_type="application/pdf",
                        )
                    },
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["extraction_status"], "needs_review")
        self.assertGreater(response.json()["health_score"], 0)

    def test_report_detail_exposes_interactive_result_filters(self):
        report = _make_report(title="Interactive checkup", status="needs_review")

        response = self.client.get(reverse("aura_app:report_detail", args=[report.pk]))

        self.assertContains(response, "All results")
        self.assertContains(response, "Outside range")
        self.assertContains(response, "Needs review")
        self.assertContains(response, 'aria-label="Filter extracted results"')

    def test_report_summary_is_saved_and_regeneration_is_controlled(self):
        report = _make_report()
        summary = {
            "overview": "This report contains a verified result.",
            "tests": [],
            "outside_range": [],
            "unclassified": [],
            "discuss_with_professional": [],
        }
        with patch("aura.views.generate_report_explanation", return_value=summary) as generate:
            response = self.client.post(reverse("aura_app:report_summary", args=[report.pk]))
        self.assertEqual(response.status_code, 302)
        report.refresh_from_db()
        self.assertEqual(report.ai_summary, summary)
        self.assertEqual(generate.call_count, 1)

    def test_weekly_routine_api_returns_seven_days_without_scheduling_them(self):
        payload = _routine_payload()
        with patch("aura.views.generate_weekly_routine", return_value=payload):
            response = self.client.post(reverse("aura_app:api_weekly_routine"), data="{}", content_type="application/json")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["days"]), 7)
        self.assertEqual(Report.objects.count(), 0)

    def test_mood_analysis_endpoint_returns_insufficient_history_without_gemini(self):
        MoodEntry.objects.create(mood="good", energy_level=4, sleep_hours=7)
        with patch("aura.views.generate_mood_analysis", return_value={
            "status": "insufficient_data",
            "analysis": "More mood, energy, and sleep check-ins are needed.",
        }) as analyze:
            response = self.client.post(reverse("aura_app:api_mood_analysis"), data="{}", content_type="application/json")
        self.assertEqual(response.json()["status"], "insufficient_data")
        analyze.assert_called_once()

    def test_chat_endpoint_requires_csrf(self):
        client = Client(enforce_csrf_checks=True)
        response = client.post(
            self.chat_url,
            data=json.dumps({"message": "Hello"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 403)
