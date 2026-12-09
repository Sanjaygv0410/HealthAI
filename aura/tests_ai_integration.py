from unittest import skipUnless

from django.conf import settings
from django.test import SimpleTestCase

from aura.services.ai_service import generate_general_response


@skipUnless(settings.GEMINI_API_KEY, "Set GEMINI_API_KEY to run the live Gemini AI smoke test.")
class LiveGeminiAISmokeTest(SimpleTestCase):
    def test_text_generation_returns_a_nonempty_response(self):
        response = generate_general_response(
            "Reply with a brief greeting. No personal health data is provided.",
            reports=[],
            history=[],
        )
        self.assertIsInstance(response, str)
        self.assertTrue(response.strip())
