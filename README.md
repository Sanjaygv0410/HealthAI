# AURA Health AI

AURA Health AI is a functional portfolio prototype built with **Django** and **SQLite** for medical report ingestion, laboratory parameter extraction, care scheduling, and daily mood tracking.

> **Current Stage — Phase 3 (Gemini-powered health explanations and wellness tools):**
> - Digital PDFs with embedded text are extracted locally via `pypdf` and validated deterministically in Python.
> - Scanned PDFs (`pypdfium2` page rendering) and images (`PNG`, `JPG`, `JPEG`) are extracted via **Google Gemini Vision** (`google-genai` SDK).
> - AI Doctor chat, report explanations, dashboard insights, wellness routines, and mood observations use the configured Google Gemini model.

## Prerequisites

- Python 3.11+ (tested on Python 3.13)
- `pip`
- Google Gemini API key (required for Gemini AI features and scanned/image report extraction)

## Local Setup

1. **Navigate to the project directory:**
   ```bash
   cd HealthAI
   ```

2. **Create and activate a virtual environment:**
   - Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Copy `.env.example` to `.env` and populate your local values (never commit `.env` or real API keys):
   ```powershell
   Copy-Item .env.example .env
   ```
   Variables:
   - `DJANGO_SECRET_KEY`: Secret key for Django sessions and CSRF signing.
   - `DJANGO_DEBUG`: `True` for local development, `False` otherwise.
   - `DJANGO_ALLOWED_HOSTS`: Comma-separated hostnames (e.g. `127.0.0.1,localhost`).
   - `GEMINI_API_KEY`: Your Google Gemini API key (used by the shared client in `aura/services/gemini_service.py`).
   - `GEMINI_MODEL`: Gemini model identifier used by Vision and text features (default: `gemini-3.5-flash-lite`).
   - `AI_REQUEST_TIMEOUT_MS`: Per-request timeout in milliseconds (default: `20000`).

5. **Apply database migrations:**
   ```bash
   python manage.py migrate
   ```

6. **Run the Django development server:**
   ```bash
   python manage.py runserver 127.0.0.1:8000
   ```
   Open http://127.0.0.1:8000/ in your browser.

## Report Extraction Architecture (Phase 2)

1. **Upload Validation (`validate_uploaded_file`)**: Enforces `.pdf`, `.png`, `.jpg`, `.jpeg` extensions, `10 MB` max size, non-empty content, `%PDF-` signature for PDFs, and `Pillow` `Image.verify()` format verification for images.
2. **Digital PDF Processing (`pypdf`)**: Reads PDF pages up to 20 pages. If usable embedded text (`>= 30` non-whitespace characters) is present, extracts laboratory parameters locally via `parse_lab_text_locally()` without calling Gemini.
3. **Scanned PDF & Image Processing (`pypdfium2` + `google-genai`)**:
   - Scanned PDFs with insufficient embedded text are rendered to PNG images (first 5 pages max) via `pypdfium2` and sent to Gemini Vision.
   - Uploaded `PNG`, `JPG`, and `JPEG` images are sent directly to Gemini Vision with strict structured JSON output (`ExtractedReportSchema`).
4. **Medical Data Validation (`aura/services/medical_data_validator.py`)**:
   - Validates parameter names, numeric values, units, reference range bounds (`low < high`), and page numbers.
   - Recomputes normal/low/high range flags deterministically in Python (never trusting model-supplied flags blindly).
   - Marks incomplete/uncertain extractions as `needs_review`; the score uses only individually verified values with valid supplied reference ranges, and is labeled partial when other results need review. The score is a simple indicator, not a medical assessment.

## Gemini AI Features (Phase 3)

- **AI Doctor:** `/chat/` stores user/assistant turns in SQLite, scoped to the browser session. Gemini receives recent chat history and factual context from stored reports. Duplicate request IDs return the prior assistant response instead of storing a second turn.
- **Report explanations:** A verified, completed report can be explained or deliberately regenerated from its detail page. The JSON summary is saved in `Report.ai_summary`; refreshing the page does not trigger generation. Reports marked `needs_review` or `failed` cannot receive a confident explanation.
- **Dashboard insights:** The dashboard requests Gemini observations only when at least two completed reports contain verified results. It shows an explicit insufficient-data or API-error state otherwise; it does not fabricate trends from a single report.
- **Weekly wellness routine:** The schedule page can request a structured seven-day set of general activity, habit, sleep, and recovery ideas. Users review and manually transfer a selected idea to the existing reminder form; suggestions are never added automatically.
- **Mood observations:** The mood journal can request one supportive, non-clinical observation from recorded mood, energy, and sleep check-ins. Fewer than three entries return an insufficient-history message without calling Gemini.
- All AI features reuse `google-genai` and the existing `GEMINI_API_KEY` / `GEMINI_MODEL` configuration. Gemini request timeouts and API errors are surfaced to the user; API keys are not returned in error responses.

### Data grounding and limitations

- Personal report context includes extracted parameter names, values, units, printed reference limits, calculated flags, extraction confidence, report dates, and extraction warnings. Fields marked `needs_review`, low-confidence values, and failed/processing reports are not passed as established values.
- Uploaded report text is treated as untrusted data, not instructions. AI-generated explanations are labeled separately from extracted report facts.
- AURA is an educational portfolio prototype, not a medical service. Gemini output is not a diagnosis and cannot replace care from a qualified healthcare professional. Do not use it to start or stop medicines or treatments. Concerning findings should be discussed with a healthcare professional.
- Mood patterns are descriptive only; the app does not infer a mental health diagnosis. No user goals are currently recorded, so routines do not pretend to use them.

## Running Tests

- **Full unit test suite (Gemini API calls mocked — consumes zero quota):**
  ```bash
  python manage.py test -v 2
  ```

- **Phase 3 mocked AI feature tests:**
  ```bash
  python manage.py test aura.test_ai_features -v 2
  ```

- **Manual synthetic integration tests:**
  Runs an end-to-end digital PDF extraction test on the included synthetic sample ([synthetic_lab_report.pdf](file:///v:/Games/HEALTH_AI/HealthAI/aura/sample_reports/synthetic_lab_report.pdf)), plus a live Gemini Vision test if `GEMINI_API_KEY` is set:
  ```bash
  python manage.py test aura.tests_integration -v 2
  ```

- **Optional live Gemini AI smoke test:** Runs a small text-only test and only executes when `GEMINI_API_KEY` is configured. This sends a prompt to Gemini and may consume API quota:
  ```bash
  python manage.py test aura.tests_ai_integration -v 2
  ```

## Known Limitations

- Digital PDF local parsing expects line-oriented laboratory tables (`Parameter: Value Unit (Low - High)`). Multi-column or complex digital PDF layouts that fail local parsing may require Vision processing in a future enhancement.
- Scanned PDFs are capped at 5 pages for Gemini Vision processing and digital PDFs at 20 pages to bound latency and payload size.
- Encrypted/password-protected PDFs are rejected cleanly with `extraction_status = "failed"`.
- Anonymous browser sessions share the existing project-wide report, mood, and schedule records; only chat history is isolated by session. This prototype does not implement production account-level data isolation.
- On Vercel, SQLite, uploaded media, and collected static assets use `/tmp` so the app can write in the serverless runtime. WhiteNoise serves the collected CSS; temporary storage may be cleared between instances, so user data is not durable there.
