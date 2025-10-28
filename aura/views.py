import os
import json
import random
from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from .models import Report
from .forms import ReportForm  # fixed import name


# ---------- MOCKS: replace these with real OCR/AI calls for production ----------
def mock_ocr_parse(file_path, filename=''):
    """
    Fake parser: returns a dict of metrics. For demo, if filename contains 'sample' use fixed values.
    Replace with Tesseract / Google Vision or server-side PDF parsing.
    """
    if 'sample' in filename.lower():
        return {
            "Hemoglobin": {"value": 13.2, "unit": "g/dL", "low": 13.5, "high": 17.5},
            "Vitamin D": {"value": 16, "unit": "ng/mL", "low": 20, "high": 50},
            "Cholesterol": {"value": 210, "unit": "mg/dL", "low": 0, "high": 200},
            "Fasting Glucose": {"value": 95, "unit": "mg/dL", "low": 70, "high": 100},
        }
    # fallback random data
    vd = int(8 + random.random() * 40)
    chol = int(150 + random.random() * 110)
    return {
        "Hemoglobin": {"value": round(12 + random.random() * 3, 1), "unit": "g/dL", "low": 13.5, "high": 17.5},
        "Vitamin D": {"value": vd, "unit": "ng/mL", "low": 20, "high": 50},
        "Cholesterol": {"value": chol, "unit": "mg/dL", "low": 0, "high": 200},
    }


def calc_health_score(metrics):
    """Quick numeric score based on deviation from reference ranges."""
    score = 100
    for _, m in metrics.items():
        low = m.get('low', 0) or 0
        high = m.get('high', 0) or 0
        val = m.get('value', 0)
        if low and val < low:
            score -= int(((low - val) / max(1, low)) * 18)
        if high and val > high:
            score -= int(((val - high) / max(1, high)) * 18)
    return max(10, score)


def mock_ai_summary(parsed):
    """
    Create human-readable summary lines for demo.
    Replace with real LLM integration for clinical summaries.
    """
    lines = []
    for k, m in parsed.items():
        status = 'NORMAL'
        if 'low' in m and m['value'] < m['low']:
            status = 'LOW'
        elif 'high' in m and m['value'] > m['high']:
            status = 'HIGH'
        lines.append(f"{k}: {m['value']} {m.get('unit', '')} — {status}")

    # basic suggestions
    suggestions = []
    if parsed.get('Vitamin D', {}).get('value', 0) < 20:
        suggestions.append("Vitamin D low — spend 15–20 min in sunlight daily; consider D3 supplement after consulting a doctor.")
    if parsed.get('Cholesterol', {}).get('value', 0) > 200:
        suggestions.append("Cholesterol borderline — reduce saturated fats, add soluble fiber, and do moderate cardio.")
    if parsed.get('Hemoglobin', {}).get('value', 0) < parsed.get('Hemoglobin', {}).get('low', 13.5):
        suggestions.append("Hemoglobin slightly low — consider iron-rich foods; follow up in 8–12 weeks.")

    return lines + suggestions


# ---------- VIEWS ----------

def dashboard(request):
    reports = list(Report.objects.order_by('-uploaded_at')[:10])
    latest = reports[0] if reports else None
    context = {"reports": reports, "latest": latest}
    return render(request, "aura_app/dashboard.html", context)


def upload_report(request):
    if request.method == "POST":
        form = ReportForm(request.POST, request.FILES)
        if form.is_valid():
            rpt = form.save(commit=False)
            rpt.file_name = request.FILES['file'].name
            rpt.save()
            # mock OCR + AI pipeline
            parsed = mock_ocr_parse(rpt.file.path, filename=rpt.file_name)
            rpt.parsed = parsed
            rpt.health_score = calc_health_score(parsed)
            rpt.ai_summary = mock_ai_summary(parsed)
            rpt.save()
            return redirect("aura_app:dashboard")
    else:
        form = ReportForm()
    return render(request, "aura_app/upload.html", {"form": form})


def chat_view(request):
    return render(request, "aura_app/chat.html")


# ---------- API ENDPOINTS ----------

@csrf_exempt
def api_upload(request):
    """Accept file via POST (fetch/XHR). Saves and returns parsed JSON."""
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)
    f = request.FILES.get('file')
    if not f:
        return JsonResponse({"error": "no file"}, status=400)

    rpt = Report.objects.create(file=f, file_name=f.name)
    parsed = mock_ocr_parse(rpt.file.path, filename=rpt.file_name)
    rpt.parsed = parsed
    rpt.health_score = calc_health_score(parsed)
    rpt.ai_summary = mock_ai_summary(parsed)
    rpt.save()

    return JsonResponse({
        "id": rpt.id,
        "parsed": parsed,
        "health_score": rpt.health_score,
        "ai_summary": rpt.ai_summary
    })


@csrf_exempt
def api_chat(request):
    """
    Simple mocked chat endpoint.
    Replace logic with OpenAI or any medical LLM in production.
    """
    if request.method != "POST":
        return JsonResponse({"error": "POST only"}, status=405)

    try:
        body = json.loads(request.body.decode())
        message = body.get("message", "")
    except Exception:
        return JsonResponse({"error": "invalid json"}, status=400)

    m = message.lower()
    if "vitamin" in m:
        reply = "Vitamin D is low — try sunlight 15–20 min and consider diet/supplement after consulting a clinician."
    elif "cholesterol" in m:
        reply = "Cholesterol is slightly high. Reduce fried and processed foods; add fiber and moderate cardio."
    else:
        reply = "I can help interpret your latest report. Try asking about 'Vitamin D' or 'Cholesterol'."

    return JsonResponse({"reply": reply})
