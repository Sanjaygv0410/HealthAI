import json
import math
import uuid
from datetime import datetime, time as dt_time

from django.contrib import messages
from django.db import IntegrityError, transaction
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt

from .forms import MoodEntryForm, ReportUploadForm, ScheduleItemForm
from .models import ChatMessage, MoodEntry, Report, ScheduleItem
from .services.ai_service import (
    AIConfigurationError,
    AIResponseError,
    AIServiceError,
    generate_dashboard_insights,
    generate_general_response,
    generate_mood_analysis,
    generate_report_explanation,
    generate_weekly_routine,
    prepare_report_context,
)
from .services.report_processor import ReportValidationError, process_uploaded_report


def _annotate_biomarkers(parsed):
    """
    Build structured biomarker rows from either Phase 2 schema (`parameters` list)
    or legacy dict format, using calculated range flags.
    """
    rows = []
    flagged = 0
    if not isinstance(parsed, dict):
        return rows, flagged

    if isinstance(parsed.get("parameters"), list):
        for param in parsed["parameters"]:
            if not isinstance(param, dict) or not param.get("name"):
                continue
            val = param.get("value")
            unit = param.get("unit")
            ref = param.get("reference_range") if isinstance(param.get("reference_range"), dict) else {}
            low = ref.get("low")
            high = ref.get("high")
            ref_text = ref.get("text")
            if not ref_text:
                if low is not None and high is not None:
                    ref_text = f"{low:g}–{high:g}"
                elif low is not None:
                    ref_text = f">= {low:g}"
                elif high is not None:
                    ref_text = f"<= {high:g}"
                else:
                    ref_text = None

            raw_flag = (param.get("flag") or "unknown").lower()
            if raw_flag == "low":
                status = "LOW"
                badge_class = "warning"
                flagged += 1
            elif raw_flag == "high":
                status = "HIGH"
                badge_class = "danger"
                flagged += 1
            elif raw_flag == "normal":
                status = "NORMAL"
                badge_class = "success"
            else:
                status = "UNKNOWN"
                badge_class = "purple"

            if val is not None and (low is not None or high is not None):
                base_low = low if low is not None else 0
                base_high = high if high is not None else max(val * 1.2, base_low + 1)
                span = max(1, base_high - base_low)
                pct = int(max(6, min(96, ((val - base_low) / span) * 100)))
            else:
                pct = 0

            rows.append({
                "name": param["name"],
                "value": val,
                "unit": unit,
                "low": low,
                "high": high,
                "ref_text": ref_text,
                "status": status,
                "badge_class": badge_class,
                "percent": pct,
                "page": param.get("page"),
                "confidence": param.get("confidence", "medium"),
                "needs_review": bool(param.get("needs_review")),
                "source_text": param.get("source_text"),
            })
        return rows, flagged

    # Legacy dict fallback
    for name, metric in parsed.items():
        if not isinstance(metric, dict) or "value" not in metric:
            continue
        val = metric.get("value", 0)
        unit = metric.get("unit")
        low = metric.get("low")
        high = metric.get("high")
        status = "NORMAL"
        badge_class = "success"
        if low is not None and val < low:
            status = "LOW"
            badge_class = "warning"
            flagged += 1
        elif high is not None and val > high:
            status = "HIGH"
            badge_class = "danger"
            flagged += 1
        span = max(1, (high or 100) - (low or 0))
        pct = int(max(6, min(96, ((val - (low or 0)) / span) * 100)))
        rows.append({
            "name": name,
            "value": val,
            "unit": unit,
            "low": low,
            "high": high,
            "ref_text": f"{low}–{high}" if (low is not None and high is not None) else None,
            "status": status,
            "badge_class": badge_class,
            "percent": pct,
            "page": 1,
            "confidence": "high",
            "needs_review": False,
            "source_text": None,
        })
    return rows, flagged


def _scoreable_biomarkers(biomarkers):
    return [
        item for item in biomarkers
        if item["value"] is not None
        and item["unit"]
        and (item["low"] is not None or item["high"] is not None)
        and not item["needs_review"]
        and item["confidence"] in {"high", "medium"}
    ]


# ---------- VIEWS ----------

def dashboard(request):
    reports = list(Report.objects.order_by('-uploaded_at')[:10])
    latest = reports[0] if reports else None

    biomarkers, _ = _annotate_biomarkers(latest.parsed if latest else None)
    scoreable_biomarkers = _scoreable_biomarkers(biomarkers)

    ring_radius = 84
    ring_circumference = round(2 * math.pi * ring_radius, 2)

    if (
        latest
        and latest.extraction_status in {"completed", "needs_review"}
        and latest.health_score > 0
        and scoreable_biomarkers
    ):
        score_value = int(max(0, min(100, round(latest.health_score))))
        ring_offset = round(ring_circumference * (1 - score_value / 100.0), 2)
        status_color = "#39845A" if score_value >= 75 else ("#F2A33A" if score_value >= 50 else "#E84A55")
        if latest.extraction_status == "needs_review":
            status_label = "Partial Score"
            status_tone = "warning"
            status_message = (
                f"Reference-range estimate from {len(scoreable_biomarkers)} verified result(s). "
                f"{len(biomarkers) - len(scoreable_biomarkers)} result(s) were excluded pending review."
            )
        else:
            status_label = "Reference Score"
            status_tone = "success" if score_value >= 75 else ("warning" if score_value >= 50 else "danger")
            status_message = (
                f"Calculated from {len(scoreable_biomarkers)} verified result(s) in {latest.file_name}. "
                "This is a simple reference-range indicator, not a medical assessment."
            )
    elif latest and latest.extraction_status == "needs_review":
        score_value = None
        ring_offset = ring_circumference
        status_label = "Needs Review"
        status_tone = "warning"
        status_color = "#F2A33A"
        status_message = (
        f"Extracted {len(biomarkers)} parameter(s) from {latest.file_name}, but none had enough verified information to calculate a score."
        )
    elif latest and latest.extraction_status == "failed":
        score_value = None
        ring_offset = ring_circumference
        status_label = "Extraction Failed"
        status_tone = "danger"
        status_color = "#E84A55"
        status_message = latest.extraction_error or f"Unable to extract laboratory parameters from {latest.file_name}."
    elif latest:
        score_value = None
        ring_offset = ring_circumference
        status_label = "Pending"
        status_tone = "neutral"
        status_color = "#A64DFF"
        status_message = f"{latest.file_name} is stored and awaiting extraction."
    else:
        score_value = None
        ring_offset = ring_circumference
        status_label = "No Data"
        status_tone = "neutral"
        status_color = "#A64DFF"
        status_message = "Upload your first health report to extract parameters and calculate your score."

    activities = []
    for idx, rpt in enumerate(reports[:6]):
        is_latest = idx == 0
        report_biomarkers, _ = _annotate_biomarkers(rpt.parsed)
        report_scoreable_count = len(_scoreable_biomarkers(report_biomarkers))
        if rpt.health_score > 0 and report_scoreable_count:
            if rpt.extraction_status == "needs_review":
                summary = (
                    f"{rpt.file_name} • Partial score {int(round(rpt.health_score))}/100 "
                    f"from {report_scoreable_count} verified result(s)"
                )
                badge = f"Partial {int(round(rpt.health_score))}/100"
                badge_tone = "warning"
            else:
                summary = f"{rpt.file_name} • Score {int(round(rpt.health_score))}/100"
                badge = f"{int(round(rpt.health_score))}/100"
                badge_tone = "success" if rpt.health_score >= 75 else ("warning" if rpt.health_score >= 50 else "danger")
        elif rpt.extraction_status == "needs_review":
            count = len((rpt.parsed or {}).get("parameters", [])) if isinstance(rpt.parsed, dict) else 0
            summary = f"{rpt.file_name} • {count} param(s) extracted (needs review)"
            badge = "Needs Review"
            badge_tone = "warning"
        elif rpt.extraction_status == "failed":
            summary = f"{rpt.file_name} • Extraction failed"
            badge = "Failed"
            badge_tone = "danger"
        else:
            summary = f"{rpt.file_name} • Pending"
            badge = "Pending"
            badge_tone = "purple"

        activities.append({
            "icon": "file-text" if is_latest else "activity",
            "tone": "purple" if is_latest else "indigo",
            "title": f"Health Report Added: {rpt.title}",
            "summary": summary,
            "badge": badge,
            "badge_tone": badge_tone,
            "timestamp": rpt.uploaded_at,
            "date_display": rpt.uploaded_at.strftime("%b %d, %Y"),
            "url": reverse("aura_app:report_detail", args=[rpt.pk]),
        })

    for entry in MoodEntry.objects.order_by('-created_at')[:5]:
        note_part = f" — {entry.notes[:48]}" if entry.notes else ""
        activities.append({
            "icon": "smile",
            "tone": "success",
            "title": f"Mood Entry: {entry.get_mood_display()}",
            "summary": f"Energy {entry.energy_level}/5 • Sleep {entry.sleep_hours}h{note_part}",
            "badge": entry.get_mood_display(),
            "badge_tone": "purple",
            "timestamp": entry.created_at,
            "date_display": entry.created_at.strftime("%b %d, %Y"),
            "url": f"{reverse('aura_app:mood_journal')}?entry={entry.pk}",
        })

    today = timezone.localdate()
    tz = timezone.get_current_timezone()
    for item in ScheduleItem.objects.filter(scheduled_date=today)[:5]:
        item_time = item.scheduled_time or dt_time(9, 0)
        dt_naive = datetime.combine(item.scheduled_date, item_time)
        dt_aware = timezone.make_aware(dt_naive, tz) if timezone.is_naive(dt_naive) else dt_naive
        state_text = "Completed" if item.completed else "Today's Routine"
        activities.append({
            "icon": "calendar-check" if item.completed else "calendar",
            "tone": "warning" if not item.completed else "success",
            "title": item.title,
            "summary": f"{item.get_category_display()} • {state_text}",
            "badge": "Done" if item.completed else "Today",
            "badge_tone": "success" if item.completed else "warning",
            "timestamp": dt_aware,
            "date_display": item.scheduled_date.strftime("%b %d, %Y"),
            "url": f"{reverse('aura_app:schedule')}?item={item.pk}",
        })

    activities.sort(key=lambda a: a["timestamp"], reverse=True)
    activities = activities[:8]

    verified_reports = [
        report for report in reports
        if report.extraction_status == "completed"
        and prepare_report_context([report])[0]["verified_parameters"]
    ]

    context = {
        "active_nav": "dashboard",
        "reports": reports,
        "latest": latest,
        "score_value": score_value,
        "scoreable_biomarkers": scoreable_biomarkers,
        "score_excluded_count": max(0, len(biomarkers) - len(scoreable_biomarkers)),
        "ring_radius": ring_radius,
        "ring_circumference": ring_circumference,
        "ring_offset": ring_offset,
        "status_label": status_label,
        "status_tone": status_tone,
        "status_color": status_color,
        "status_message": status_message,
        "activities": activities,
        "dashboard_insight_available": len(verified_reports) >= 2,
    }
    return render(request, "aura_app/dashboard.html", context)


def report_detail(request, pk):
    report = get_object_or_404(Report, pk=pk)
    biomarkers, flagged_count = _annotate_biomarkers(report.parsed)
    scoreable_biomarkers = _scoreable_biomarkers(biomarkers)
    parsed_meta = report.parsed if isinstance(report.parsed, dict) else {}
    return render(request, "aura_app/report_detail.html", {
        "active_nav": "dashboard",
        "report": report,
        "biomarkers": biomarkers,
        "scoreable_biomarkers": scoreable_biomarkers,
        "score_excluded_count": max(0, len(biomarkers) - len(scoreable_biomarkers)),
        "flagged_count": flagged_count,
        "report_date": parsed_meta.get("report_date"),
        "document_type": parsed_meta.get("document_type"),
    })


def report_summary(request, pk):
    if request.method != "POST":
        return JsonResponse({"error": "POST method required."}, status=405)
    report = get_object_or_404(Report, pk=pk)
    if report.extraction_status != "completed":
        messages.warning(request, "An AI explanation is available only for a successfully verified extraction.")
        return redirect("aura_app:report_detail", pk=pk)
    try:
        report.ai_summary = generate_report_explanation(report)
        report.save(update_fields=["ai_summary"])
    except (AIConfigurationError, AIResponseError, AIServiceError) as exc:
        messages.warning(request, str(exc))
    else:
        messages.success(request, "AI report explanation generated from verified extracted values.")
    return redirect("aura_app:report_detail", pk=pk)


def upload_report(request):
    if request.method == "POST":
        form = ReportUploadForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                result = process_uploaded_report(
                    request.FILES['file'],
                    title=form.cleaned_data.get('title', ''),
                    description=form.cleaned_data.get('description', ''),
                    user=request.user,
                )
            except ReportValidationError as exc:
                form.add_error('file', str(exc))
            else:
                if result.extraction_status == "failed":
                    messages.warning(request, result.message)
                else:
                    messages.success(request, result.message)
                return redirect("aura_app:report_detail", pk=result.report.pk)
    else:
        form = ReportUploadForm()
    return render(request, "aura_app/upload.html", {
        "active_nav": "upload",
        "form": form,
    })


def chat_view(request):
    if not request.session.session_key:
        request.session.create()
    conversation_id = request.session.session_key
    latest = Report.objects.order_by('-uploaded_at').first()
    biomarkers, _ = _annotate_biomarkers(latest.parsed if latest else None)
    conversation_messages = ChatMessage.objects.filter(
        conversation_id=conversation_id,
    ).select_related("related_report")
    return render(request, "aura_app/chat.html", {
        "active_nav": "chat",
        "latest": latest,
        "biomarkers": biomarkers,
        "conversation_messages": conversation_messages,
    })


def schedule_view(request):
    if request.method == "POST":
        form = ScheduleItemForm(request.POST)
        if form.is_valid():
            with transaction.atomic():
                item = form.save(commit=False)
                if request.user.is_authenticated:
                    item.user = request.user
                item.full_clean()
                item.save()
            messages.success(request, "Schedule item added.")
            return redirect("aura_app:schedule")
    else:
        form = ScheduleItemForm()

    items = ScheduleItem.objects.all()
    pending_count = items.filter(completed=False).count()
    completed_count = items.filter(completed=True).count()
    highlight_id = request.GET.get("item")
    highlight_id = int(highlight_id) if highlight_id and highlight_id.isdigit() else None
    return render(request, "aura_app/schedule.html", {
        "active_nav": "schedule",
        "form": form,
        "items": items,
        "pending_count": pending_count,
        "completed_count": completed_count,
        "highlight_id": highlight_id,
    })


def toggle_schedule(request, pk):
    if request.method == "POST":
        with transaction.atomic():
            item = get_object_or_404(ScheduleItem, pk=pk)
            item.completed = not item.completed
            item.save(update_fields=["completed"])
    return redirect("aura_app:schedule")


def delete_schedule(request, pk):
    if request.method == "POST":
        with transaction.atomic():
            item = get_object_or_404(ScheduleItem, pk=pk)
            item.delete()
        messages.success(request, "Schedule item removed.")
    return redirect("aura_app:schedule")


def mood_journal_view(request):
    if request.method == "POST":
        form = MoodEntryForm(request.POST)
        if form.is_valid():
            with transaction.atomic():
                entry = form.save(commit=False)
                if request.user.is_authenticated:
                    entry.user = request.user
                entry.full_clean()
                entry.save()
            messages.success(request, "Mood entry logged.")
            return redirect("aura_app:mood_journal")
    else:
        form = MoodEntryForm()

    entries = list(MoodEntry.objects.all()[:20])
    recent_entries = list(reversed(entries[:7]))
    energy_labels = [e.created_at.strftime("%b %d") for e in recent_entries]
    energy_values = [e.energy_level for e in recent_entries]
    sleep_values = [e.sleep_hours for e in recent_entries]
    avg_energy = round(sum(e.energy_level for e in entries) / len(entries), 1) if entries else 0
    avg_sleep = round(sum(e.sleep_hours for e in entries) / len(entries), 1) if entries else 0
    highlight_id = request.GET.get("entry")
    highlight_id = int(highlight_id) if highlight_id and highlight_id.isdigit() else None

    return render(request, "aura_app/mood_journal.html", {
        "active_nav": "mood",
        "form": form,
        "entries": entries,
        "avg_energy": avg_energy,
        "avg_sleep": avg_sleep,
        "energy_labels_json": json.dumps(energy_labels),
        "energy_values_json": json.dumps(energy_values),
        "sleep_values_json": json.dumps(sleep_values),
        "highlight_id": highlight_id,
    })


def settings_view(request):
    return render(request, "aura_app/settings.html", {
        "active_nav": "settings",
        "total_reports": Report.objects.count(),
        "total_schedule": ScheduleItem.objects.count(),
        "total_moods": MoodEntry.objects.count(),
    })


# ---------- API ENDPOINTS ----------

@csrf_exempt
def api_upload(request):
    """Accept file via POST (fetch/XHR) using the consolidated Phase 2 report processor."""
    if request.method != "POST":
        return JsonResponse({"error": "POST method required."}, status=405)

    uploaded_file = request.FILES.get('file')
    title = request.POST.get('title', '')
    description = request.POST.get('description', '')

    try:
        result = process_uploaded_report(
            uploaded_file,
            title=title,
            description=description,
            user=request.user,
        )
    except ReportValidationError as exc:
        return JsonResponse({"error": str(exc)}, status=400)

    scored = result.report.health_score > 0
    return JsonResponse({
        "id": result.report.id,
        "file_name": result.report.file_name,
        "parsed": result.report.parsed,
        "health_score": result.report.health_score if scored else None,
        "ai_summary": result.report.ai_summary,
        "extraction_status": result.extraction_status,
        "extraction_method": result.extraction_method,
        "warnings": result.warnings,
        "error": result.error or None,
        "unextracted_fields": result.unextracted_fields,
        "message": result.message,
    })


def api_chat(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST method required."}, status=405)

    try:
        body = json.loads(request.body.decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("JSON object expected")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON request body."}, status=400)

    message = body.get("message")
    if not isinstance(message, str) or not message.strip():
        return JsonResponse({"error": "Message cannot be empty."}, status=400)
    if len(message) > 4000:
        return JsonResponse({"error": "Message must be 4,000 characters or fewer."}, status=400)

    raw_request_id = body.get("request_id")
    try:
        request_id = uuid.UUID(str(raw_request_id)) if raw_request_id else uuid.uuid4()
    except (ValueError, TypeError, AttributeError):
        return JsonResponse({"error": "request_id must be a valid UUID."}, status=400)

    if not request.session.session_key:
        request.session.create()
    conversation_id = request.session.session_key
    existing_user_message = ChatMessage.objects.filter(
        conversation_id=conversation_id,
        request_id=request_id,
        role="user",
    ).first()
    if existing_user_message:
        existing_reply = ChatMessage.objects.filter(
            conversation_id=conversation_id,
            request_id=request_id,
            role="assistant",
        ).first()
        if existing_reply:
            return JsonResponse({
                "reply": existing_reply.message,
                "ai_status": "ok",
                "duplicate": True,
            })
        return JsonResponse({"error": "This message is already being processed."}, status=409)

    previous_messages = list(
        ChatMessage.objects.filter(conversation_id=conversation_id)
        .order_by("-created_at", "-pk")[:20]
    )
    history = [
        {"role": item.role, "message": item.message}
        for item in reversed(previous_messages)
    ]
    reports = list(Report.objects.order_by("-uploaded_at")[:10])
    related_report = reports[0] if reports else None
    try:
        reply = generate_general_response(message.strip(), reports=reports, history=history)
    except AIConfigurationError as exc:
        return JsonResponse({"error": str(exc), "ai_status": "unavailable"}, status=503)
    except AIResponseError as exc:
        return JsonResponse({"error": str(exc), "ai_status": "invalid_response"}, status=502)
    except AIServiceError as exc:
        return JsonResponse({"error": str(exc), "ai_status": "unavailable"}, status=503)

    try:
        with transaction.atomic():
            ChatMessage.objects.create(
                user=request.user if request.user.is_authenticated else None,
                conversation_id=conversation_id,
                request_id=request_id,
                role="user",
                message=message.strip(),
                related_report=related_report,
            )
            ChatMessage.objects.create(
                user=request.user if request.user.is_authenticated else None,
                conversation_id=conversation_id,
                request_id=request_id,
                role="assistant",
                message=reply,
                related_report=related_report,
            )
    except IntegrityError:
        existing_reply = ChatMessage.objects.filter(
            conversation_id=conversation_id,
            request_id=request_id,
            role="assistant",
        ).first()
        if existing_reply:
            return JsonResponse({
                "reply": existing_reply.message,
                "ai_status": "ok",
                "duplicate": True,
            })
        return JsonResponse({"error": "This message was submitted more than once."}, status=409)

    return JsonResponse({"reply": reply, "ai_status": "ok", "duplicate": False})


def _require_post(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST method required."}, status=405)
    return None


def _ai_error_response(exc):
    if isinstance(exc, AIConfigurationError):
        status = 503
        ai_status = "unavailable"
    elif isinstance(exc, AIResponseError):
        status = 502
        ai_status = "invalid_response"
    else:
        status = 503
        ai_status = "unavailable"
    return JsonResponse({"error": str(exc), "ai_status": ai_status}, status=status)


def api_dashboard_insights(request):
    method_error = _require_post(request)
    if method_error:
        return method_error
    reports = list(Report.objects.order_by("-uploaded_at")[:10])
    verified_reports = [
        report for report in reports
        if report.extraction_status == "completed"
        and prepare_report_context([report])[0]["verified_parameters"]
    ]
    if len(verified_reports) < 2:
        return JsonResponse({
            "status": "insufficient_data",
            "overview": "Personalized report insights need at least two completed reports with verified results.",
            "observations": [],
        })
    try:
        insights = generate_dashboard_insights(verified_reports)
    except AIServiceError as exc:
        return _ai_error_response(exc)
    return JsonResponse({"status": "generated", **insights})


def api_weekly_routine(request):
    method_error = _require_post(request)
    if method_error:
        return method_error
    moods = list(reversed(list(MoodEntry.objects.order_by("-created_at")[:14])))
    reports = list(Report.objects.order_by("-uploaded_at")[:10])
    try:
        routine = generate_weekly_routine(moods, reports=reports)
    except AIServiceError as exc:
        return _ai_error_response(exc)
    return JsonResponse({"status": "generated", **routine})


def api_mood_analysis(request):
    method_error = _require_post(request)
    if method_error:
        return method_error
    moods = list(MoodEntry.objects.order_by("-created_at")[:14])
    try:
        result = generate_mood_analysis(moods)
    except AIServiceError as exc:
        return _ai_error_response(exc)
    return JsonResponse(result)
