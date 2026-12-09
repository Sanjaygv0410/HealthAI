from .models import Report


def quick_health_context(request):
    """Provide global Quick Health metrics for the persistent sidebar across all pages."""
    latest = Report.objects.order_by('-uploaded_at').first()
    if latest:
        if latest.extraction_status == "completed" and latest.health_score > 0:
            score = f"{int(round(latest.health_score))}/100"
        elif latest.extraction_status == "needs_review":
            score = (
                f"Partial {int(round(latest.health_score))}/100"
                if latest.health_score > 0 else "Review"
            )
        elif latest.extraction_status == "failed":
            score = "Failed"
        else:
            score = "Pending"
        last_checkup = latest.uploaded_at.strftime("%b %d, %Y")
    else:
        score = "—"
        last_checkup = "No checkups"
    return {
        "sidebar_health_score": score,
        "sidebar_last_checkup": last_checkup,
        "sidebar_latest_report": latest,
    }
