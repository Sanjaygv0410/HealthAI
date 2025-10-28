from django.db import models
from django.contrib.auth.models import User
from django.core.validators import FileExtensionValidator
from django.utils import timezone

class Report(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    title = models.CharField(max_length=255, default="Health Report")
    description = models.TextField(blank=True)
    file = models.FileField(
        upload_to="reports/",
        validators=[FileExtensionValidator(allowed_extensions=["pdf", "png", "jpg", "jpeg"])]
    )
    file_name = models.CharField(max_length=255, blank=True)
    uploaded_at = models.DateTimeField(default=timezone.now)
    parsed = models.JSONField(null=True, blank=True)
    ai_summary = models.JSONField(null=True, blank=True)
    health_score = models.FloatField(default=0)

    def __str__(self):
        return f"{self.user.username if self.user else 'Anonymous'} - {self.file_name or 'Unnamed Report'}"
