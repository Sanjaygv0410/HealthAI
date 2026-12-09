from django.contrib.auth.models import User
from django.core.exceptions import ValidationError
from django.core.validators import FileExtensionValidator, MaxValueValidator, MinValueValidator
from django.db import models
from django.utils import timezone


class Report(models.Model):
    EXTRACTION_STATUS_CHOICES = [
        ("pending", "Pending"),
        ("processing", "Processing"),
        ("completed", "Completed"),
        ("needs_review", "Needs Review"),
        ("failed", "Failed"),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    title = models.CharField(max_length=255, default="Health Report")
    description = models.TextField(blank=True)
    file = models.FileField(
        upload_to="reports/",
        validators=[FileExtensionValidator(allowed_extensions=["pdf", "png", "jpg", "jpeg"])],
    )
    file_name = models.CharField(max_length=255, blank=True)
    uploaded_at = models.DateTimeField(default=timezone.now, db_index=True)
    parsed = models.JSONField(null=True, blank=True)
    ai_summary = models.JSONField(null=True, blank=True)
    health_score = models.FloatField(
        default=0,
        validators=[MinValueValidator(0), MaxValueValidator(100)],
    )
    extraction_status = models.CharField(
        max_length=20,
        choices=EXTRACTION_STATUS_CHOICES,
        default="pending",
        db_index=True,
    )
    extraction_method = models.CharField(max_length=40, blank=True, default="")
    extraction_warnings = models.JSONField(default=list, blank=True)
    extraction_error = models.TextField(blank=True, default="")
    processed_at = models.DateTimeField(null=True, blank=True)

    def __str__(self):
        return f"{self.user.username if self.user else 'Anonymous'} - {self.file_name or 'Unnamed Report'}"


class ScheduleItem(models.Model):
    CATEGORY_CHOICES = [
        ("checkup", "Doctor Checkup"),
        ("lab", "Lab Test"),
        ("medication", "Medication"),
        ("wellness", "Wellness & Exercise"),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    title = models.CharField(max_length=200)
    category = models.CharField(max_length=20, choices=CATEGORY_CHOICES, default="checkup")
    scheduled_date = models.DateField(default=timezone.localdate, db_index=True)
    scheduled_time = models.TimeField(null=True, blank=True)
    notes = models.TextField(blank=True)
    completed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["completed", "scheduled_date", "scheduled_time"]

    def clean(self):
        super().clean()
        if not (self.title or "").strip():
            raise ValidationError({"title": "Title cannot be blank."})

    def __str__(self):
        return f"{self.title} ({self.scheduled_date})"


class MoodEntry(models.Model):
    MOOD_CHOICES = [
        ("great", "Great"),
        ("good", "Good"),
        ("neutral", "Neutral"),
        ("low", "Low"),
        ("stressed", "Stressed"),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    mood = models.CharField(max_length=20, choices=MOOD_CHOICES, default="good")
    energy_level = models.PositiveSmallIntegerField(
        default=4,
        validators=[MinValueValidator(1), MaxValueValidator(5)],
    )
    sleep_hours = models.FloatField(
        default=7.5,
        validators=[MinValueValidator(0), MaxValueValidator(24)],
    )
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(default=timezone.now, db_index=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.CheckConstraint(
                condition=models.Q(energy_level__gte=1, energy_level__lte=5),
                name="mood_energy_level_between_1_and_5",
            ),
            models.CheckConstraint(
                condition=models.Q(sleep_hours__gte=0, sleep_hours__lte=24),
                name="mood_sleep_hours_between_0_and_24",
            ),
        ]

    def __str__(self):
        return f"{self.get_mood_display()} - {self.created_at.strftime('%Y-%m-%d')}"


class ChatMessage(models.Model):
    ROLE_CHOICES = [
        ("user", "User"),
        ("assistant", "Assistant"),
    ]

    user = models.ForeignKey(User, on_delete=models.CASCADE, null=True, blank=True)
    conversation_id = models.CharField(max_length=40, db_index=True)
    request_id = models.UUIDField(null=True, blank=True)
    role = models.CharField(max_length=10, choices=ROLE_CHOICES)
    message = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)
    related_report = models.ForeignKey(
        Report,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="chat_messages",
    )

    class Meta:
        ordering = ["created_at", "pk"]
        constraints = [
            models.UniqueConstraint(
                fields=["conversation_id", "request_id", "role"],
                condition=models.Q(request_id__isnull=False),
                name="unique_chat_request_role",
            ),
        ]

    def __str__(self):
        return f"{self.role.title()} message ({self.created_at:%Y-%m-%d %H:%M})"
