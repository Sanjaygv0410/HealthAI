from django.contrib import admin
from .models import ChatMessage, MoodEntry, Report, ScheduleItem


@admin.register(Report)
class ReportAdmin(admin.ModelAdmin):
    list_display = ('user', 'title', 'extraction_status', 'extraction_method', 'uploaded_at', 'health_score')
    search_fields = ('user__username', 'title', 'file_name')
    list_filter = ('extraction_status', 'extraction_method', 'uploaded_at')


@admin.register(ScheduleItem)
class ScheduleItemAdmin(admin.ModelAdmin):
    list_display = ('title', 'category', 'scheduled_date', 'scheduled_time', 'completed')
    list_filter = ('category', 'completed', 'scheduled_date')
    search_fields = ('title', 'notes')


@admin.register(MoodEntry)
class MoodEntryAdmin(admin.ModelAdmin):
    list_display = ('mood', 'energy_level', 'sleep_hours', 'created_at')
    list_filter = ('mood', 'created_at')


@admin.register(ChatMessage)
class ChatMessageAdmin(admin.ModelAdmin):
    list_display = ('role', 'conversation_id', 'created_at', 'related_report')
    list_filter = ('role', 'created_at')
    search_fields = ('message', 'conversation_id')
