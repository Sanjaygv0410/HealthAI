from django.contrib import admin
from .models import Report

@admin.register(Report)
class ReportAdmin(admin.ModelAdmin):
    list_display = ('user', 'title', 'uploaded_at', 'health_score')
    search_fields = ('user__username', 'title')
    list_filter = ('uploaded_at',)
