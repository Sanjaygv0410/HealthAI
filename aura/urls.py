from django.urls import path
from . import views

app_name = "aura_app"

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('reports/<int:pk>/', views.report_detail, name='report_detail'),
    path('reports/<int:pk>/summary/', views.report_summary, name='report_summary'),
    path('upload/', views.upload_report, name='upload_report'),
    path('chat/', views.chat_view, name='chat'),
    path('schedule/', views.schedule_view, name='schedule'),
    path('schedule/<int:pk>/toggle/', views.toggle_schedule, name='toggle_schedule'),
    path('schedule/<int:pk>/delete/', views.delete_schedule, name='delete_schedule'),
    path('mood/', views.mood_journal_view, name='mood_journal'),
    path('settings/', views.settings_view, name='settings'),
    path('api/upload/', views.api_upload, name='api_upload'),
    path('api/chat/', views.api_chat, name='api_chat'),
    path('api/dashboard-insights/', views.api_dashboard_insights, name='api_dashboard_insights'),
    path('api/weekly-routine/', views.api_weekly_routine, name='api_weekly_routine'),
    path('api/mood-analysis/', views.api_mood_analysis, name='api_mood_analysis'),
]
