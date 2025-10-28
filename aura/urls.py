from django.urls import path
from . import views

app_name = "aura_app"

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('upload/', views.upload_report, name='upload_report'),
    path('chat/', views.chat_view, name='chat'),
    path('api/upload/', views.api_upload, name='api_upload'),
    path('api/chat/', views.api_chat, name='api_chat'),
]
