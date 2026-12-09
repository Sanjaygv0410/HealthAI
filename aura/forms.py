from django import forms

from .models import MoodEntry, Report, ScheduleItem
from .services.report_processor import ReportValidationError, validate_uploaded_file


class ReportUploadForm(forms.ModelForm):
    class Meta:
        model = Report
        fields = ['title', 'description', 'file']
        widgets = {
            'title': forms.TextInput(attrs={
                'class': 'aura-input',
                'placeholder': 'e.g. Annual Blood Panel, Lipid Profile',
            }),
            'description': forms.Textarea(attrs={
                'class': 'aura-textarea',
                'rows': 3,
                'placeholder': 'Optional notes, symptoms, or clinic details...',
            }),
            'file': forms.ClearableFileInput(attrs={
                'class': 'aura-file-input',
                'accept': '.pdf,.png,.jpg,.jpeg',
            }),
        }

    def clean_file(self):
        uploaded_file = self.cleaned_data.get('file')
        try:
            validate_uploaded_file(uploaded_file)
        except ReportValidationError as exc:
            raise forms.ValidationError(str(exc)) from exc
        return uploaded_file


class ScheduleItemForm(forms.ModelForm):
    class Meta:
        model = ScheduleItem
        fields = ['title', 'category', 'scheduled_date', 'scheduled_time', 'notes']
        widgets = {
            'title': forms.TextInput(attrs={
                'class': 'aura-input',
                'placeholder': 'e.g. Vitamin D Follow-up Lab',
            }),
            'category': forms.Select(attrs={'class': 'aura-select'}),
            'scheduled_date': forms.DateInput(attrs={'class': 'aura-input', 'type': 'date'}),
            'scheduled_time': forms.TimeInput(attrs={'class': 'aura-input', 'type': 'time'}),
            'notes': forms.Textarea(attrs={
                'class': 'aura-textarea',
                'rows': 2,
                'placeholder': 'Preparation instructions or reminders...',
            }),
        }

    def clean_title(self):
        title = (self.cleaned_data.get('title') or '').strip()
        if not title:
            raise forms.ValidationError("Please enter a schedule item title.")
        return title


class MoodEntryForm(forms.ModelForm):
    class Meta:
        model = MoodEntry
        fields = ['mood', 'energy_level', 'sleep_hours', 'notes']
        widgets = {
            'mood': forms.Select(attrs={'class': 'aura-select'}),
            'energy_level': forms.NumberInput(attrs={
                'class': 'aura-input',
                'min': 1,
                'max': 5,
            }),
            'sleep_hours': forms.NumberInput(attrs={
                'class': 'aura-input',
                'min': 0,
                'max': 24,
                'step': 0.5,
            }),
            'notes': forms.Textarea(attrs={
                'class': 'aura-textarea',
                'rows': 3,
                'placeholder': 'How are you feeling today? Note triggers, energy, or wins...',
            }),
        }
