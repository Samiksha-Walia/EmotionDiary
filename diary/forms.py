# diary/forms.py
from django import forms
from .models import Entry

class EntryForm(forms.ModelForm):
    class Meta:
        model = Entry
        fields = ['text']
        widgets = {
            'text': forms.Textarea(attrs={'rows':6, 'class': 'form-control'}),
        }
        labels = {
            'text': 'Your Diary Entry',
        }