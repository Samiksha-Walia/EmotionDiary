# diary/models.py
from django.db import models

class Entry(models.Model):
    text = models.TextField()
    created_at = models.DateTimeField(auto_now_add=True)
    sentiment_score = models.FloatField(null=True, blank=True)
    dominant_emotion = models.CharField(max_length=64, null=True, blank=True)
    emotion_probs = models.JSONField(null=True, blank=True)
    multi_emotions = models.TextField(blank=True, null=True)
    sentiment_label = models.CharField(max_length=20, blank=True, null=True)
    keywords = models.TextField(blank=True, null=True)
    embeddings = models.JSONField(null=True, blank=True)



    def __str__(self):
        return f"Entry {self.pk} @ {self.created_at:%Y-%m-%d %H:%M}"
