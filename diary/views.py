# diary/views.py
from django.shortcuts import render, redirect, get_object_or_404
from django.urls import reverse
from .models import Entry
from .forms import EntryForm
from .nlp_helper import analyze_text

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io, base64
from datetime import datetime
from collections import Counter

def index(request):
    entries = Entry.objects.order_by('-created_at')[:50]
    return render(request, 'diary/index.html', {'entries': entries})

def new_entry(request):
    if request.method == 'POST':
        form = EntryForm(request.POST)
        if form.is_valid():
            entry = form.save(commit=False)
            entry.save()  # save first to create an id and timestamp
            # analyze
            res = analyze_text(entry.text)
            entry.dominant_emotion = res['dominant']
            entry.emotion_probs = res['probs']
            entry.sentiment_score = res['sentiment_score']
            entry.save()
            return redirect(reverse('entry_detail', args=[entry.pk]))
    else:
        form = EntryForm()
    return render(request, 'diary/entry_form.html', {'form': form})

def entry_detail(request, pk):
    entry = get_object_or_404(Entry, pk=pk)
    return render(request, 'diary/entry_detail.html', {'entry': entry})

def trend_plot(request):
    # Plot counts of dominant emotions over all entries
    entries = Entry.objects.order_by('created_at')
    if not entries:
        # Return a placeholder
        return render(request, 'diary/trend_empty.html')

    emotions = [e.dominant_emotion or 'unknown' for e in entries]
    dates = [e.created_at.date() for e in entries]
    # Count by date+emotion for a simple plot: X axis dates, stacked counts
    date_labels = sorted(list({d for d in dates}))
    emotion_set = sorted(list({em for em in emotions}))
    counts_by_date = {d: Counter() for d in date_labels}
    for e in entries:
        counts_by_date[e.created_at.date()][e.dominant_emotion or 'unknown'] += 1

    # Prepare data for stacked bar
    import numpy as np
    xs = list(range(len(date_labels)))
    stack = []
    for emo in emotion_set:
        vals = [counts_by_date[d].get(emo, 0) for d in date_labels]
        stack.append(vals)

    plt.figure(figsize=(8,3))
    bottom = np.zeros(len(date_labels))
    for vals in stack:
        plt.bar(xs, vals, bottom=bottom)
        bottom += np.array(vals)
    plt.xticks(xs, [d.strftime('%b %d') for d in date_labels], rotation=45, ha='right')
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    return render(request, 'diary/index.html', {
        'entries': Entry.objects.order_by('-created_at')[:50],
        'trend_image': image_base64
    })
