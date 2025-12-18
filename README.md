# 📝 AI Diary — Emotion-aware NLP Diary (Django)
AI Diary is a small Django app that analyzes personal journal entries using NLP and emotion/sentiment models. It provides automated insights, entry classification, and embeddings for downstream tasks (search, clustering, recommendations).

## 🚀 Features
- 📝 Journal Management: Create, edit, and view diary entries via a Django UI.
- 🧠 Emotion & Sentiment Analysis: Analyze entries for emotions and overall sentiment.
- 📌 Keyword Extraction: Extract salient keywords from entries for tagging and search.
- 🔎 Embeddings & Similarity: Compute sentence/entry embeddings for semantic search and clustering.
- 📊 Evaluation Tools: Scripts to evaluate classifier performance and output confusion matrices.
- 📁 CSV Import / Export: Save and inspect predictions and evaluation outputs in CSV form.

## 🛠️ Built With
- Python 3
- Django
- scikit-learn, joblib
- pandas, numpy
- spaCy / transformers (embedding utilities)
- OpenCV (optional, if using webcam-based features)

## 📁 Directory Structure (key files)

```plaintext
project-root/
├── manage.py                 # Django CLI
├── db.sqlite3                # Development database
├── requirements.txt          # Python dependencies
├── ai_diary/                 # Django project settings
│   ├── settings.py
│   └── urls.py
├── diary/                    # Main app
│   ├── models.py             # Entry models, embeddings, metadata
│   ├── views.py              # Views and endpoints
│   ├── forms.py              # Entry forms
│   ├── nlp_helper.py         # NLP utilities (preprocessing, features)
│   ├── nlp_helper1.py        # Alternative/legacy NLP helpers
│   ├── evaluate.py           # Evaluation scripts (confusion matrix, metrics)
│   ├── predictions_output.csv # Example predictions
│   ├── confusion_matrix.csv  # Example evaluation output
│   └── templates/diary/      # HTML templates (index, entry_form, detail)
└── static/                   # CSS and static assets
```

## ⚙️ Setup Instructions

```bash
# Clone the repo
git clone https://github.com/Samiksha-Walia/EmotionDiary.git
cd ai_diary_py

# Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
source venv/bin/activate  # macOS / Linux

#Install dependencies
pip install -r requirements.txt

#Apply migrations and run the dev server
python manage.py migrate
python manage.py runserver
```
(Optional) Precompute embeddings or load models
- Use `diary/nlp_helper.py` to compute embeddings or text features.
- Place any pretrained model files referenced by the helpers into the `diary/` folder.

 


## 🔒 Permissions & Notes
- Internet access: for any third-party APIs or model downloads.
- Webcam / Microphone: only required if you enable optional multimodal features; otherwise not needed.

## 📌 Typical Workflows
- Add a journal entry via the web UI → system computes emotion/sentiment + keywords.
- Run `python diary/evaluate.py` to regenerate evaluation CSVs and the confusion matrix.
- Use `diary/nlp_helper.py` to compute or refresh embeddings used for similarity search.

## 📌 Future Improvements
- Add API endpoints for programmatic access (REST).
- Add user authentication and per-user diaries.
- Improve models: experiment with transformer embeddings and fine-tuned classifiers.
- Add a semantic search UI that uses precomputed embeddings.

👤 Author
**Samiksha Walia**
[GitHub](https://github.com/Samiksha-Walia) • [LinkedIn](https://linkedin.com/in/samiksha-walia)



## ⭐ Show Your Support

If this project supports your research or learning, ⭐ the repository and share your experience!
