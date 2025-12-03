"""from typing import Dict, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

def analyze_text(text: str) -> Dict[str, Any]:
    #Return a dict of {label:probability}, dominant label, and sentiment_score (pos-neg).
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).squeeze().tolist()

    if isinstance(probs, float):
        probs = [probs]

    result: Dict[str, float] = {labels[i]: float(probs[i]) for i in range(len(probs))}
    dominant = max(result, key=lambda k: result[k], default="unknown")

    positive = ['joy', 'love', 'relief', 'admiration']
    negative = ['anger', 'sadness', 'disgust', 'fear', 'annoyance']

    pos_score = sum(result.get(k, 0.0) for k in positive)
    neg_score = sum(result.get(k, 0.0) for k in negative)
    sentiment_score = pos_score - neg_score

    return {
        'probs': result,
        'dominant': dominant,
        'sentiment_score': sentiment_score
    }
"""

#-------------------------------------------------------------------

from typing import Dict, Any
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import re
import spacy
import matplotlib.pyplot as plt

# ===============================
# 1️⃣ Load Models
# ===============================
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

nlp_spacy = spacy.load("en_core_web_sm")  

labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

# ===============================
# 2️⃣ Preprocessing Function
# ===============================
def preprocess_text(text: str) -> str:
    #Clean and normalize input text.
    text = text.lower().strip()
    text = re.sub(r"http\S+", "", text)  
    text = re.sub(r"[^a-z\s']", "", text)  
    return text

# ===============================
# 3️⃣ Emotion Analysis
# ===============================
def analyze_text(text: str) -> Dict[str, Any]:
    #Return emotion probabilities, dominant emotion, and sentiment score.
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).squeeze().tolist()

    if isinstance(probs, float):
        probs = [probs]

    result = {labels[i]: float(probs[i]) for i in range(len(probs))}
    dominant = max(result, key=lambda k: result[k], default="unknown")

    positive = ['joy', 'love', 'relief', 'admiration']
    negative = ['anger', 'sadness', 'disgust', 'fear', 'annoyance']

    pos_score = sum(result.get(k, 0.0) for k in positive)
    neg_score = sum(result.get(k, 0.0) for k in negative)
    sentiment_score = pos_score - neg_score

    return {
        'probs': result,
        'dominant': dominant,
        'sentiment_score': sentiment_score
    }

# ===============================
# 4️⃣ Keyword Extraction
# ===============================
def extract_keywords(text: str):
    #Extract nouns and proper nouns from the text as keywords.
    doc = nlp_spacy(text)
    return list(set([token.text for token in doc if token.pos_ in ['NOUN', 'PROPN']]))

# ===============================
# 5️⃣ Visualization
# ===============================
def plot_emotions(result: Dict[str, Any]):
    #Visualize emotion probabilities.
    labels = list(result['probs'].keys())
    probs = list(result['probs'].values())
    plt.barh(labels, probs)
    plt.title(f"Dominant Emotion: {result['dominant']}")
    plt.xlabel("Probability")
    plt.ylabel("Emotion")
    plt.show()

# ===============================
# 6️⃣ Full NLP Pipeline
# ===============================
def nlp_pipeline(text: str) -> Dict[str, Any]:
    cleaned = preprocess_text(text)
    emotion_data = analyze_text(cleaned)
    keywords = extract_keywords(cleaned)
    return {
        'original': text,
        'cleaned': cleaned,
        'emotion_analysis': emotion_data,
        'keywords': keywords
    }

# ===============================
# 7️⃣ Example Usage
# ===============================
if __name__ == "__main__":
    text = input("Enter text: ")
    output = nlp_pipeline(text)

    print("\n--- NLP Pipeline Output ---")
    print(f"Original: {output['original']}")
    print(f"Cleaned: {output['cleaned']}")
    print(f"Dominant Emotion: {output['emotion_analysis']['dominant']}")
    print(f"Sentiment Score: {output['emotion_analysis']['sentiment_score']:.2f}")
    print(f"Keywords: {', '.join(output['keywords'])}")
    print("\nEmotion Probabilities:")
    for k, v in output['emotion_analysis']['probs'].items():
        print(f"  {k}: {v:.3f}")

    plot_emotions(output['emotion_analysis'])
