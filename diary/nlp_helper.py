from typing import Dict, Any, List
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel
import torch
import torch.nn.functional as F
import re
import spacy
import emoji
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np

# ===============================
# 1️⃣ Load Models
# ===============================
EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"

emotion_tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL)
emotion_model = AutoModelForSequenceClassification.from_pretrained(EMOTION_MODEL)

sentiment_tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
sentiment_model = AutoModelForSequenceClassification.from_pretrained(SENTIMENT_MODEL)

nlp_spacy = spacy.load("en_core_web_sm")

emotion_labels = [emotion_model.config.id2label[i] for i in range(emotion_model.config.num_labels)]
sentiment_labels = ["negative", "neutral", "positive"]

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embed_tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL)
embed_model = AutoModel.from_pretrained(EMBED_MODEL)


# ===============================
# 2️⃣ Preprocessing Function
# ===============================
def preprocess_text(text: str) -> str:
    text = text.lower().strip()
    text = emoji.replace_emoji(text, replace="")
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-z\s.,?!']", "", text)
    return text


# ===============================
# 3️⃣ Emotion Analysis
# ===============================

def analyze_emotions(text: str) -> Dict[str, Any]:
    inputs = emotion_tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = emotion_model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).squeeze().tolist()

    probs_dict = {emotion_labels[i]: float(probs[i]) for i in range(len(probs))}
    
    # Multi-label threshold
    threshold = 0.20
    multi_emotions = [lbl for lbl, p in probs_dict.items() if p >= threshold]
    
    if not multi_emotions:
        multi_emotions = [max(probs_dict, key=lambda k: probs_dict[k])]

    return {
        "probabilities": probs_dict,
        "dominant": max(probs_dict, key=lambda k: probs_dict[k]),
        "multi_emotions": multi_emotions
    }


def analyze_sentiment(text: str) -> Dict[str, Any]:
    inputs = sentiment_tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        logits = sentiment_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0].tolist()

    sentiment = sentiment_labels[np.argmax(probs)]

    return {
        "sentiment": sentiment,
        "negative": probs[0],
        "neutral": probs[1],
        "positive": probs[2]
    }

def extract_embeddings(text: str):
    inputs = embed_tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = embed_model(**inputs)
        # Mean pooling
        embeddings = outputs.last_hidden_state.mean(dim=1).squeeze().tolist()
    return embeddings

def extract_keywords(text: str) -> List[str]:
    doc = nlp_spacy(text)
    nouns = [token.text for token in doc if token.pos_ in ("NOUN", "PROPN")]
    noun_phrases = [chunk.text for chunk in doc.noun_chunks]
    keywords = list(set(nouns + noun_phrases))
    return keywords


topic_model = BERTopic(min_topic_size=2, verbose=False)

def compute_topics(text_list: List[str]):
    if len(text_list) < 3:
        return None  # not enough data
    topics, probs = topic_model.fit_transform(text_list)

    embeds = [extract_embeddings(preprocess_text(t)) for t in text_list]

    topic_info = topic_model.get_topic_info()
    return topic_info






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
    """Process text through the full NLP pipeline."""
    import time
    start_time = time.time()
    
    cleaned = preprocess_text(text)
    
    # Process in parallel where possible
    emotion = analyze_emotions(cleaned)
    sentiment = analyze_sentiment(cleaned)
    keywords = extract_keywords(cleaned)
    embedding = extract_embeddings(cleaned)
    
    if __debug__:
        print(f"NLP Pipeline completed in {time.time() - start_time:.2f} seconds")
    
    return {
        "original": text,
        "cleaned": cleaned,
        "emotion": emotion,
        "sentiment": sentiment,
        "keywords": keywords,
        "embedding": embedding,
    }

# Example usage (for testing)
if __name__ == "__main__":
    test_text = "I'm feeling really happy and excited about this new project!"
    output = nlp_pipeline(test_text)
    
    print("\n--- NLP Pipeline Output ---")
    print(f"Original: {output['original']}")
    print(f"Cleaned: {output['cleaned']}")
    print(f"Dominant Emotion: {output['emotion']['dominant']}")
    print(f"Sentiment: {output['sentiment']['sentiment']} (Positive: {output['sentiment']['positive']:.2f}, Negative: {output['sentiment']['negative']:.2f})")
    print(f"Keywords: {', '.join(output['keywords'])}")
    print("\nEmotion Probabilities:")
    for k, v in output['emotion']['probabilities'].items():
        print(f"  {k}: {v:.3f}")
