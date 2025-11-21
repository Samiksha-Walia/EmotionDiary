# evaluate.py
import os
import json
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_recall_fscore_support,
)

# --- Config ---
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
CSV_PATH = "demo_test.csv"      # path to demo dataset
BATCH_SIZE = 8
OUTPUT_PRED_CSV = "predictions_output.csv"
OUTPUT_CONF_MATRIX = "confusion_matrix.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Load model & tokenizer ---
print("Loading model:", MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

# get model labels
id2label = {int(k): v for k, v in model.config.id2label.items()}
model_labels = [id2label[i] for i in range(len(id2label))]
print("Model labels:", model_labels)

# --- Load dataset ---
if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Demo CSV not found at {CSV_PATH}. Create it first.")

df = pd.read_csv(CSV_PATH)

# Basic sanity
if 'text' not in df.columns or 'label' not in df.columns:
    raise ValueError("CSV must have columns: text,label")

# Filter to rows where label is in model_labels
df['label'] = df['label'].astype(str)
df_filtered = df[df['label'].isin(model_labels)].copy()

dropped = len(df) - len(df_filtered)
if dropped > 0:
    print(f"Warning: {dropped} rows had labels not present in the model and were dropped.")
    missing = sorted(set(df['label'].unique()) - set(model_labels))
    print("Missing labels in model:", missing)

if df_filtered.empty:
    raise ValueError("No valid test rows remain after filtering. Check label names vs model labels.")

texts = df_filtered['text'].tolist()
true_labels = df_filtered['label'].tolist()

# --- Inference (batched) ---
all_preds = []
all_probs = []

for i in tqdm(range(0, len(texts), BATCH_SIZE), desc="Infer batches"):
    batch_texts = texts[i:i+BATCH_SIZE]
    inputs = tokenizer(batch_texts, return_tensors="pt", truncation=True, padding=True, max_length=256)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1).cpu().tolist()
        preds = [model_labels[int(torch.tensor(p).argmax())] for p in probs]  # predicted label names
    all_preds.extend(preds)
    all_probs.extend(probs)

# --- Metrics ---
accuracy = accuracy_score(true_labels, all_preds)
precision, recall, f1, support = precision_recall_fscore_support(true_labels, all_preds, labels=model_labels, zero_division=0)
report = classification_report(true_labels, all_preds, labels=model_labels, zero_division=0)

print("\n=== EVALUATION SUMMARY ===")
print(f"Samples evaluated: {len(true_labels)}")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification report (only labels present in test will show per-class rows):\n")
print(report)

# Macro F1 / Precision / Recall
macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(true_labels, all_preds, average='macro', zero_division=0)
print(f"\nMacro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1:        {macro_f1:.4f}")

# Save predictions (text, true_label, pred_label, probs_json)
out_rows = []
for t, y_true, y_pred, probs in zip(texts, true_labels, all_preds, all_probs):
    out_rows.append({
        'text': t,
        'true_label': y_true,
        'pred_label': y_pred,
        'probs': json.dumps({model_labels[i]: float(probs[i]) for i in range(len(probs))})
    })

pd.DataFrame(out_rows).to_csv(OUTPUT_PRED_CSV, index=False)
print(f"\nSaved detailed predictions to: {OUTPUT_PRED_CSV}")

# Confusion matrix (rows=true, cols=pred) only including labels present in test set
unique_labels_in_test = sorted(list(set(true_labels)))
cm = confusion_matrix(true_labels, all_preds, labels=unique_labels_in_test)
cm_df = pd.DataFrame(cm, index=unique_labels_in_test, columns=unique_labels_in_test)
cm_df.to_csv(OUTPUT_CONF_MATRIX)
print(f"Saved confusion matrix to: {OUTPUT_CONF_MATRIX}")

print("\nDone.")
