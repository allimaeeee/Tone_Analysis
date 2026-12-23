"""Compare the ready-made DistilRoBERTa emotion model with the hand labels.

    python3 test_emotion_model.py

Reads labels/emotion_labels_done.csv and writes labels/emotion_model_results.csv.
Rows with no label, or labelled "unsure", are left out of the scores.
"""
import random
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
LABELS = Path(__file__).parent / "labels"
EMOTIONS = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]


@torch.no_grad()
def predict(texts, tokenizer, model):
    """Return (emotion, confidence) for each text."""
    results = []
    for i in range(0, len(texts), 32):
        batch = tokenizer(texts[i:i + 32], truncation=True, padding=True, return_tensors="pt")
        best = model(**batch).logits.softmax(-1).max(-1)
        results += [(model.config.id2label[int(k)], round(float(p), 3))
                    for p, k in zip(best.values, best.indices)]
    return results


def score(truth, guess):
    """Accuracy, macro F1 (every emotion counts equally) and neutral-vs-emotional accuracy."""
    pairs = list(zip(truth, guess))
    f1s = []
    for e in EMOTIONS:
        tp = sum(t == g == e for t, g in pairs)
        wrong = sum((t == e) != (g == e) for t, g in pairs)
        if e in truth:
            f1s.append(2 * tp / (2 * tp + wrong))
    return {"accuracy": sum(t == g for t, g in pairs) / len(pairs),
            "macro_f1": sum(f1s) / len(f1s),
            "neutral_or_not": sum((t == "neutral") == (g == "neutral") for t, g in pairs) / len(pairs)}


def main():
    df = pd.read_csv(LABELS / "emotion_labels_done.csv", keep_default_na=False)
    df = df[df["Emotion"].isin(EMOTIONS)].reset_index(drop=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()

    sentence = df["SENTENCE TO LABEL"].str.replace("’", "'")
    before = df["Just before"].str.replace("’", "'").str.replace("\n", " ")
    df["model"], df["confidence"] = zip(*predict(sentence.tolist(), tokenizer, model))
    df["model_with_context"], df["confidence_with_context"] = zip(
        *predict((before + " " + sentence).str.strip().tolist(), tokenizer, model))
    df["always_neutral"] = "neutral"

    for name, part in (("first 50 rows", df[df["#"] <= 50]), ("all labelled rows", df)):
        print(f"\n{name}: {len(part)} scored")
        truth = part["Emotion"].tolist()
        for column in ("always_neutral", "model", "model_with_context"):
            guess = part[column].tolist()
            rng = random.Random(42)
            boot = []
            for _ in range(2000):
                pick = [rng.randrange(len(truth)) for _ in truth]
                boot.append(sum(truth[i] == guess[i] for i in pick) / len(truth))
            boot.sort()
            s = score(truth, guess)
            print(f"  {column:<20} accuracy {s['accuracy']:.2f} (likely {boot[50]:.2f}-{boot[1949]:.2f})"
                  f" | macro F1 {s['macro_f1']:.2f} | neutral or not {s['neutral_or_not']:.2f}")
    print("\nRows = your label, columns = model (sentence only)")
    print(pd.crosstab(df["Emotion"], df["model"]).to_string())

    df[["#", "From", "Type", "Speaker", "SENTENCE TO LABEL", "Emotion", "model", "confidence",
        "model_with_context", "confidence_with_context"]].to_csv(
        LABELS / "emotion_model_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
