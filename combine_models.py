"""
Combine three free emotion models and compare them with the hand labels.

    python3 combine_models.py

  small       ready-made DistilRoBERTa, sees the sentences before
  large       ready-made RoBERTa-large, sees the sentences before
  distilbert  the one we trained (models/emotion_distilbert), sentence only

Two rules decide when to trust a label; everything else becomes "uncertain":
  majority    at least 2 of the 3 models agree
  unanimous   all 3 agree
Writes labels/emotion_combined_results.csv.
"""
from collections import Counter

import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from test_emotion_model import EMOTIONS, LABELS, MODEL_NAME, predict, score
from train_emotion_model import OUT

LARGE = "j-hartmann/emotion-english-roberta-large"


def run(name, texts):
    """Load one model, label the texts, and let it go again (saves memory)."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    return [emotion for emotion, _ in predict(texts, tokenizer, model)]


def vote(guesses, needed):
    emotion, count = Counter(guesses).most_common(1)[0]
    return emotion if count >= needed else "uncertain"


def show(name, truth, guesses):
    kept = [(t, g) for t, g in zip(truth, guesses) if g != "uncertain"]
    t, g = zip(*kept)
    right = sum(a == b for a, b in kept)
    neutral = sum(a == "neutral" for a in t)
    print(f"  {name:<24} labels {len(kept):>2}/{len(truth)} | right {right:>2} ({right / len(kept):.0%})"
          f" | always neutral would get {neutral / len(kept):.0%} | macro F1 {score(t, g)['macro_f1']:.2f}")


def main():
    df = pd.read_csv(LABELS / "emotion_labels_done.csv", keep_default_na=False)
    df = df[df["Emotion"].isin(EMOTIONS)].reset_index(drop=True)
    sentence = df["SENTENCE TO LABEL"].str.replace("’", "'")
    before = df["Just before"].str.replace("’", "'").str.replace("\n", " ")
    context = (before + " " + sentence).str.strip()

    df["small"] = run(MODEL_NAME, context.tolist())
    df["large"] = run(LARGE, context.tolist())
    df["large_sentence_only"] = run(LARGE, sentence.tolist())
    df["distilbert"] = run(OUT, sentence.tolist())
    votes = df[["small", "large", "distilbert"]].to_numpy().tolist()
    df["majority"] = [vote(v, 2) for v in votes]
    df["unanimous"] = [vote(v, 3) for v in votes]
    df["small_and_distilbert"] = [vote([v[0], v[2]], 2) for v in votes]

    truth = df["Emotion"].tolist()
    print(f"\nCompared with your labels ({len(df)} sentences)")
    columns = ["small", "large", "large_sentence_only", "distilbert",
               "small_and_distilbert", "majority", "unanimous"]
    for column in columns:
        show(column, truth, df[column].tolist())
    print("\nRows = your label, columns = majority")
    print(pd.crosstab(df["Emotion"], df["majority"]).to_string())
    df[["#", "From", "Type", "Speaker", "SENTENCE TO LABEL", "Emotion"] + columns].to_csv(
        LABELS / "emotion_combined_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
