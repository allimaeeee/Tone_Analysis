"""Compare the ready-made DistilRoBERTa emotion model with the hand labels.

    python3 3_emotion_analysis/testing/test_emotion_model.py

Reads 1_preprocessing/goldlabel/emotion_labels_done.csv (the Harry Potter hand labels) and writes
labels/emotion_model_results.csv.
Rows with no label, or labelled "unsure", are left out of the scores.
"""
import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import paths  # noqa: E402,F401  (puts 3_emotion_analysis/ on sys.path for the import below)
from emotion_common import add_split_option, EMOTIONS, LABELS, MODEL_NAME, load_gold, per_class_recall, predict, score, score_sets


def main():
    parser = argparse.ArgumentParser()
    add_split_option(parser)
    split = parser.parse_args().split
    df = load_gold(split)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).eval()

    sentence = df["SENTENCE TO LABEL"].str.replace("’", "'")
    before = df["Just before"].str.replace("’", "'").str.replace("\n", " ")
    df["model"], df["confidence"] = zip(*predict(sentence.tolist(), tokenizer, model))
    df["model_with_context"], df["confidence_with_context"] = zip(
        *predict((before + " " + sentence).str.strip().tolist(), tokenizer, model))
    df["always_neutral"] = "neutral"

    for name, part in ((f"labelled {split} rows", df),):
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
            m = score_sets(part["emotions"].tolist(), [{g} for g in guess])
            print(f"  {'':<20} counting other emotions: any match {m['any_match']:.2f} | macro F1 {m['macro_f1']:.2f}")
    print("\nRecall per emotion, model with context (watch the non-neutral ones, not accuracy):")
    print({e: round(r, 2) for e, r in per_class_recall(df["Emotion"].tolist(), df["model_with_context"].tolist()).items()})
    print("\nRows = your label, columns = model (sentence only)")
    print(pd.crosstab(df["Emotion"], df["model"]).to_string())

    LABELS.mkdir(parents=True, exist_ok=True)
    df[["#", "From", "Type", "Speaker", "SENTENCE TO LABEL", "Emotion", "model", "confidence",
        "model_with_context", "confidence_with_context"]].to_csv(
        LABELS / "emotion_model_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
