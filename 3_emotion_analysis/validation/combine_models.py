"""
Combine three free emotion models and compare them with the hand labels.

    python3 3_emotion_analysis/validation/combine_models.py

  small       ready-made DistilRoBERTa, sees the sentences before
  large       ready-made RoBERTa-large, sees the sentences before
  distilbert  the one we trained (models/emotion_distilbert), sentence only

The Harry Potter hand labels (1_preprocessing/goldlabel/emotion_labels_done.csv) are the yardstick.

Two rules decide when to trust a label; everything else becomes "uncertain":
  majority    at least 2 of the 3 models agree
  unanimous   all 3 agree
Writes labels/emotion_combined_results.csv.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from paths import EMOTION_MODEL as OUT
from emotion_common import add_split_option, LARGE, LABELS, MODEL_NAME, load_gold, per_class_recall, predict, score, score_sets, vote


def run(name, texts):
    """Load one model, label the texts, and let it go again (saves memory)."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval()
    return [emotion for emotion, _ in predict(texts, tokenizer, model)]


def show(name, truth, guesses):
    kept = [(t, g) for t, g in zip(truth, guesses) if g != "uncertain"]
    t, g = zip(*kept)
    right = sum(a == b for a, b in kept)
    neutral = sum(a == "neutral" for a in t)
    print(f"  {name:<24} labels {len(kept):>2}/{len(truth)} | right {right:>2} ({right / len(kept):.0%})"
          f" | always neutral would get {neutral / len(kept):.0%} | macro F1 {score(t, g)['macro_f1']:.2f}")


def main():
    parser = argparse.ArgumentParser()
    add_split_option(parser)
    split = parser.parse_args().split
    df = load_gold(split)
    if not Path(OUT).exists():
        raise SystemExit(f"{OUT} not found. Train it first:  python3 3_emotion_analysis/training/train_emotion_model.py")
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
    print(f"\nCompared with your labels ({len(df)} {split} sentences)")
    columns = ["small", "large", "large_sentence_only", "distilbert",
               "small_and_distilbert", "majority", "unanimous"]
    for column in columns:
        show(column, truth, df[column].tolist())
    print("\nCounting other emotions (every row, \"uncertain\" counts as no emotion)")
    for column in columns:
        m = score_sets(df["emotions"].tolist(), [{g} - {"uncertain"} for g in df[column]])
        print(f"  {column:<24} any match {m['any_match']:.0%} | macro F1 {m['macro_f1']:.2f}")
    kept = df[df["majority"] != "uncertain"]
    print("\nRecall per emotion, majority vote (labelled rows only):",
          {e: round(r, 2) for e, r in per_class_recall(kept["Emotion"].tolist(), kept["majority"].tolist()).items()})
    print("\nRows = your label, columns = majority")
    print(pd.crosstab(df["Emotion"], df["majority"]).to_string())
    LABELS.mkdir(parents=True, exist_ok=True)
    df[["#", "From", "Type", "Speaker", "SENTENCE TO LABEL", "Emotion"] + columns].to_csv(
        LABELS / "emotion_combined_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
