"""
Two ways to get a neutral class, compared on the hand labels outside the test set:

  cut-off      our SST-2 model (positive/negative only), calling a sentence neutral when |sentiment_score| < cut-off
  three-class  a ready-made model that has a neutral class (MODEL below, trained on tweets)

    python3 2_sentiment_analysis/validation/compare_neutral.py

Needs 1_preprocessing/goldlabel/emotion_labels_done.csv with two columns beyond the emotion ones: Sentiment (positive, negative,
neutral) and Split (train, validation, test). The train and validation rows are read (neither method is trained on them), so
the test rows stay unseen.

The cut-off is chosen by cross-validation: each fold is labelled with a cut-off picked on the other folds, so the
cut-off method is not scored on the rows that set it. Text is prepared as in label_sentiment.py. Nothing is
fine-tuned here; that is only worth doing if both methods do badly.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from paths import GOLD_FILE, SENTIMENT_OUT, spoken_text     # importing paths lets the next line work
from label_sentiment import add_sentiment

MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
# the model's main branch has no safetensors file, which transformers needs when torch is older than 2.6. This is the
# commit on top of main that adds one, made by Hugging Face's conversion bot.
REVISION = "d616e2bdfcdb0ca89d9b6efc4909e1db063af290"
CLASSES = ["negative", "neutral", "positive"]
SEED, FOLDS = 42, 5


def load(path):
    """The train and validation rows with a valid sentiment label."""
    if not path.exists():
        sys.exit(f"{path} not found. Make the hand labels first (next_steps.md, Step 2).")
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in ["#", "From", "Type", "SENTENCE TO LABEL", "Sentiment", "Split"] if c not in df]
    if missing:
        sys.exit(f"{path} is missing the columns {missing}.")
    df["truth"] = df["Sentiment"].str.strip().str.lower()
    df = df[df["Split"].str.strip().str.lower().isin(["train", "validation"]) & df["truth"].isin(CLASSES)].reset_index(drop=True)
    if len(df) < FOLDS:
        sys.exit(f"Only {len(df)} labelled train or validation rows in {path}; need at least {FOLDS}.")
    df["source"] = df["From"].str.split(":").str[0].str.strip().str.lower()
    df["type"] = df["Type"].str.strip().str.lower().str.replace(" ", "_")
    df["sentence"] = df["SENTENCE TO LABEL"]
    return df


def macro_f1(truth, guess):
    """Mean F1 over the classes that occur in the truth."""
    f1 = []
    for c in CLASSES:
        t, g = truth == c, guess == c
        if t.any():
            f1.append(2 * (t & g).sum() / (t.sum() + g.sum()))
    return float(np.mean(f1))


def apply_cutoff(values, cutoff):
    return np.where(np.abs(values) < cutoff, "neutral", np.where(values > 0, "positive", "negative"))


def best_cutoff(values, truth):
    """The cut-off with the highest macro F1. 0 means nothing is neutral."""
    sizes = np.unique(np.abs(values))
    options = np.concatenate([[0.0], (sizes[:-1] + sizes[1:]) / 2, [sizes[-1] + 1e-6]])
    return float(max(options, key=lambda c: macro_f1(truth, apply_cutoff(values, c))))


def cross_validated(values, truth):
    fold = np.random.default_rng(SEED).permutation(len(values)) % FOLDS
    guess = np.empty(len(values), dtype=object)
    for k in range(FOLDS):
        guess[fold == k] = apply_cutoff(values[fold == k], best_cutoff(values[fold != k], truth[fold != k]))
    return guess


def three_class(df):
    """The three-class model's labels. Quoted sentences are averaged by length, as label_sentiment.py does."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval()
    order = [model.config.label2id[c] for c in CLASSES]
    guesses = []
    for text, source, kind in zip(df["sentence"], df["source"], df["type"]):
        parts = [text]
        if source == "book" and kind == "dialogue":
            parts = re.split(r"(?<=[.?!…])\s+(?=\w)", spoken_text(text))
        batch = tokenizer([p.replace("’", "'") for p in parts], truncation=True, max_length=128, padding=True,
                          return_tensors="pt")
        with torch.no_grad():
            p = model(**batch).logits.softmax(-1).numpy()
        guesses.append(CLASSES[int(np.average(p, axis=0, weights=[len(x) for x in parts])[order].argmax())])
    return np.array(guesses, dtype=object)


def report(df, methods):
    """One row per method and group: macro F1 and the recall of each class."""
    groups = {"all": np.ones(len(df), bool)}
    for key, rows in df.groupby(["source", "type"]):
        groups[" ".join(key)] = df.index.isin(rows.index)
    out = []
    for group, mask in groups.items():
        truth = df["truth"].to_numpy()[mask]
        for name, guess in methods.items():
            row = {"group": group, "method": name, "n": len(truth), "macro_f1": macro_f1(truth, guess[mask])}
            for c in CLASSES:
                row[f"recall_{c}"] = (guess[mask][truth == c] == c).mean() if (truth == c).any() else np.nan
            out.append(row)
    return pd.DataFrame(out).round(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gold", type=Path, default=GOLD_FILE)
    parser.add_argument("--out", type=Path, default=SENTIMENT_OUT / "neutral_comparison.csv")
    args = parser.parse_args()

    df = load(args.gold)
    truth = df["truth"].to_numpy()
    values = add_sentiment(df)["sentiment_score"].to_numpy(float)
    methods = {
        "always neutral": np.full(len(df), "neutral", dtype=object),
        "two-class (now)": apply_cutoff(values, 0.0),
        "cut-off": cross_validated(values, truth),
        "three-class": three_class(df),
    }
    table = report(df, methods)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    print(f"\nCut-off to use if that method wins (picked on all {len(df)} rows used): "
          f"{best_cutoff(values, truth):.4f}\nSaved to {args.out}")


if __name__ == "__main__":
    main()
