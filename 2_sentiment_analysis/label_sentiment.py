"""
Add 'sentiment' and 'sentiment_score' to the combined Harry Potter sentences.

build_combined_dataset.py calls add_sentiment() on every rebuild, so there is nothing to run by hand.

  sentiment_score   P(positive) - P(negative), from -1 (negative) to 1 (positive)
  sentiment         positive if the score is above 0, else negative (the model has no neutral class)

Scene headings and transitions are left empty. A book dialogue row is scored on the words inside its quotes only (the tag
is narration, and film lines have none), as the length-weighted average of the quoted sentences. The model is DistilBERT trained on movie reviews (SST-2), so it is out
of domain for this text and has not been checked against Harry Potter hand labels.

Scores are saved by sentence text in output/sentiment_scores_sst2.csv. Only sentences that are not in that file are
scored (needs torch and transformers), and progress is saved as it goes, so a stopped run carries on where it was.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from paths import spoken_text

MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
CACHE = Path(__file__).resolve().parent / "output" / "sentiment_scores_sst2.csv"
SKIP = ["scene_heading", "transition"]
CHUNK, BATCH = 4096, 64


def score(texts):
    """Score the texts and add them to the cache, one chunk at a time."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError:
        raise SystemExit(f"{len(texts):,} sentences have no sentiment score yet. Scoring them needs torch and "
                         "transformers: pip install torch transformers, then rebuild.")
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval().to(device)
    texts = sorted(texts, key=len)          # similar lengths together is faster
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(texts), CHUNK):
        chunk, values = texts[start:start + CHUNK], []
        for i in range(0, len(chunk), BATCH):
            batch = tokenizer([t.replace("’", "'") for t in chunk[i:i + BATCH]], truncation=True, max_length=128,
                              padding=True, pad_to_multiple_of=16, return_tensors="pt").to(device)
            with torch.no_grad():
                p = model(**batch).logits.softmax(-1).cpu().numpy()
            values.extend(p[:, 1] - p[:, 0])
        pd.DataFrame({"sentence": chunk, "sentiment_score": np.round(values, 4)}).to_csv(
            CACHE, mode="a", header=not CACHE.exists(), index=False, encoding="utf-8")
        print(f"  sentiment: scored {start + len(chunk):,} of {len(texts):,} new sentences", flush=True)


def cached():
    if not CACHE.exists():
        return pd.Series(dtype=float)
    saved = pd.read_csv(CACHE, keep_default_na=False, encoding="utf-8")
    return saved.drop_duplicates("sentence").set_index("sentence")["sentiment_score"]


def add_sentiment(df):
    """Return df with the two sentiment columns filled in."""
    df = df.copy()
    wanted = ~df["type"].isin(SKIP)
    parts = df.loc[wanted, "sentence"].map(lambda s: [s])
    quoted = wanted & (df["source"] == "book") & (df["type"] == "dialogue")
    parts.loc[df.index[quoted]] = df.loc[quoted, "sentence"].map(lambda s: re.split(r"(?<=[.?!…])\s+(?=\w)", spoken_text(s)))
    parts = parts.explode()
    known = cached()
    new = [t for t in parts.drop_duplicates() if t not in known.index]
    if new:
        score(new)
        known = cached()
    size = parts.str.len()
    total = (parts.map(known) * size).groupby(level=0).sum()
    df["sentiment_score"] = (total / size.groupby(level=0).sum()).round(4).reindex(df.index)
    label = pd.Series(np.where(df["sentiment_score"] > 0, "positive", "negative"), index=df.index)
    df["sentiment"] = label.where(df["sentiment_score"].notna())
    return df
