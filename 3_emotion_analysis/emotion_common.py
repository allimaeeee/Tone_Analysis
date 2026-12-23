"""
emotion_common.py - what the training, validation, testing and labelling scripts share: the seven emotions, the
ready-made model names, scoring, voting, and loading the hand-labelled gold set.

It sits in 3_emotion_analysis/ (not in a sub-folder) so every script of the stage can import it; paths.py puts this
folder on sys.path.
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
from paths import GOLD_FILE, GOLD_LABELS  # noqa: E402

EMOTIONS = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"   # "small"
LARGE = "j-hartmann/emotion-english-roberta-large"            # "large"
LABELS = GOLD_LABELS

# columns the gold file must have (the layout the hand-labelling sheet used in the pilot)
GOLD_COLUMNS = ["#", "From", "Type", "Speaker", "Just before", "SENTENCE TO LABEL", "Just after", "Emotion"]


def load_gold(path=GOLD_FILE):
    """The hand-labelled Harry Potter sentences (rows with a valid emotion only)."""
    import pandas as pd
    path = Path(path)
    if not path.exists():
        sys.exit(f"No Harry Potter hand labels yet: {path} not found.\n"
                 f"Create it with the columns {GOLD_COLUMNS} (see plan.md, Phase 1). "
                 f"Emotion must be one of {EMOTIONS}; rows with another value or none are ignored.")
    df = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in GOLD_COLUMNS if c not in df]
    if missing:
        sys.exit(f"{path} is missing the columns {missing}.")
    df["#"] = pd.to_numeric(df["#"], errors="coerce")
    return df[df["Emotion"].isin(EMOTIONS)].reset_index(drop=True)


def predict(texts, tokenizer, model):
    """Return (emotion, confidence) for each text."""
    import torch
    results = []
    with torch.no_grad():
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


def per_class_recall(truth, guess):
    """{emotion: recall} for the emotions that occur in the truth (watch this, not accuracy: most rows are neutral)."""
    return {e: sum(t == g == e for t, g in zip(truth, guess)) / truth.count(e) for e in EMOTIONS if e in truth}


def vote(guesses, needed):
    """The emotion at least `needed` models agree on, otherwise "uncertain"."""
    emotion, count = Counter(guesses).most_common(1)[0]
    return emotion if count >= needed else "uncertain"
