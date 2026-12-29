"""
emotion_common.py - what the training, validation, testing and labelling scripts share: the seven emotions, the
ready-made model names, scoring, voting, and loading the hand-labelled gold set.

It sits in 3_emotion_analysis/ (not in a sub-folder) so every script of the stage can import it; paths.py puts this
folder on sys.path.
"""
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
from paths import GOLD_FILE, GOLD_LABELS  # noqa: E402

EMOTIONS = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"   # "small"
LARGE = "j-hartmann/emotion-english-roberta-large"            # "large"
LABELS = GOLD_LABELS

# columns the gold file must have (the pilot's layout). "Other emotions" is optional and read if present.
GOLD_COLUMNS = ["#", "From", "Type", "Speaker", "Just before", "SENTENCE TO LABEL", "Just after", "Emotion"]


# 60% train, 20% validation, 20% test. Dealt out in this order, so small groups get a mix too.
SPLIT_CYCLE = ["train", "validation", "train", "test", "train"]


def split_rows(rows, keys):
    """The split of each row: rows are lined up by `keys` and dealt out along SPLIT_CYCLE, so each group is divided
    about 60/20/20 and the totals are exact when the number of rows is a multiple of 5."""
    import pandas as pd
    order = rows.sort_values(keys, kind="stable").index
    return pd.Series([SPLIT_CYCLE[i % len(SPLIT_CYCLE)] for i in range(len(order))], index=order)


def parse_others(text, primary):
    """The extra emotions in an "Other emotions" cell ("fear; surprise"). Stops on anything that would be lost."""
    others = {part.strip().lower() for part in re.split(r"[;,]", text) if part.strip()}
    bad = others - (set(EMOTIONS) - {"neutral"})
    if bad or (others and primary == "neutral"):
        sys.exit(f"Bad \"Other emotions\" value {text!r} beside Emotion {primary!r}: "
                 f"use any of {EMOTIONS[:-1]}, separated by \";\", and leave it empty for neutral.")
    return others - {primary}


def add_split_option(parser):
    """--split for scripts that score models: validation unless the final test score is asked for."""
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="rows to score (default: validation). Use test once, for the final score.")


def load_gold(split, path=GOLD_FILE):
    """The hand-labelled Harry Potter sentences of one split (rows with a valid emotion only)."""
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
    if "Split" not in df:
        sys.exit(f"{path} is missing the column Split.")
    df = df[df["Emotion"].isin(EMOTIONS) & (df["Split"].str.strip().str.lower() == split)].reset_index(drop=True)
    if df.empty:
        sys.exit(f"No labelled {split} rows in {path} yet.")
    others = df["Other emotions"] if "Other emotions" in df else [""] * len(df)
    df["emotions"] = [{e} | parse_others(o, e) for e, o in zip(df["Emotion"], others)]   # every label on the row
    return df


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


def score_sets(truth, guess):
    """Scores when a row may carry several emotions. truth and guess are lists of sets; a single-label model gives
    one-item sets. macro_f1 and recall treat each emotion as its own yes/no question, any_match is the share of rows
    with at least one emotion in common, and exact is the share where the two sets are the same."""
    pairs = list(zip(truth, guess))
    f1, recall = [], {}
    for e in EMOTIONS:
        real = sum(e in t for t, _ in pairs)
        if real:
            hit = sum(e in t and e in g for t, g in pairs)
            f1.append(2 * hit / (real + sum(e in g for _, g in pairs)))
            recall[e] = hit / real
    return {"macro_f1": sum(f1) / len(f1), "recall": recall,
            "any_match": sum(bool(t & g) for t, g in pairs) / len(pairs),
            "exact": sum(t == g for t, g in pairs) / len(pairs)}


def per_class_recall(truth, guess):
    """{emotion: recall} for the emotions that occur in the truth (watch this, not accuracy: most rows are neutral)."""
    return {e: sum(t == g == e for t, g in zip(truth, guess)) / truth.count(e) for e in EMOTIONS if e in truth}


def vote(guesses, needed):
    """The emotion at least `needed` models agree on, otherwise "uncertain"."""
    emotion, count = Counter(guesses).most_common(1)[0]
    return emotion if count >= needed else "uncertain"
