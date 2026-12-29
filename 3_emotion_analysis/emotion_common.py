"""
emotion_common.py - what the training, validation, testing and labelling scripts share: the seven emotions, the
ready-made model names, scoring, voting, and loading the hand-labelled gold set.

It sits in 3_emotion_analysis/ (not in a sub-folder) so every script of the stage can import it; paths.py puts this
folder on sys.path.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
from paths import GOEMOTIONS, GOLD_FILE, GOLD_LABELS  # noqa: E402

EMOTIONS = ["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]
MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"   # "small"
LARGE = "j-hartmann/emotion-english-roberta-large"            # "large"
LABELS = GOLD_LABELS

# 38 emotions -> 7: GoEmotions' own grouping, plus the EmoLit names it does not have
TO7 = {fine: big for big, fines in json.loads((GOEMOTIONS / "ekman_mapping.json").read_text()).items() for fine in fines}
TO7 |= dict.fromkeys(["despair", "pain", "guilt", "nostalgia"], "sadness")
TO7 |= dict.fromkeys(["frustration", "envy", "greed"], "anger")
TO7 |= dict.fromkeys(["trust", "faith", "courage"], "joy")
TO7 |= dict.fromkeys(["neutral", "calmness", "boredom", "indifference"], "neutral")
TO7["doubt"] = "surprise"

# columns the gold file must have (the pilot's layout). "Also 1" and "Also 2" are optional and read if present.
GOLD_COLUMNS = ["#", "From", "Type", "Speaker", "Just before", "SENTENCE TO LABEL", "Just after", "Emotion"]


# 60% train, 20% validation, 20% test. Dealt out in this order, so small groups get a mix too.
SPLIT_CYCLE = ["train", "validation", "train", "test", "train"]


def split_rows(rows, keys):
    """The split of each row: rows are lined up by `keys` and dealt out along SPLIT_CYCLE, so each group is divided
    about 60/20/20 and the totals are exact when the number of rows is a multiple of 5."""
    import pandas as pd
    order = rows.sort_values(keys, kind="stable").index
    return pd.Series([SPLIT_CYCLE[i % len(SPLIT_CYCLE)] for i in range(len(order))], index=order)


def seven_classes(main, also):
    """A row's labels, grouped into the seven: (main class, set of all classes). `main` and `also` hold any of the 38
    emotions, "neutral" or "unsure". A main label that groups to neutral (calmness, boredom, indifference) gives way to
    the first other feeling, if there is one. Stops on a value that would be lost."""
    bad = [x for x in [main, *also] if x not in TO7 and x not in ("", "unsure")]
    others = [TO7[x] for x in also if TO7.get(x, "neutral") != "neutral"]
    if bad or (main == "neutral" and others):
        sys.exit(f"Bad labels: Emotion {main!r} with {also}. Pick from the dropdowns, and leave \"Also\" empty when "
                 "Emotion is neutral.")
    first = TO7[main]
    if first == "neutral" and others:
        first = others[0]
    return first, {first, *others}


def add_split_option(parser):
    """--split for scripts that score models: validation unless the final test score is asked for."""
    parser.add_argument("--split", choices=["validation", "test"], default="validation",
                        help="rows to score (default: validation). Use test once, for the final score.")


def load_gold(split, path=GOLD_FILE):
    """The hand-labelled Harry Potter sentences of one split. Rows left empty or "unsure" are skipped.

    Labels are made with the 38 emotions and grouped here: Emotion and emotions hold the seven classes, and
    fine_emotion and fine_emotions keep what the labeller chose."""
    import pandas as pd
    path = Path(path)
    if not path.exists():
        sys.exit(f"No Harry Potter hand labels yet: {path} not found.\n"
                 f"Create it with the columns {GOLD_COLUMNS} (see plan.md, Phase 1). "
                 f"Emotion is one of the 38 emotions, neutral or unsure.")
    df = pd.read_csv(path, keep_default_na=False, encoding="utf-8-sig")
    missing = [c for c in GOLD_COLUMNS if c not in df]
    if missing:
        sys.exit(f"{path} is missing the columns {missing}.")
    df["#"] = pd.to_numeric(df["#"], errors="coerce")
    if "Split" not in df:
        sys.exit(f"{path} is missing the column Split.")
    clean = lambda column: column.str.strip().str.lower()
    df = df[~clean(df["Emotion"]).isin(["", "unsure"]) & (clean(df["Split"]) == split)].reset_index(drop=True)
    if df.empty:
        sys.exit(f"No labelled {split} rows in {path} yet.")
    columns = [clean(df[c]) if c in df else [""] * len(df) for c in ("Emotion", "Also 1", "Also 2")]
    rows = [(main, [x for x in also if x]) for main, *also in zip(*columns)]
    grouped = [seven_classes(main, also) for main, also in rows]
    df["fine_emotion"] = [main for main, _ in rows]
    df["fine_emotions"] = [{main, *also} for main, also in rows]
    df["Emotion"] = [first for first, _ in grouped]
    df["emotions"] = [every for _, every in grouped]                    # every class on the row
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
