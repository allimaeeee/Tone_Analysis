"""
Combine EmoLit (38 emotions, trained on old novels) with our DistilBERT (7 emotions, trained on Reddit comments).

    python3 3_emotion_analysis/validation/combine_emolit.py path/to/emolit      # the folder with gold.tsv and val.tsv

EmoLit's data: https://zenodo.org/record/7883954 (emolit.zip). Every setting (how much each model counts, and how
high an emotion must score to beat "neutral") is chosen on that data. The hand labels are only used for the final
check: labels/emolit_practice_60_done.csv (Harry Potter) and labels/hunger_games_100.csv (from the pilot).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import json

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from paths import EMOTION_MODEL, GOEMOTIONS, GOLD_LABELS
from emotion_common import EMOTIONS, score

EMOLIT = "lrei/roberta-base-emolit"
FEELINGS = [e for e in EMOTIONS if e != "neutral"]
NEUTRAL_SHARE = 0.3                      # EmoLit's human-checked set has almost no neutral sentences, real text does
WEIGHTS = [0, 0.25, 0.5, 0.75, 1]        # EmoLit's share of the combined score
GRID = np.arange(0.05, 0.96, 0.05)
SEED = 42

# 38 emotions -> 7: GoEmotions' own grouping, plus the EmoLit names it does not have
TO7 = {fine: big for big, fines in json.loads((GOEMOTIONS / "ekman_mapping.json").read_text()).items() for fine in fines}
TO7 |= dict.fromkeys(["despair", "pain", "guilt", "nostalgia"], "sadness")
TO7 |= dict.fromkeys(["frustration", "envy", "greed"], "anger")
TO7 |= dict.fromkeys(["trust", "faith", "courage"], "joy")
TO7 |= dict.fromkeys(["neutral", "calmness", "boredom", "indifference"], "neutral")
TO7["doubt"] = "surprise"


@torch.no_grad()
def scores(name, texts):
    """One row per text, one column per feeling (0 to 1)."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval().to(device)
    names = [model.config.id2label[i] for i in range(model.config.num_labels)]
    several = model.config.problem_type == "multi_label_classification"
    order, out = np.argsort([len(t) for t in texts]), [None] * len(texts)
    for i in range(0, len(texts), 32):
        rows = order[i:i + 32]
        batch = tokenizer([texts[j].replace("’", "'") for j in rows], truncation=True, max_length=128, padding=True,
                          pad_to_multiple_of=16, return_tensors="pt").to(device)
        logits = model(**batch).logits
        for j, p in zip(rows, (logits.sigmoid() if several else logits.softmax(-1)).cpu().numpy()):
            out[j] = p
    p = np.array(out)
    return np.column_stack([p[:, [i for i, n in enumerate(names) if TO7.get(n) == f]].max(1) for f in FEELINGS])


def cutoffs(p, truth):
    """The cutoff per feeling with the best F1. truth: rows x feelings, True/False (several may be True)."""
    best = []
    for k in range(len(FEELINGS)):
        t = truth[:, k]
        f1 = [2 * (t & (p[:, k] >= c)).sum() / max(t.sum() + (p[:, k] >= c).sum(), 1) for c in GRID]
        best.append(GRID[int(np.argmax(f1))])
    return np.array(best)


def decide(p, cut):
    """The feeling furthest above its cutoff, or neutral if none reaches it."""
    ratio = p / cut
    return np.where(ratio.max(1) >= 1, np.array(FEELINGS)[ratio.argmax(1)], "neutral")


def right(guess, truth):
    """Share of guesses that are one of the row's true feelings (neutral is right when it has none)."""
    return np.mean([not t.any() if g == "neutral" else t[FEELINGS.index(g)] for g, t in zip(guess, truth)])


def tuning_data(folder):
    read = lambda name: pd.read_csv(Path(folder) / name, sep="\t", quoting=3)
    gold, val = read("gold.tsv"), read("val.tsv")
    names = list(gold.columns[2:])
    none = val[(val[names] <= 0.5).all(axis=1)]
    some = gold[(gold[names] > 0.5).any(axis=1)]
    none = none.sample(round(len(some) * NEUTRAL_SHARE / (1 - NEUTRAL_SHARE)), random_state=SEED)
    df = pd.concat([some, none]).sample(frac=1, random_state=SEED)
    hit = df[names].to_numpy() > 0.5
    return df["text"].tolist(), np.column_stack([hit[:, [TO7[n] == f for n in names]].any(1) for f in FEELINGS])


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    texts, truth = tuning_data(sys.argv[1])
    hp = pd.read_csv(GOLD_LABELS / "emolit_practice_60_done.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    hg = pd.read_csv(GOLD_LABELS / "hunger_games_100.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    tests = {}
    for name, df in (("Harry Potter", hp), ("Hunger Games", hg)):
        df["label"] = df["Emotion"].map(TO7)
        tests[name] = df[df["label"].notna()].reset_index(drop=True)
    everything = texts + [s for df in tests.values() for s in df["SENTENCE TO LABEL"]]
    emolit, ours = scores(EMOLIT, everything), scores(EMOTION_MODEL, everything)
    n = len(texts)

    # 5-fold check on EmoLit's data: settings come from four fifths, the score from the other fifth
    fold = np.random.default_rng(SEED).permutation(n) % 5
    print(f"Choosing settings on {n} EmoLit sentences")
    results = []
    for w in WEIGHTS:
        p = (w * emolit + (1 - w) * ours)[:n]
        got = np.mean([right(decide(p[fold == k], cutoffs(p[fold != k], truth[fold != k])), truth[fold == k]) for k in range(5)])
        results.append(got)
        print(f"  EmoLit's share {w:.0%}: right {got:.0%}")
    weight = WEIGHTS[int(np.argmax(results))]
    cut = cutoffs((weight * emolit + (1 - weight) * ours)[:n], truth)
    alone = cutoffs(emolit[:n], truth)
    print(f"  chosen: {weight:.0%} EmoLit, cutoffs", {f: round(float(c), 2) for f, c in zip(FEELINGS, cut)})

    start = n
    for name, df in tests.items():
        rows = slice(start, start + len(df))
        start += len(df)
        a, b = emolit[rows], ours[rows]
        df["always_neutral"] = "neutral"
        df["emolit_0.5"] = decide(a, np.full(6, 0.5))
        df["emolit_cutoffs"] = decide(a, alone)
        df["distilbert"] = np.where(b.max(1) >= 1 - b.sum(1), np.array(FEELINGS)[b.argmax(1)], "neutral")
        df["combined"] = decide(weight * a + (1 - weight) * b, cut)
        truth7, felt = df["label"].tolist(), df["label"] != "neutral"
        print(f"\n{name}: {len(df)} hand-labelled sentences, {felt.sum()} with a feeling")
        columns = ["always_neutral", "emolit_0.5", "emolit_cutoffs", "distilbert", "combined"]
        for c in columns:
            ok = df[c] == df["label"]
            print(f"  {c:<15} right {ok.sum():>2} ({ok.mean():.0%}) | with a feeling {ok[felt].sum():>2}/{felt.sum()}"
                  f" | macro F1 {score(truth7, df[c].tolist())['macro_f1']:.2f}")
        df[["#", "From", "Type", "SENTENCE TO LABEL", "Emotion", "label"] + columns].to_csv(
            GOLD_LABELS / f"combined_results_{name.lower().replace(' ', '_')}.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
