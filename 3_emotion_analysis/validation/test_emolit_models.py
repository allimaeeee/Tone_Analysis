"""
Is our DistilBERT, trained further on EmoLit, better than what we had?

    python3 3_emotion_analysis/validation/test_emolit_models.py path/to/emolit

Tests on data no model of ours was trained on: EmoLit's 727 human-checked sentences and part of its test set (38 emotions),
and the hand labels (7 emotions). Every model uses the plain 0.5 cutoff, so nothing is tuned on the hand labels.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from combine_emolit import EMOLIT, FEELINGS, TO7, decide
from emotion_common import score
from paths import EMOLIT_MODEL, EMOTION, GOLD_LABELS

sys.path.insert(0, str(EMOTION / "training"))
from train_emolit_model import load, macro_f1, predict

TEST_ROWS = 4000


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    gold, gold_truth, names = load(sys.argv[1], "gold.tsv")
    test, test_truth, _ = load(sys.argv[1], "tst.tsv")
    pick = np.random.default_rng(42).permutation(len(test))[:TEST_ROWS]      # the file is not in random order
    test, test_truth = [test[i] for i in pick], test_truth[pick]
    hand = {}
    for name, file in (("Harry Potter", "combined_results_harry_potter.csv"), ("Hunger Games", "combined_results_hunger_games.csv")):
        hand[name] = pd.read_csv(GOLD_LABELS / file, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    lines = [s.replace("’", "'") for df in hand.values() for s in df["SENTENCE TO LABEL"]]
    texts = gold + test + lines
    a, b = len(gold), len(gold) + len(test)

    for column, path in (("emolit_roberta", EMOLIT), ("our_emolit_distilbert", EMOLIT_MODEL)):
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        p = predict(model, tokenizer, texts, device)
        match = p[:, [labels.index(n) for n in names]]
        print(f"{column}: 38 emotions, macro F1 {macro_f1(match[:a], gold_truth):.2f} on human-checked, "
              f"{macro_f1(match[a:b], test_truth):.2f} on machine-labelled test sentences")
        seven = np.column_stack([p[b:, [i for i, n in enumerate(labels) if TO7.get(n) == f]].max(1) for f in FEELINGS])
        guess7 = decide(seven, np.full(6, 0.5))
        guess38 = np.where(p[b:].max(1) >= 0.5, np.array(labels)[p[b:].argmax(1)], "neutral")
        start = 0
        for df in hand.values():
            df[column], df[column + "_38"] = guess7[start:start + len(df)], guess38[start:start + len(df)]
            start += len(df)

    for name, df in hand.items():
        truth, felt = df["label"], df["label"] != "neutral"
        print(f"\n{name}: {len(df)} hand-labelled sentences, 7 emotions")
        for c in ("always_neutral", "distilbert", "emolit_roberta", "our_emolit_distilbert"):
            ok = df[c] == truth
            exact = f" | exact of 38: {(df[c + '_38'] == df['Emotion']).sum()}" if c + "_38" in df and name == "Harry Potter" else ""
            print(f"  {c:<22} right {ok.sum()} ({ok.mean():.0%}) | with a feeling {ok[felt].sum()}/{felt.sum()}"
                  f" | macro F1 {score(truth.tolist(), df[c].tolist())['macro_f1']:.2f}{exact}")
        for c in ("distilbert", "emolit_roberta"):
            new, old = df["our_emolit_distilbert"] == truth, df[c] == truth
            up, down = (new & ~old).sum(), (old & ~new).sum()
            print(f"  new model against {c}: fixes {up}, breaks {down} (chance of a gap this big by luck: {binomtest(up, up + down).pvalue if up + down else 1:.0%})")
        df.to_csv(GOLD_LABELS / f"emolit_distilbert_results_{name.lower().replace(' ', '_')}.csv", index=False, encoding="utf-8-sig")
    both = pd.concat(hand.values())
    print("\nFound per emotion, both sets together")
    print(pd.DataFrame({e: {"labelled": (both["label"] == e).sum()} | {c: ((both["label"] == e) & (both[c] == e)).sum()
                        for c in ("distilbert", "emolit_roberta", "our_emolit_distilbert")} for e in FEELINGS + ["neutral"]}).T.to_string())


if __name__ == "__main__":
    main()
