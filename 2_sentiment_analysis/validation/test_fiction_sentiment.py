"""
Does the sentiment model read Harry Potter better after training on fiction?

    python3 2_sentiment_analysis/validation/test_fiction_sentiment.py path/to/emolit

Compares four models on sentences none of them was tuned on: the hand labels, EmoLit's human-checked and test sentences,
and the 20 hand-judged scene pairs. Emotions become negative, neutral or positive as in training/finetune_fiction_sentiment.py.
  sst2     the old model. It has no neutral, so weak scores count as neutral; the cutoff is chosen on EmoLit's val.tsv
  fiction  the same model after training on fiction
  hp       the fiction model after training on Harry Potter lines labelled by EmoLit (training/copy_emolit_sentiment.py)
  emolit   EmoLit's own model, the one behind the charts
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from paths import EMOTION, GOLD_LABELS, SENTIMENT, SENTIMENT_FICTION_MODEL, SENTIMENT_HP_MODEL, SENTIMENT_OUT, read_sentences, spoken_text

sys.path[:0] = [str(SENTIMENT / "training"), str(EMOTION / "training")]
from finetune_fiction_sentiment import SIDE, SIDES, START, macro_f1, predict, sample, sides
from combine_emolit import EMOLIT
from train_emolit_model import predict as predict_emotions

CUTOFFS = [0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]


def read(name):
    return pd.read_csv(GOLD_LABELS / name, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def scene_lines():
    """The spoken lines of the 20 pairs."""
    data = read_sentences()
    data = data[(data["type"] == "dialogue") & ~data["flags"].str.contains("ocr_garbled|camera|credits")]
    parts = []
    for k in read("scene_pairs_20_key.csv").to_dict("records"):
        b = data[(data["source"] == "book") & data["uid"].between(k["first"], k["last"])]
        m = data[(data["source"] == "movie") & (data["book_title"] == k["book_title"]) & (data["chapter_num"] == k["scene"].removeprefix("Scene "))]
        assert len(b) and len(m), k["#"]
        parts += [b.assign(pair=k["#"]), m.assign(pair=k["#"])]
    rows = pd.concat(parts)
    return rows.assign(sentence=rows["sentence"].map(spoken_text))


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    hand = {n: read(f) for n, f in (("Harry Potter", "combined_results_harry_potter.csv"), ("Hunger Games", "combined_results_hunger_games.csv"))}
    scenes = scene_lines()
    sets = {"val": sample(sys.argv[1], "val.tsv", 2000), "EmoLit human-checked": sample(sys.argv[1], "gold.tsv", None),
            "EmoLit test": sample(sys.argv[1], "tst.tsv", 2000)}
    for n, df in hand.items():
        sets[n] = df["SENTENCE TO LABEL"].tolist(), df["label"].map(lambda e: SIDES.index(SIDE[e])).to_numpy()
    sets["scenes"] = scenes["sentence"].tolist(), None
    texts = [t.replace("’", "'") for s in sets.values() for t in s[0]]
    ends = np.cumsum([len(s[0]) for s in sets.values()])
    split = lambda x: dict(zip(sets, np.split(x, ends[:-1])))

    guess, score = {}, {}                                   # score: positive minus negative, -1 to 1
    for name, path in (("sst2", START), ("fiction", str(SENTIMENT_FICTION_MODEL)), ("hp", str(SENTIMENT_HP_MODEL)), ("emolit", EMOLIT)):
        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).to(device)
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
        if name == "emolit":
            p = predict_emotions(model, tokenizer, texts, device)
            from combine_emolit import TO7
            side = np.array([SIDE[TO7[n]] for n in labels])
            guess[name], score[name] = split(sides(p, labels)), split(p[:, side == "positive"].max(1) - p[:, side == "negative"].max(1))
            continue
        p = predict(model, tokenizer, texts, device)
        assert name == "sst2" or labels == SIDES, labels
        score[name] = split(p[:, -1] - p[:, 0])
        if name != "sst2":
            guess[name] = split(p.argmax(1))
            continue
        call = lambda s, c: np.where(np.abs(s) < c, 1, np.where(s > 0, 2, 0))
        cut = max(CUTOFFS, key=lambda c: macro_f1(call(score[name]["val"], c), sets["val"][1]))
        print(f"sst2: scores between -{cut} and {cut} count as neutral")
        guess[name] = {s: call(v, cut) for s, v in score[name].items()}

    for s, (t, truth) in sets.items():
        if s in ("val", "scenes"):
            continue
        counts = np.bincount(truth, minlength=3)
        print(f"\n{s}: {len(truth)} sentences {dict(zip(SIDES, counts.tolist()))}, always {SIDES[counts.argmax()]} gets {counts.max() / len(truth):.0%}")
        felt = truth != 1
        for name in guess:
            g = guess[name][s]
            print(f"  {name:<8} right {(g == truth).sum():>4} ({(g == truth).mean():.0%}) | macro F1 {macro_f1(g, truth):.2f} | found "
                  + ", ".join(f"{SIDES[k]} {((g == k) & (truth == k)).sum()}/{counts[k]}" for k in range(3))
                  + f" | right side, feelings only {((score[name][s] > 0) == (truth == 2))[felt].sum()}/{felt.sum()}")
        for new, other in (("fiction", "sst2"), ("fiction", "emolit"), ("hp", "fiction"), ("hp", "emolit")):
            a, b = guess[new][s] == truth, guess[other][s] == truth
            up, down = int((a & ~b).sum()), int((b & ~a).sum())
            print(f"  {new} against {other}: fixes {up}, breaks {down} (a gap this big by luck: {binomtest(up, up + down).pvalue if up + down else 1:.1%})")

    done = read("scene_pairs_20_done.csv").set_index("#")["Movie is..."]
    print("\nScene pairs you judged darker or lighter")
    for name in guess:
        mean = scenes.assign(s=score[name]["scenes"]).groupby(["pair", "source"])["s"].mean().unstack()
        change = (mean["movie"] - mean["book"])[done[mean.index].isin(["darker", "lighter"])]
        ok = np.where(change > 0, "lighter", "darker") == done[change.index]
        print(f"  {name:<8} agrees on {ok.sum()} of {len(ok)}, darker {ok[done[change.index] == 'darker'].sum()}/{(done[change.index] == 'darker').sum()}")

    both = {n: np.concatenate([guess[n][s] == sets[s][1] for s in hand]) for n in guess}
    print("\nBoth sets of hand labels: " + ", ".join(f"{n} {b.sum()}/{len(b)}" for n, b in both.items()))
    for new, other in (("fiction", "sst2"), ("fiction", "emolit"), ("hp", "fiction"), ("hp", "emolit")):
        up, down = int((both[new] & ~both[other]).sum()), int((both[other] & ~both[new]).sum())
        print(f"  {new} against {other}: fixes {up}, breaks {down} (a gap this big by luck: {binomtest(up, up + down).pvalue if up + down else 1:.1%})")
    print("  same answer as EmoLit: " + ", ".join(f"{n} {np.mean(np.concatenate([guess[n][s] == guess['emolit'][s] for s in hand])):.0%}" for n in guess if n != "emolit"))

    rows = []
    for s, df in hand.items():
        out = df[["#", "From", "Type", "SENTENCE TO LABEL", "Emotion"]].assign(set=s, truth=[SIDES[k] for k in sets[s][1]])
        rows.append(out.assign(**{n: [SIDES[k] for k in guess[n][s]] for n in guess}))
    pd.concat(rows).to_csv(SENTIMENT_OUT / "fiction_sentiment_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
