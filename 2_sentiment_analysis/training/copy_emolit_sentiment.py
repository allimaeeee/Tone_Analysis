"""
Teach the fiction sentiment model to answer like EmoLit on Harry Potter's own lines.

    python3 2_sentiment_analysis/training/copy_emolit_sentiment.py --trial     # labels the lines, then a time estimate
    python3 2_sentiment_analysis/training/copy_emolit_sentiment.py

EmoLit labels ROWS lines of each kind (book and movie dialogue, narration, stage directions) as negative, neutral or
positive, and the model learns those answers. They are EmoLit's guesses, not checked by anyone, so the model also learns
its mistakes and the val score only says how well it copies EmoLit. The hand-labelled lines and the lines of the 20 scene
pairs are left out. Test with validation/test_fiction_sentiment.py.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from finetune_fiction_sentiment import EPOCHS, SEED, SIDES, TRIAL_ROWS, VAL_ROWS, train
from combine_emolit import EMOLIT, FEELINGS, scores
from paths import GOLD_LABELS, SENTIMENT_FICTION_MODEL, SENTIMENT_HP_MODEL as OUT, read_sentences, spoken_text

ROWS = 10_000
KINDS = [("book", "dialogue"), ("movie", "dialogue"), ("book", "narration"), ("movie", "stage_direction")]
CACHE = OUT.parent / "sentiment_harrypotter_labels.csv"          # book text, so it stays in the git-ignored models folder


def letters(text):
    return text.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def label_lines():
    read = lambda f: pd.read_csv(GOLD_LABELS / f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df = read_sentences()
    pairs = pd.Series(False, index=df.index)
    for k in read("scene_pairs_20_key.csv").to_dict("records"):
        pairs |= (df["source"] == "book") & df["uid"].between(k["first"], k["last"])
        pairs |= (df["source"] == "movie") & (df["book_title"] == k["book_title"]) & (df["chapter_num"] == k["scene"].removeprefix("Scene "))
    df["text"] = df["sentence"].map(spoken_text).where(df["type"] == "dialogue", df["sentence"]).str.replace("’", "'")
    df["key"] = letters(df["text"])
    # a book row can hold several sentences, so a test line may sit inside a longer row
    test = [t for t in letters(pd.concat([read(f)["SENTENCE TO LABEL"] for f in ("emolit_practice_60_done.csv", "combined_results_hunger_games.csv")])).unique() if t]
    long = [f" {t} " for t in test if len(t.split()) >= 4]
    seen = df["key"].isin(test) | (" " + df["key"] + " ").map(lambda s: any(t in s for t in long)) | df["key"].isin(df.loc[pairs, "key"])
    usable = df[~seen & ~pairs & (df["key"] != "") & ~df["flags"].str.contains("ocr_garbled|camera|credits")].drop_duplicates("key")
    print(f"left out {(seen | pairs).sum()} rows that match the test lines or scene pairs")
    parts = [usable[(usable["source"] == s) & (usable["type"] == t)] for s, t in KINDS]
    df = pd.concat([p.sample(min(ROWS, len(p)), random_state=SEED) for p in parts]).sample(frac=1, random_state=SEED)
    p = scores(EMOLIT, df["text"].tolist())
    df["positive"] = p[:, FEELINGS.index("joy")]
    df["negative"] = p[:, [FEELINGS.index(f) for f in ("sadness", "anger", "fear", "disgust")]].max(1)
    df[["uid", "source", "type", "text", "negative", "positive"]].to_csv(CACHE, index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true", help="small, quick run; saves no model")
    args = parser.parse_args()
    if not CACHE.exists():
        label_lines()
    df = pd.read_csv(CACHE, keep_default_na=False)
    # neutral gets what the strongest feeling leaves over, so it wins exactly when no feeling reaches 0.5
    target = np.column_stack([df["negative"], 1 - df[["negative", "positive"]].max(axis=1), df["positive"]]).astype("float32")
    target /= target.sum(1, keepdims=True)
    texts, truth = df["text"].astype(str).tolist(), target.argmax(1)
    print(f"{len(df):,} Harry Potter lines. EmoLit's answers:")
    print(pd.crosstab([df["source"], df["type"]], np.array(SIDES)[truth]).to_string(), flush=True)
    rows = slice(VAL_ROWS, VAL_ROWS + TRIAL_ROWS if args.trial else None)
    train(str(SENTIMENT_FICTION_MODEL), OUT, texts[rows], target[rows], texts[:VAL_ROWS], truth[:VAL_ROWS],
          1 if args.trial else EPOCHS, len(df) - VAL_ROWS if args.trial else None)


if __name__ == "__main__":
    main()
