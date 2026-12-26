"""
Does plain positive/negative sentiment reach the same darker/lighter calls as EmoLit?

    python3 2_sentiment_analysis/training/bert_sentiment.py                  # once, saves the review-trained baseline
    python3 5_output_analysis_and_visuals/compare_books_movies.py            # once, saves EmoLit's line scores
    python3 5_output_analysis_and_visuals/compare_sentiment.py

Same lines, weighting and ranges as the EmoLit comparisons; only the score changes. Darkness of a line is
P(negative) - P(positive) for sentiment, and strongest dark feeling minus joy for EmoLit. The two scales differ, so
compare directions and whether a range excludes zero, not sizes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from compare_books_movies import compare, load
from compare_characters_scenes import MIN_SCENES, PERSON, characters, matched, paired, ranges
from paths import COMPATIBILITY, GOLD_LABELS, SENTIMENT_MODEL, SENTIMENT_OUT, STORIES, read_sentences, spoken_text

MODELS = {"reviews": str(SENTIMENT_MODEL), "sst2": "distilbert-base-uncased-finetuned-sst-2-english"}


@torch.no_grad()
def darkness(name, texts):
    """P(negative) - P(positive) for each text. Both models use class 1 for positive."""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).eval().to(device)
    order, out = np.argsort([len(t) for t in texts]), np.zeros(len(texts))
    for i in range(0, len(texts), 64):
        rows = order[i:i + 64]
        batch = tokenizer([texts[j].replace("’", "'") for j in rows], truncation=True, max_length=128,
                          padding=True, pad_to_multiple_of=16, return_tensors="pt").to(device)
        p = model(**batch).logits.softmax(-1).cpu().numpy()
        out[rows] = p[:, 0] - p[:, 1]
    return out


def scene_rows():
    """The rows of the 20 hand-checked pairs, chosen as in validation/check_scene_pairs.py."""
    key = pd.read_csv(GOLD_LABELS / "scene_pairs_20_key.csv", dtype=str, encoding="utf-8-sig")
    data = read_sentences()
    data = data[~data["flags"].str.contains("ocr_garbled|camera|credits")]
    data = data[data["type"].isin(["dialogue", "narration", "stage_direction"])]
    parts = []
    for _, k in key.iterrows():
        b = data[(data["source"] == "book") & data["uid"].between(k["first"], k["last"])]
        m = data[(data["source"] == "movie") & (data["book_title"] == k["book_title"]) & (data["chapter_num"] == k["scene"].removeprefix("Scene "))]
        parts += [b.assign(pair=k["#"], side="book"), m.assign(pair=k["#"], side="movie")]
    rows = pd.concat(parts)
    return rows.assign(sentence=rows["sentence"].map(spoken_text).where(rows["type"] == "dialogue", rows["sentence"]))


def calls(df):
    """Every darker/lighter comparison made on one model's darkness column."""
    book, movie = df[df["source"] == "book"], df[df["source"] == "movie"]
    level = 100 - 5 / len(STORIES)
    rows = []
    for n, story in STORIES.items():
        r = compare(book[book["book_num"] == str(n)], movie[movie["book_num"] == str(n)], "darkness", level=level)
        rows.append(dict(kind="story", name=story) | r)
    for r in characters(book, movie)[0].to_dict("records"):
        rows.append(dict(kind="character", name=r["story"]) | {c: r[c] for c in ("book", "movie", "change", "low", "high")})
    b, m, _ = matched(df)
    scenes = [("All seven stories", b, m)] + [(s, b[b["book_num"] == str(n)], m[m["book_num"] == str(n)]) for n, s in STORIES.items()]
    scenes = [(s, x, y) for s, x, y in scenes if y.drop_duplicates(["book_title", "chapter_num"]).shape[0] >= MIN_SCENES]
    res = pd.concat([paired(x, y, ["darkness"]).assign(name=s) for s, x, y in scenes])
    for r in ranges(res, len(res)).to_dict("records"):
        rows.append(dict(kind="matched scenes") | {c: r[c] for c in ("name", "book", "movie", "change", "low", "high")})
    return pd.DataFrame(rows).assign(clear=lambda t: (t["low"] > 0) | (t["high"] < 0))


def main():
    df = load()
    df["person"] = df["speaker"].str.replace(r"[’']s$", "", regex=True).map(lambda s: PERSON.get(s, s))
    df["length"] = pd.cut(df["sentence"].str.split().str.len().clip(lower=1), [0, 3, 8, 10_000], labels=False)
    scenes = scene_rows()
    texts = pd.concat([df["sentence"], scenes["sentence"]]).drop_duplicates().tolist()

    scores = pd.DataFrame(index=texts)
    for name, model in MODELS.items():
        scores[name] = darkness(model, texts)
        print(f"{name}: scored {len(texts):,} different lines", flush=True)
    SENTIMENT_OUT.mkdir(parents=True, exist_ok=True)
    scores.round(4).rename_axis("sentence").reset_index().to_csv(SENTIMENT_OUT / "sentiment_spoken_lines.csv", index=False)

    line = scores.loc[df["sentence"]].set_axis(df.index)
    print("\nLine-by-line correlation with EmoLit darkness:\n" + line.corrwith(df["darkness"]).round(2).to_string())

    every = {"emolit": calls(df)} | {n: calls(df.assign(darkness=line[n])) for n in MODELS}
    table = pd.concat([t.assign(model=n) for n, t in every.items()])
    table.round(4).to_csv(COMPATIBILITY / "sentiment_vs_emolit.csv", index=False, encoding="utf-8-sig")
    wide = table.pivot(index=["kind", "name"], columns="model", values=["change", "clear"])
    print("\nMovie minus book:\n" + wide.to_string())
    base = every["emolit"]
    for n in MODELS:
        same = np.sign(every[n]["change"]) == np.sign(base["change"])
        print(f"\n{n}: same direction as EmoLit")
        print(same.groupby(base["kind"]).agg(["sum", "size"]).to_string())
        print(f"  clear differences: {every[n]['clear'].sum()} (EmoLit {base['clear'].sum()})")

    hand = pd.read_csv(GOLD_LABELS / "scene_pairs_20_done.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    emolit = pd.read_csv(GOLD_LABELS / "scene_pairs_20_results.csv", encoding="utf-8-sig")
    out = hand[["#", "Movie is..."]].copy()
    for part in ("spoken", "all"):
        out[f"emolit_{part}"] = emolit[f"{part}_change"]
        rows = scenes[scenes["type"] == "dialogue"] if part == "spoken" else scenes
        for n in MODELS:
            mean = rows.assign(d=scores.loc[rows["sentence"], n].to_numpy()).groupby(["pair", "side"])["d"].mean().unstack()
            out[f"{n}_{part}"] = out["#"].map(mean["movie"] - mean["book"])
    out.round(3).to_csv(GOLD_LABELS / "scene_pairs_20_sentiment.csv", index=False, encoding="utf-8-sig")

    sided = out[out["Movie is..."].isin(["darker", "lighter"])]
    darker = sided["Movie is..."] == "darker"
    print(f"\nHand-checked pairs ({len(sided)} marked darker or lighter; always 'lighter' gets {(~darker).sum()})")
    for part in ("spoken", "all"):
        for n in ["emolit", *MODELS]:
            guess = sided[f"{n}_{part}"] > 0
            ok = guess == darker
            print(f"  {part:<6} {n:<8} right {ok.sum()} | darker {ok[darker].sum()}/{darker.sum()} | lighter"
                  f" {ok[~darker].sum()}/{(~darker).sum()} | same call as EmoLit {(guess == (sided[f'emolit_{part}'] > 0)).sum()}")


if __name__ == "__main__":
    main()
