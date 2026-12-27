"""
Is each movie darker or lighter than its book? EmoLit reads every spoken line, then each book is compared with its film(s).

    python3 5_output_analysis_and_visuals/compare_books_movies.py            # about 3 minutes the first time, then seconds
    (delete 3_emotion_analysis/output/emolit_spoken_lines.csv to score the lines again)

Darkness of a line = its strongest dark feeling (sadness, anger, fear, disgust) minus joy, from -1 to 1.
Movie lines are shorter than book lines, and length changes the scores, so the book's lines are weighted to have the
same mix of lengths as its movie's. The ranges come from redrawing whole chapters and whole scenes at random; they
are wide enough that all seven hold together 95% of the time.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from paths import CHARTS, EMOTION, EMOTION_OUT, COMPATIBILITY, STORIES, end_quote, read_sentences, spoken_text

SCORES = EMOTION_OUT / "emolit_spoken_lines.csv"
FEELINGS = ["joy", "sadness", "anger", "fear", "disgust", "surprise"]
DARK = ["sadness", "anger", "fear", "disgust"]
BINS = [0, 1, 2, 4, 7, 12, 10_000]        # words per line
DRAWS, SEED = 4000, 42
BOOK, MOVIE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"


def score_lines(lines):
    sys.path.insert(0, str(EMOTION / "validation"))
    import combine_emolit as ce
    texts = lines["sentence"].drop_duplicates().tolist()
    parts = []
    for i in range(0, len(texts), 8000):
        parts.append(ce.scores(ce.EMOLIT, texts[i:i + 8000]))
        print(f"  scored {min(i + 8000, len(texts)):,} of {len(texts):,} different lines", flush=True)
    p = pd.DataFrame(np.vstack(parts), columns=ce.FEELINGS, index=texts)
    out = p.loc[lines["sentence"], FEELINGS].round(4).reset_index(drop=True)
    out.insert(0, "uid", lines["uid"].to_numpy())
    SCORES.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(SCORES, index=False)


def table(df, value):
    """Sum and count of a value for every chapter (or scene) and line length."""
    g = df.groupby(["part", "bin"])[value].agg(["sum", "size"]).unstack(fill_value=0)
    want = range(len(BINS) - 1)
    return (g["sum"].reindex(columns=want, fill_value=0).to_numpy(float),
            g["size"].reindex(columns=want, fill_value=0).to_numpy(float))


def means(book, movie, bw, mw, matched=True):
    """Book and movie average. bw, mw: how often each chapter / scene is used (draws x parts)."""
    bs, bn, ms, mn = bw @ book[0], bw @ book[1], mw @ movie[0], mw @ movie[1]
    m = ms.sum(1) / mn.sum(1)
    if not matched:
        return bs.sum(1) / bn.sum(1), m
    return (bs / np.maximum(bn, 1) * mn).sum(1) / mn.sum(1), m


def compare(b, m, value, matched=True, level=95.0):
    rng = np.random.default_rng(SEED)
    book, movie = table(b, value), table(m, value)
    nb, nm = len(book[0]), len(movie[0])
    x, y = means(book, movie, np.ones((1, nb)), np.ones((1, nm)), matched)
    xs, ys = means(book, movie, rng.multinomial(nb, np.full(nb, 1 / nb), DRAWS).astype(float),
                   rng.multinomial(nm, np.full(nm, 1 / nm), DRAWS).astype(float), matched)
    low, high = np.percentile(ys - xs, [(100 - level) / 2, (100 + level) / 2])
    return dict(book=x[0], movie=y[0], change=y[0] - x[0], low=low, high=high)


def chart(res, path, title="Harry Potter: are the movies darker or lighter than the books?",
          left="Average mood of the spoken lines", ends="← lighter        darker →", digits=3, height=6,
          note="Scores are EmoLit's guesses for spoken lines only (dark feelings minus joy), comparing lines of similar length. "
               "Deathly Hallows is both films together."):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
    fig, (a, c) = plt.subplots(1, 2, figsize=(12.5, height), sharey=True, gridspec_kw={"width_ratios": [1, 1], "wspace": 0.08})
    y = np.arange(len(res))[::-1]
    a.hlines(y, res["book"], res["movie"], color="#bdbdbd", lw=2, zorder=1)
    a.scatter(res["book"], y, s=190, color=BOOK, edgecolor="white", lw=1.5, zorder=3, label="Book")
    a.scatter(res["movie"], y, s=60, color=MOVIE, marker="D", edgecolor="white", lw=1.5, zorder=3, label="Movie")
    a.locator_params(axis="x", nbins=6)
    a.set_yticks(y, res["story"])
    a.set_title(left, loc="left", fontsize=12, pad=30)
    a.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.3, ncol=2, frameon=False, handletextpad=0.2, columnspacing=1.2)
    c.axvline(0, color=MUTED, lw=1)
    c.hlines(y, res["low"], res["high"], color=INK, lw=2)
    clear = (res["low"] > 0) | (res["high"] < 0)
    c.scatter(res["change"], y, s=80, color=np.where(clear, INK, "white"), edgecolor=INK, lw=1.8, zorder=3)
    for yy, (_, r) in zip(y, res.iterrows()):
        c.annotate(f"{r['change']:+.{digits}f}", (r["change"], yy), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10)
    c.set_title("Movie minus book, and the likely range of the true gap", loc="left", fontsize=12, pad=30)
    c.annotate( "Filled = clear difference    Hollow = could be luck", (0, 1), xytext=(0, 11), xycoords="axes fraction", textcoords="offset points", color=MUTED, fontsize=10)
    lim = max(abs(res["low"]).max(), abs(res["high"]).max()) * 1.12
    c.set_xlim(-lim, lim)
    for ax in (a, c):
        ax.set_xlabel(ends, color=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=INK)
        ax.spines[:].set_visible(False)
        ax.set_ylim(-0.6, len(res) - 0.4)
    fig.suptitle(title, x=0.02, ha="left", fontsize=15, fontweight="bold", y=0.88 + 0.9 / height)
    fig.text(0.02, 0.11 - 0.9 / height, note, color=MUTED, fontsize=9.5, va="top")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")


def load():
    """Every usable spoken line with its scores."""
    lines = read_sentences()
    lines = lines[(lines["type"] == "dialogue") & ~lines["flags"].str.contains("ocr_garbled|camera|credits")]
    lines["sentence"] = lines["sentence"].map(spoken_text).map(end_quote)       # as film lines have no dialogue tags
    if not SCORES.exists():
        score_lines(lines)
    df = lines.merge(pd.read_csv(SCORES), on="uid", how="left", validate="one_to_one")
    if df[FEELINGS].isna().any().any():
        sys.exit(f"Some lines have no score: the dataset changed. Delete {SCORES} and run this again.")
    df["darkness"] = df[DARK].max(axis=1) - df["joy"]
    df["part"] = df["book_title"] + " | " + df["chapter_num"]
    df["bin"] = pd.cut(df["sentence"].str.split().str.len().clip(lower=1), BINS, labels=False)
    for f in FEELINGS:
        df[f"has_{f}"] = (df[f] >= 0.5).astype(float)
    df["has_none"] = (df[FEELINGS].max(axis=1) < 0.5).astype(float)
    return df


def main():
    df = load()
    book, movie = df[df["source"] == "book"], df[df["source"] == "movie"]

    level = 100 - 5 / len(STORIES)
    rows, plain = [], []
    for n, story in STORIES.items():
        b, m = book[book["book_num"] == str(n)], movie[movie["book_num"] == str(n)]
        info = dict(story=story, book_lines=len(b), movie_lines=len(m))
        rows.append(info | compare(b, m, "darkness", level=level))
        plain.append(info | compare(b, m, "darkness", matched=False, level=level))
    res, plain = pd.DataFrame(rows), pd.DataFrame(plain)
    print("\nDarkness, lines of similar length:\n" + res.round(3).to_string(index=False))
    print("\nDarkness, plain averages (length ignored):\n" + plain.round(3).to_string(index=False))

    feel = []
    for n, story in STORIES.items():
        b, m = book[book["book_num"] == str(n)], movie[movie["book_num"] == str(n)]
        for f in FEELINGS + ["none"]:
            feel.append(dict(story=story, feeling=f) | compare(b, m, f"has_{f}"))
    feel = pd.DataFrame(feel)
    print("\nChange in the share of lines with each feeling (movie minus book, percentage points):")
    print((feel.pivot(index="story", columns="feeling", values="change").loc[list(STORIES.values()), FEELINGS + ["none"]] * 100).round(1).to_string())

    COMPATIBILITY.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(COMPATIBILITY / "books_vs_movies_darkness.csv", index=False, encoding="utf-8-sig")
    feel.round(4).to_csv(COMPATIBILITY / "books_vs_movies_feelings.csv", index=False, encoding="utf-8-sig")
    chart(res, CHARTS / "books_vs_movies_darkness.png")
    print(f"\nChart: {CHARTS / 'books_vs_movies_darkness.png'}")


if __name__ == "__main__":
    main()
