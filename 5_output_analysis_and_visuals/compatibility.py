"""This file is for assessing book-movie compatibility and alignment

The question: do the movies keep the emotional tone of the books?

    python3 5_output_analysis_and_visuals/compatibility.py
    python3 5_output_analysis_and_visuals/compatibility.py --books 1 2     # only some books
    python3 5_output_analysis_and_visuals/compatibility.py --input some_file.csv --out-dir some_folder

One story = one book and its film (Deathly Hallows: both films, in order, against the one book). Movie dialogue lines
are matched to book chapters by shared rare wording; a movie line's "scene" is its film and scene number.

It writes to compatibility/:
    chapters.csv       one row per book chapter: the book's tone next to the movie's
    matched_lines.csv  the movie lines found in the book, side by side
    movie_lines.csv    every spoken movie line and the chapter it was placed in, if any
    summary.csv        one row per story: how well the tone was kept overall (with how much was matched)
and the chart charts/4_tone_kept_by_chapter.png

It needs 3_emotion_analysis/output/harrypotter_sentences_with_emotions.csv, which label_all.py makes. The shared
scene_id of the combined dataset is not used here: this check works line by line and so can be compared with it.
"""
import argparse
import math
import re
from collections import Counter, defaultdict
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

import make_charts
from make_charts import COLORS, DARK, FEELINGS, GRAY, GRID, INK, finish, plt
from paths import CHARTS as DEFAULT_CHARTS, COMPATIBILITY as DEFAULT_OUT, SENTENCES_WITH_EMOTIONS, STORIES, read_sentences

OUT = DEFAULT_OUT
CHARTS = DEFAULT_CHARTS

MIN_WORDS = 4      # a movie line needs this many different words before we look for it in the book
MIN_SCORE = 0.6    # how alike two lines must be, from 0 (no shared words) to 1 (same words)
MIN_RARITY = 14    # the shared words must be unusual enough: "What are you doing?" proves nothing
REACH = 12         # a line this close to a matched line is taken to be from the same chapter
MIN_LINES = 15     # a chapter needs this many labelled lines on both sides to be compared
SHUFFLES = 10_000


# alignment

def words(text):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).lower().replace("’", "'"))


def find_matches(book, movie):
    """For each spoken movie line, the most similar book sentence in every chapter that has one."""
    book_words = [set(words(s)) for s in book["sentence"]]
    movie_words = [set(words(s)) for s in movie["sentence"]]
    counts = Counter(w for line in book_words + movie_words for w in line)
    total = len(book_words) + len(movie_words)
    rarity = {w: math.log(total / n) for w, n in counts.items()}
    size = lambda line: math.sqrt(sum(rarity[w] ** 2 for w in line))
    book_sizes = np.array([size(line) or 1 for line in book_words])
    where = defaultdict(list)
    for i, line in enumerate(book_words):
        for w in line:
            where[w].append(i)
    where = {w: np.array(rows) for w, rows in where.items()}

    chapters = book["chapter_num"].to_numpy()
    matches = []
    for line in movie_words:
        best = {}
        if len(line) >= MIN_WORDS:
            shared, shared_sq = np.zeros(len(book)), np.zeros(len(book))
            for w in line & where.keys():
                shared[where[w]] += rarity[w]
                shared_sq[where[w]] += rarity[w] ** 2
            score = shared_sq / (size(line) * book_sizes)
            for i in np.flatnonzero((score >= MIN_SCORE) & (shared >= MIN_RARITY)):
                if score[i] * shared[i] > best.get(chapters[i], (0,))[0]:
                    best[chapters[i]] = (score[i] * shared[i], score[i], i)
        matches.append(best)
    return matches


def keep_story_order(matches, chapters):
    """Pick the strongest set of matches whose chapters never go backwards. Returns {movie line: book row}."""
    best = {c: (0.0, None) for c in chapters}  # best chain so far that ends in each chapter
    for m, options in enumerate(matches):
        new = {}
        for c, (weight, _, i) in options.items():
            before = max((best[k] for k in chapters if k <= c), key=lambda chain: chain[0])
            new[c] = (before[0] + weight, (m, c, i, before[1]))
        for c, chain in new.items():
            if chain[0] > best[c][0]:
                best[c] = chain
    link, anchors = max(best.values(), key=lambda chain: chain[0])[1], {}
    while link:
        m, _, i, link = link
        anchors[m] = i
    return anchors


def place_lines(movie, anchors, chapter_of):
    """Give each movie line the chapter of the nearest matched line, if that is close and in the same scene."""
    spots = np.array(sorted(anchors))
    scenes = movie["scene_key"].to_numpy()
    placed = []
    for m in range(len(movie)):
        near = spots[(abs(spots - m) <= REACH) & (scenes[spots] == scenes[m])] if len(spots) else []
        placed.append(chapter_of[anchors[min(near, key=lambda s: abs(s - m))]] if len(near) else None)
    return placed


def align(book, movie):
    chapter_of = book["chapter_num"].to_numpy()
    anchors = keep_story_order(find_matches(book, movie), sorted(set(chapter_of)))
    return anchors, place_lines(movie, anchors, chapter_of)


# comparing the tone

def labelled(lines):
    return lines[~lines["emotion"].isin(["", "uncertain"])]


def dark(lines):
    return labelled(lines)["emotion"].isin(DARK).to_numpy(float)


def compare_chapter(book, movie):
    """The book's and movie's spoken lines for one chapter, as one spreadsheet row."""
    b, m = dark(book), dark(movie)
    row = {"book_lines": len(b), "movie_lines": len(m)}
    if len(b):
        row["book_dark_%"] = b.mean() * 100
    if len(m):
        row["movie_dark_%"] = m.mean() * 100
    if len(movie) == 0:
        row["verdict"] = "no movie lines matched"
    elif min(len(b), len(m)) < MIN_LINES:
        row["verdict"] = "too few lines"
    else:
        # one line of each kind is added to both sides so that small chapters are not trusted too much
        pb, pm = (b.sum() + 1) / (len(b) + 2), (m.sum() + 1) / (len(m) + 2)
        margin = 1.96 * math.sqrt(pb * (1 - pb) / (len(b) + 2) + pm * (1 - pm) / (len(m) + 2))
        row["difference"] = (m.mean() - b.mean()) * 100
        row["real_difference_low"], row["real_difference_high"] = (pm - pb - margin) * 100, (pm - pb + margin) * 100
        row["verdict"] = "no clear difference" if abs(pm - pb) < margin else "movie darker" if pm > pb else "movie lighter"
    for name, lines in (("book", book), ("movie", movie)):
        share = labelled(lines)["emotion"].value_counts(normalize=True) * 100
        for e in FEELINGS + ["neutral"]:
            row[f"{name}_{e}_%"] = share.get(e, 0) if len(share) else None
    return row


def similarity(b, m, weight):
    """Correlation: 1 = the dark chapters are the same ones, 0 = no link, -1 = opposite."""
    b, m = b - np.average(b, weights=weight), m - np.average(m, weights=weight)
    return (weight * b * m).sum() / math.sqrt((weight * b * b).sum() * (weight * m * m).sum())


def score_story(book, movie, table, rng):
    """Is the movie dark where the book is dark, more than if the chapters were paired up at random?"""
    used = table[table["difference"].notna()]
    b, m = used["book_dark_%"].to_numpy(float), used["movie_dark_%"].to_numpy(float)
    weight = np.minimum(used["book_lines"], used["movie_lines"]).to_numpy(float)
    real = similarity(b, m, weight)
    shuffled = []
    for _ in range(SHUFFLES):
        order = rng.permutation(len(m))
        shuffled.append(similarity(b, m[order], weight))
    # average gap, with each chapter counting by its number of movie lines; redraw the lines to see how far it moves
    pairs = [(dark(book[book["chapter_num"] == c]), dark(movie[movie["placed_in_chapter"] == c])) for c in used["chapter"]]
    share = np.array([len(y) for _, y in pairs]) / sum(len(y) for _, y in pairs)
    gaps = [100 * sum(w * (rng.choice(y, len(y)).mean() - rng.choice(x, len(x)).mean()) for w, (x, y) in zip(share, pairs))
            for _ in range(2000)]
    # yardstick: split the book's own lines into a movie-sized part and the rest, and see how alike those two are
    kept = []
    for _ in range(1000):
        halves = []
        for x, y in pairs:
            x, n = rng.permutation(x), min(len(y), len(x) // 2)
            halves.append((x[n:].mean(), x[:n].mean()))
        kept.append(similarity(*np.array(halves).T, weight))
    verdicts = table["verdict"].value_counts()
    return {"chapters": len(table), "chapters_compared": len(used),
            "no_clear_difference": verdicts.get("no clear difference", 0),
            "movie_darker": verdicts.get("movie darker", 0), "movie_lighter": verdicts.get("movie lighter", 0),
            "too_few_lines": verdicts.get("too few lines", 0), "no_movie_lines_matched": verdicts.get("no movie lines matched", 0),
            "movie_lines_placed_%": movie["placed_in_chapter"].notna().mean() * 100,
            "average_difference": (share * (m - b)).sum(),
            "average_difference_low": np.percentile(gaps, 2.5), "average_difference_high": np.percentile(gaps, 97.5),
            "similarity": real, "similarity_if_tone_was_kept": np.mean(kept),
            "chance_of_similarity_by_luck": (np.sum(np.array(shuffled) >= real) + 1) / (SHUFFLES + 1)}


# the chart

def draw(chapters):
    stories = list(dict.fromkeys(chapters["story"]))
    height = len(stories) * 3.3 + 2.0
    fig, axes = plt.subplots(len(stories), 1, figsize=(11, height), squeeze=False)
    axes = axes.ravel()
    fig.subplots_adjust(left=0.06, right=0.98, top=1 - 1.5 / height, bottom=1.2 / height, hspace=0.55)
    for ax, s in zip(axes, stories):
        t = chapters[chapters["story"] == s]
        ax.set_title(s, loc="left", fontsize=11, fontweight="bold")
        for _, r in t.iterrows():
            x, compared = r["chapter"], pd.notna(r["difference"])
            if compared:
                clear = r["verdict"] != "no clear difference"
                side = 0.17 if abs(r["difference"]) < 5 else 0  # put dots side by side when they would overlap
                ax.plot([x - side, x + side], [r["book_dark_%"], r["movie_dark_%"]], color=INK if clear else "#c4c4c4",
                        lw=2.5 if clear else 2, zorder=1)
                ax.scatter(x + side, r["movie_dark_%"], s=75, color=COLORS["movie"], edgecolor="white", lw=1.5, zorder=3)
            ax.scatter(x - side if compared else x, r["book_dark_%"], s=75 if compared else 40, color=COLORS["book"] if compared else "white",
                       edgecolor="white" if compared else COLORS["book"], lw=1.5, zorder=2)
        ax.set_xticks(t["chapter"])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlim(0.3, t["chapter"].max() + 0.7)
        ax.set_ylim(-3, chapters.loc[chapters["difference"].notna(), ["book_dark_%", "movie_dark_%"]].max().max() + 5)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    axes[-1].set_xlabel("book chapter")
    dot = dict(marker="o", linestyle="", markeredgecolor="white", markersize=9)
    handles = [plt.Line2D([], [], color=COLORS["book"], **dot), plt.Line2D([], [], color=COLORS["movie"], **dot),
               plt.Line2D([], [], color=INK, lw=2.5), plt.Line2D([], [], color="#c4c4c4", lw=2),
               plt.Line2D([], [], marker="o", linestyle="", markerfacecolor="white", markeredgecolor=COLORS["book"], markersize=7)]
    names = ["book", "movie", "clear difference", "gap could be chance", "book only: not enough lines to compare"]
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.012, 1 - 1.0 / height), ncol=5, frameon=False)
    make_charts.CHARTS = CHARTS
    finish(fig, "4_tone_kept_by_chapter.png", "Does the movie keep the book's tone, chapter by chapter?",
           "Share of spoken lines labelled anger, fear, sadness or disgust. Movie lines were matched to book chapters by shared wording.")


def main():
    global OUT, CHARTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=SENTENCES_WITH_EMOTIONS)
    parser.add_argument("--out-dir", default=DEFAULT_OUT)
    parser.add_argument("--charts-dir", default=DEFAULT_CHARTS)
    parser.add_argument("--books", type=int, nargs="+", default=list(STORIES), help="book numbers 1-7")
    args = parser.parse_args()
    OUT, CHARTS = Path(args.out_dir), Path(args.charts_dir)

    df = read_sentences(args.input)
    df["sentence_id"] = df["sentence_id"].astype(int)
    df = df.sort_values("sentence_id", kind="stable")  # file order = reading order
    rng = np.random.default_rng(0)
    chapters, matched, placed, summary = [], [], [], []
    for num in args.books:
        s = STORIES[num]
        story = df[df["book_num"] == str(num)]
        book = story[story["source"] == "book"].reset_index(drop=True)
        book["chapter_num"] = book["chapter_num"].astype(float).astype(int)
        movie = story[(story["source"] == "movie") & (story["type"] == "dialogue")].reset_index(drop=True)
        movie["scene_key"] = movie["book_title"] + " | scene " + movie["chapter_num"]  # a scene is unique within its film
        movie["scene"] = movie["scene_key"]
        anchors, movie["placed_in_chapter"] = align(book, movie)
        movie["placed_in_chapter"] = movie["placed_in_chapter"].astype("Int64")
        movie["found_in_book"] = ["yes" if m in anchors else "" for m in range(len(movie))]

        talk = book[book["type"] == "dialogue"]
        rows = []
        for c in sorted(book["chapter_num"].unique()):
            mine = movie[movie["placed_in_chapter"].eq(c).fillna(False)]
            rows.append({"story": s, "chapter": c, **compare_chapter(talk[talk["chapter_num"] == c], mine)})
        table = pd.DataFrame(rows)
        chapters.append(table)
        summary.append({"story": s, **score_story(talk, movie, table, rng)})
        placed.append(movie.assign(story=s)[["story", "book_title", "scene", "scene_id", "speaker", "sentence", "emotion",
                                             "placed_in_chapter", "found_in_book"]])
        for m, i in anchors.items():
            matched.append({"story": s, "chapter": book.at[i, "chapter_num"], "scene": movie.at[m, "scene"], "movie_row": m,
                            "movie_speaker": movie.at[m, "speaker"], "movie_line": movie.at[m, "sentence"],
                            "movie_emotion": movie.at[m, "emotion"], "book_line": book.at[i, "sentence"],
                            "book_emotion": book.at[i, "emotion"]})

    OUT.mkdir(parents=True, exist_ok=True)
    CHARTS.mkdir(parents=True, exist_ok=True)
    chapters, summary = pd.concat(chapters), pd.DataFrame(summary)
    first = ["story", "chapter", "verdict", "book_dark_%", "movie_dark_%", "difference", "real_difference_low", "real_difference_high", "book_lines", "movie_lines"]
    chapters = chapters[first + [c for c in chapters if c not in first]]
    chapters.round(1).to_csv(OUT / "chapters.csv", index=False)
    matched = pd.DataFrame(matched).sort_values(["movie_row"], kind="stable")
    matched["story"] = pd.Categorical(matched["story"], [STORIES[n] for n in args.books])
    matched.sort_values("story", kind="stable").drop(columns="movie_row").to_csv(OUT / "matched_lines.csv", index=False)
    pd.concat(placed).rename(columns={"book_title": "film", "scene_id": "linked_scene_id"}).to_csv(OUT / "movie_lines.csv", index=False)
    summary.round(3).to_csv(OUT / "summary.csv", index=False)
    draw(chapters)
    print(summary.set_index("story").T.round(3).to_string())
    print(f"\nsaved {OUT} and {CHARTS / '4_tone_kept_by_chapter.png'}")


if __name__ == "__main__":
    main()
