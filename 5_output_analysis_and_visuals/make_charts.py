"""
Chart the emotions of the Harry Potter books and films.

    python3 5_output_analysis_and_visuals/make_charts.py
    python3 5_output_analysis_and_visuals/make_charts.py --input some_file.csv --out-dir some_folder

Reads 3_emotion_analysis/output/harrypotter_sentences_with_emotions.csv (made by label_all.py) and writes 3 pictures
and their numbers to charts/. Stories are the 7 books; each book is compared with its film (Deathly Hallows: both
films, in order). "Uncertain" sentences (the models did not agree) and unlabelled rows are left out.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from paths import CHARTS as DEFAULT_CHARTS, SENTENCES_WITH_EMOTIONS, STORIES as STORY_NAMES, read_sentences

CHARTS = DEFAULT_CHARTS                 # main() can change this with --out-dir
STORIES = list(STORY_NAMES)             # book numbers 1-7
GRID_COLS = 4                           # the per-story charts are laid out 4 across
FEELINGS = ["anger", "fear", "sadness", "disgust", "surprise", "joy"]
DARK = ["anger", "fear", "sadness", "disgust"]
COLORS = {"book": "#257de0", "movie": "#f47230"}
INK, GRAY, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
NOTE = ("Emotions were labelled by a vote of three computer models. They have not yet been checked against hand labels "
        "on Harry Potter text,\nso read the broad pattern, not exact values.")

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def load(path=SENTENCES_WITH_EMOTIONS):
    df = read_sentences(path)
    df = df[~df["emotion"].isin(["", "uncertain"])].copy()
    df["book_num"] = df["book_num"].astype(int)
    df["order"] = df["sentence_id"].astype(int)  # file order = reading order; the Deathly Hallows films follow each other
    return df


def grid(n, fig_w, row_h, top_in, bottom_in, **kwargs):
    """Axes for n stories, GRID_COLS across; the unused cells are hidden. Returns (fig, flat list of the used axes)."""
    rows = -(-n // GRID_COLS)
    fig, axes = plt.subplots(rows, GRID_COLS, figsize=(fig_w, rows * row_h + top_in + bottom_in), **kwargs)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, list(axes[:n])


def slices(part, n):
    """Cut a story into n equal parts, in reading order."""
    part = part.sort_values("order")
    return part.assign(slice=np.arange(len(part)) * n // len(part))


def finish(fig, name, title, subtitle):
    fig.text(0.02, 0.975, title, fontsize=15, fontweight="bold", va="top")
    fig.text(0.02, 0.975 - 0.32 / fig.get_figheight(), subtitle, fontsize=10.5, color=GRAY, va="top")
    fig.text(0.02, 0.015, NOTE, fontsize=8.5, color=GRAY, va="bottom")
    fig.savefig(CHARTS / name, dpi=170, facecolor="white")
    plt.close(fig)


def through_the_story(df):
    rows, n = [], 20
    height = len(STORIES) * 3.0 + 2.4
    fig, axes = plt.subplots(len(STORIES), 2, figsize=(11, height))
    fig.subplots_adjust(left=0.09, right=0.9, top=1 - 1.3 / height, bottom=1.15 / height, hspace=0.5, wspace=0.16)
    grids = {}
    for s in STORIES:
        for kind in COLORS:
            part = slices(df[(df["book_num"] == s) & (df["source"] == kind)], n)
            table = pd.crosstab(part["slice"], part["emotion"], normalize="index").reindex(columns=FEELINGS, fill_value=0) * 100
            grids[s, kind] = table
            rows.append(table.round(1).assign(story=STORY_NAMES[s], source=kind).reset_index())
    top = np.ceil(max(g.to_numpy().max() for g in grids.values()) / 5) * 5
    for i, s in enumerate(STORIES):
        for j, kind in enumerate(COLORS):
            ax = axes[i, j]
            image = ax.pcolormesh(np.arange(n + 1) * 100 / n, np.arange(7), grids[s, kind].T, cmap=BLUES,
                                  vmin=0, vmax=top, edgecolors="white", linewidth=1.5)
            ax.invert_yaxis()
            ax.set_title(f"{STORY_NAMES[s]}: {kind}", loc="left", fontsize=11, fontweight="bold")
            ax.set_yticks(np.arange(6) + 0.5, FEELINGS if j == 0 else [""] * 6)
            ax.set_xticks([0, 50, 100], ["start", "middle", "end"])
            for label, side in zip(ax.get_xticklabels(), ["left", "center", "right"]):
                label.set_ha(side)
            ax.spines[:].set_visible(False)
            if (s, kind) == (7, "movie"):  # two films: mark where the second one starts
                part = slices(df[(df["book_num"] == s) & (df["source"] == kind)], n)
                split = part["book_title"].str.contains("Part 1").mean() * 100
                ax.plot([split, split], [0, 6], color=INK, lw=1.5)
                ax.text(split, 6.95, "Part 2 starts", ha="center", va="center", fontsize=8.5, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
                ax.get_xticklabels()[1].set_visible(False)
    bar = fig.colorbar(image, cax=fig.add_axes([0.925, 0.5 - 0.15 * 9.4 / height * 1.0, 0.014, 0.3 * 9.4 / height * 1.0]))
    bar.outline.set_visible(False)
    bar.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    bar.ax.set_title("share of\nsentences", fontsize=8.5, color=GRAY, loc="left")
    finish(fig, "1_emotions_through_each_story.png", "How the emotions change through each story",
           "Each story is cut into 20 equal parts. Darker blue means more sentences with that emotion. Neutral is not shown.")
    pd.concat(rows).to_csv(CHARTS / "1_emotions_through_each_story.csv", index=False)


def book_against_movie(df):
    talk, rows, n = df[df["type"] == "dialogue"], [], 10
    fig, axes = grid(len(STORIES), 16, 3.0, 1.9, 1.0, sharey=True)
    height = fig.get_figheight()
    fig.subplots_adjust(left=0.04, right=0.99, top=1 - 1.9 / height, bottom=1.0 / height, wspace=0.1, hspace=0.45)
    for ax, s in zip(axes, STORIES):
        for kind, color in COLORS.items():
            part = slices(talk[(talk["book_num"] == s) & (talk["source"] == kind)], n)
            group = part["emotion"].isin(DARK).groupby(part["slice"])
            share, count = group.mean(), group.size()
            spread = 1.96 * np.sqrt(share * (1 - share) / count)
            x = np.arange(n) * 100 / n + 50 / n
            ax.fill_between(x, (share - spread) * 100, (share + spread) * 100, color=color, alpha=0.12, lw=0)
            ax.plot(x, share * 100, color=color, lw=2, label=kind, solid_capstyle="round")
            rows.append(pd.DataFrame({"story": STORY_NAMES[s], "source": kind, "part": share.index + 1, "lines": count.to_numpy(),
                                      "dark_share": (share * 100).round(1).to_numpy()}))
        ax.set_title(STORY_NAMES[s], loc="left", fontsize=11, fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_ylim(0, None)
        ax.set_xticks([0, 50, 100], ["start", "middle", "end"])
        for label, side in zip(ax.get_xticklabels(), ["left", "center", "right"]):
            label.set_ha(side)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines[["top", "left", "right"]].set_visible(False)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.95 / height), ncol=2, frameon=False)
    finish(fig, "2_dark_dialogue_book_and_movie.png", "How dark the dialogue is, book against movie",
           "Share of spoken lines labelled anger, fear, sadness or disgust, in 10 equal parts. "
           "Shading: how far each point could be off by chance.")
    pd.concat(rows).to_csv(CHARTS / "2_dark_dialogue_book_and_movie.csv", index=False)


def dialogue_by_emotion(df):
    talk = df[df["type"] == "dialogue"]
    table = pd.crosstab([talk["book_num"], talk["source"]], talk["emotion"], normalize="index").reindex(columns=FEELINGS, fill_value=0) * 100
    fig, axes = grid(len(STORIES), 16, 3.0, 1.9, 1.0, sharex=True, sharey=True)
    height = fig.get_figheight()
    fig.subplots_adjust(left=0.06, right=0.99, top=1 - 1.9 / height, bottom=1.0 / height, wspace=0.1, hspace=0.45)
    top = np.ceil(table.to_numpy().max() / 2.5) * 2.5 + 2.5
    for ax, s in zip(axes, STORIES):
        for i, e in enumerate(FEELINGS):
            b, m = table.loc[(s, "book"), e], table.loc[(s, "movie"), e]
            gap = 0.13 if abs(b - m) < 0.6 else 0  # nudge dots apart when they would overlap
            ax.plot([b, m], [i - gap, i + gap], color="#c4c4c4", lw=2, zorder=1)
            for kind, v, y in (("book", b, i - gap), ("movie", m, i + gap)):
                ax.scatter(v, y, s=85, color=COLORS[kind], edgecolor="white", lw=1.5, zorder=2,
                           label=kind if i == 0 else None)
        ax.set_yticks(range(6), FEELINGS)
        ax.set_ylim(5.6, -0.6)
        ax.set_xlim(0, top)
        ax.set_xticks(np.arange(0, top, 5))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_title(STORY_NAMES[s], loc="left", fontsize=11, fontweight="bold")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.012, 1 - 0.95 / height), ncol=2, frameon=False)
    finish(fig, "3_dialogue_emotions_book_and_movie.png", "Which emotions the characters speak with, book against movie",
           "Share of spoken lines with each emotion. Neutral lines are counted but not shown.")
    table.rename(index=STORY_NAMES, level=0).round(1).to_csv(CHARTS / "3_dialogue_emotions_book_and_movie.csv")


def main():
    global CHARTS
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=SENTENCES_WITH_EMOTIONS)
    parser.add_argument("--out-dir", default=DEFAULT_CHARTS)
    args = parser.parse_args()
    CHARTS = Path(args.out_dir)
    CHARTS.mkdir(parents=True, exist_ok=True)
    sentences = load(args.input)
    through_the_story(sentences)
    book_against_movie(sentences)
    dialogue_by_emotion(sentences)
    print(f"saved 3 charts in {CHARTS}")


if __name__ == "__main__":
    main()
