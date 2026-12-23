"""
Chart the emotions from data/sentences_with_emotions.csv.

    python3 make_charts.py   # writes 3 pictures and their numbers to charts/

"Uncertain" sentences (all three models disagreed) and unlabelled rows are left out.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).parent
CHARTS = HERE / "charts"
STORIES = ["The Hunger Games", "Catching Fire", "Mockingjay"]
FEELINGS = ["anger", "fear", "sadness", "disgust", "surprise", "joy"]
DARK = ["anger", "fear", "sadness", "disgust"]
COLORS = {"book": "#257de0", "movie": "#f47230"}
INK, GRAY, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
NOTE = ("Emotions were labelled by a vote of three computer models, which matched a person's labels about 66% of the "
        "time on a 95-sentence test.\nThey miss a lot of joy, so read the broad pattern, not exact values.")

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": GRAY, "xtick.color": GRAY, "ytick.color": GRAY,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def load():
    df = pd.read_csv(HERE / "data" / "sentences_with_emotions.csv", dtype=str, keep_default_na=False)
    df = df[~df["emotion"].isin(["", "uncertain"])].copy()
    df["order"] = df["sequence_num"].astype(int)
    return df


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
    fig, axes = plt.subplots(3, 2, figsize=(11, 9.4))
    fig.subplots_adjust(left=0.09, right=0.9, top=0.86, bottom=0.12, hspace=0.42, wspace=0.16)
    grids = {}
    for s in STORIES:
        for kind in COLORS:
            part = slices(df[(df["book_title"] == s) & (df["source"] == kind)], n)
            table = pd.crosstab(part["slice"], part["emotion"], normalize="index").reindex(columns=FEELINGS, fill_value=0) * 100
            grids[s, kind] = table
            rows.append(table.round(1).assign(story=s, source=kind).reset_index())
    top = np.ceil(max(g.to_numpy().max() for g in grids.values()) / 5) * 5
    for i, s in enumerate(STORIES):
        for j, kind in enumerate(COLORS):
            ax = axes[i, j]
            image = ax.pcolormesh(np.arange(n + 1) * 100 / n, np.arange(7), grids[s, kind].T, cmap=BLUES,
                                  vmin=0, vmax=top, edgecolors="white", linewidth=1.5)
            ax.invert_yaxis()
            only = " (dialogue only)" if (s, kind) == ("Mockingjay", "movie") else ""
            ax.set_title(f"{s}: {kind}{only}", loc="left", fontsize=11, fontweight="bold")
            ax.set_yticks(np.arange(6) + 0.5, FEELINGS if j == 0 else [""] * 6)
            ax.set_xticks([0, 50, 100], ["start", "middle", "end"])
            for label, side in zip(ax.get_xticklabels(), ["left", "center", "right"]):
                label.set_ha(side)
            ax.spines[:].set_visible(False)
            if (s, kind) == ("Mockingjay", "movie"):
                part = slices(df[(df["book_title"] == s) & (df["source"] == kind)], n)
                split = (part["chapter"] == "Part 1").mean() * 100
                ax.plot([split, split], [0, 6], color=INK, lw=1.5)
                ax.text(split, 6.95, "Part 2 starts", ha="center", va="center", fontsize=8.5, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
                ax.get_xticklabels()[1].set_visible(False)
    bar = fig.colorbar(image, cax=fig.add_axes([0.925, 0.35, 0.014, 0.3]))
    bar.outline.set_visible(False)
    bar.ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    bar.ax.set_title("share of\nsentences", fontsize=8.5, color=GRAY, loc="left")
    finish(fig, "1_emotions_through_each_story.png", "How the emotions change through each story",
           "Each story is cut into 20 equal parts. Darker blue means more sentences with that emotion. Neutral is not shown.")
    pd.concat(rows).to_csv(CHARTS / "1_emotions_through_each_story.csv", index=False)


def book_against_movie(df):
    talk, rows, n = df[df["type"] == "dialogue"], [], 10
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.7, bottom=0.21, wspace=0.08)
    for ax, s in zip(axes, STORIES):
        for kind, color in COLORS.items():
            part = slices(talk[(talk["book_title"] == s) & (talk["source"] == kind)], n)
            group = part["emotion"].isin(DARK).groupby(part["slice"])
            share, count = group.mean(), group.size()
            spread = 1.96 * np.sqrt(share * (1 - share) / count)
            x = np.arange(n) * 100 / n + 50 / n
            ax.fill_between(x, (share - spread) * 100, (share + spread) * 100, color=color, alpha=0.12, lw=0)
            ax.plot(x, share * 100, color=color, lw=2, label=kind, solid_capstyle="round")
            rows.append(pd.DataFrame({"story": s, "source": kind, "part": share.index + 1, "lines": count.to_numpy(),
                                      "dark_share": (share * 100).round(1).to_numpy()}))
        ax.set_title(s, loc="left", fontsize=11, fontweight="bold")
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
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.012, 0.86), ncol=2, frameon=False)
    finish(fig, "2_dark_dialogue_book_and_movie.png", "How dark the dialogue is, book against movie",
           "Share of spoken lines labelled anger, fear, sadness or disgust, in 10 equal parts. "
           "Shading: how far each point could be off by chance.")
    pd.concat(rows).to_csv(CHARTS / "2_dark_dialogue_book_and_movie.csv", index=False)


def dialogue_by_emotion(df):
    talk = df[df["type"] == "dialogue"]
    table = pd.crosstab([talk["book_title"], talk["source"]], talk["emotion"], normalize="index") * 100
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.7, bottom=0.21, wspace=0.08)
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
        ax.set_xlim(0, 17.5)
        ax.set_xticks([0, 5, 10, 15])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.set_title(s, loc="left", fontsize=11, fontweight="bold")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.012, 0.86), ncol=2, frameon=False)
    finish(fig, "3_dialogue_emotions_book_and_movie.png", "Which emotions the characters speak with, book against movie",
           "Share of spoken lines with each emotion. Neutral lines are counted but not shown.")
    table.round(1).to_csv(CHARTS / "3_dialogue_emotions_book_and_movie.csv")


if __name__ == "__main__":
    CHARTS.mkdir(exist_ok=True)
    sentences = load()
    through_the_story(sentences)
    book_against_movie(sentences)
    dialogue_by_emotion(sentences)
    print("saved 3 charts in charts/")
