"""
Three more book-vs-movie comparisons, using the line scores saved by compare_books_movies.py (run that first):

    python3 5_output_analysis_and_visuals/compare_characters_scenes.py       # about 30 seconds

1. emotions overall: the share of spoken lines with each feeling, averaged over the seven stories. A second version also
   compares questions with questions and "!" with "!", as books have more of both and EmoLit finds more feelings there
2. characters: mood and feelings of everyone with at least MIN_LINES spoken lines in the books and in the movies
3. matched scenes: only movie scenes with a strong match in the book, against just that book passage

Like is compared with like: book lines are weighted to have the movie's mix of line lengths, and for characters also the
movie's mix of stories (so Dumbledore isn't "darker" only because the movies give him more lines in a dark story).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from compare_books_movies import FEELINGS, INK, MUTED, SEED, chart, load
from paths import CHARTS, COMPATIBILITY, PREPROCESSING, STORIES, read_sentences

MIN_LINES, DRAWS = 100, 2000
# same rules as the hand-checked sheet (labels/scene_pairs_20_done.csv)
MIN_SCENES = 8                          # fewer matched scenes than this is too few for a story of its own
ROWS, DIALOGUE, MIN_SAME_LINES, MIN_LIKENESS = (10, 30), 4, 2, 0.1
SHARES = [f"has_{f}" for f in FEELINGS] + ["has_none"]
NAMES = {f: f for f in FEELINGS} | {"surprise": "surprise /\ncuriosity", "none": "no strong\nfeeling"}

# Tom Riddle is kept apart from Voldemort. "Moody" includes the impostor in Goblet of Fire, as both tellings name him Moody.
SAME_PERSON = {
    "McGonagall": ["Professor McGonagall", "Professor Mcgonagall"], "Lupin": ["Professor Lupin"],
    "Umbridge": ["Professor Umbridge"], "Dumbledore": ["Professor Dumbledore", "Albus Dumbledore", "Albus"],
    "Sirius": ["Sirius Black", "Black"], "Draco": ["Malfoy", "Draco Malfoy", "Dracoo"],
    "Lucius": ["Lucius Malfoy", "Mr. Malfoy", "Lucious Malfoy"], "Moody": ["Mad-Eye Moody", "Mad-Eye"],
    "Mr. Weasley": ["Mr Weasley", "Arthur Weasley", "Arthur"], "Mrs. Weasley": ["Mrs Weasley"],
    "Vernon": ["Uncle Vernon", "Vernon Dursley", "Mr. Dursley", "Uncle . Vernon"], "Fudge": ["Cornelius Fudge"],
    "Voldemort": ["Voldemont", "Voldehort"], "Lockhart": ["Gilderoy Lockhart"], "Bellatrix": ["Bella"],
    "Snape": ["Young Snape", "Professor Snape", "Severus Snape"], "Hagrid": ["Young Hagrid"], "Slughorn": ["Professor Slughorn"],
    "Harry": ["Older Harry", "Harry Potter", "Albert Runcorn/Harry"], "Hermione": ["Older Hermione", "Hermione Granger", "Mafalda Hopkirk/Hermione"],
    "Ron": ["Row", "Sron", "Is Ron", "Reg Cattermole/Ron"], "Fred": ["Fred Weasley"], "George": ["George Weasley"],
    "Luna": ["Luna Lovegood"], "Neville": ["Neville Longbottom"],
}
PERSON = {alias: name for name, aliases in SAME_PERSON.items() for alias in aliases}


def spread(b, m, values, groups):
    """Movie minus book for several values at once, on lines matched by `groups`. The error comes from redrawing whole
    chapters and scenes. Movie lines with no book line of the same kind are left out."""
    rng = np.random.default_rng(SEED)
    both = pd.MultiIndex.from_frame(b[groups]).unique().intersection(pd.MultiIndex.from_frame(m[groups]).unique())
    sums, sizes = [], []
    for df in (b, m):
        kind = both.get_indexer(pd.MultiIndex.from_frame(df[groups]))
        df, kind = df[kind >= 0], kind[kind >= 0]
        part = pd.factorize(df["part"])[0]
        shape = (part.max() + 1, len(both))
        size = np.zeros(shape)
        np.add.at(size, (part, kind), 1)
        total = np.zeros((len(values), *shape))
        for v, name in enumerate(values):
            np.add.at(total[v], (part, kind), df[name].to_numpy(float))
        n = len(size)
        w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), DRAWS)])
        sizes.append(w @ size)
        sums.append(np.einsum("dp,vpk->vdk", w, total))
    (bs, ms), (bn, mn) = sums, sizes
    ok = (bn > 0) & (mn > 0)                       # a redraw can leave out every line of some kind
    weight = np.where(ok, mn, 0)
    weight = weight / weight.sum(1, keepdims=True)
    book = (bs / np.maximum(bn, 1) * weight).sum(2)
    movie = (ms / np.maximum(mn, 1) * weight).sum(2)
    change = movie - book
    return pd.DataFrame({"book": book[:, 0], "movie": movie[:, 0], "change": change[:, 0], "se": change[:, 1:].std(axis=1)}, index=values)


def ranges(df, tests):
    """Ranges wide enough that `tests` of them hold together about 95% of the time."""
    from scipy.stats import norm
    z = norm.ppf(1 - 0.025 / tests)
    return df.assign(low=df["change"] - z * df["se"], high=df["change"] + z * df["se"])


def overall(book, movie, groups=("bin",)):
    per = [spread(book[book["book_num"] == str(n)], movie[movie["book_num"] == str(n)], SHARES, list(groups)) for n in STORIES]
    out = sum(p[["book", "movie", "change"]] for p in per) / len(per)
    out["se"] = np.sqrt(sum(p["se"] ** 2 for p in per)) / len(per)
    out["stories_up"] = sum((p["change"] > 0).astype(int) for p in per)
    out = ranges(out, len(SHARES))
    out[["book", "movie", "change", "se", "low", "high"]] *= 100
    out.insert(0, "story", [NAMES[i[4:]].replace("\n", " ") for i in out.index])
    return out.reset_index(drop=True)


def characters(book, movie, groups=("book_num", "length")):
    mood, feel = [], []
    b_all, m_all = book.groupby("person"), movie.groupby("person")
    names = [n for n, g in m_all if n and len(g) >= MIN_LINES and n in b_all.groups and len(b_all.get_group(n)) >= MIN_LINES]
    names.sort(key=lambda n: -len(m_all.get_group(n)))
    for n in names:
        b, m = b_all.get_group(n), m_all.get_group(n)
        r = spread(b, m, ["darkness"] + SHARES, list(groups))
        mood.append({"story": n, "book_lines": len(b), "movie_lines": len(m)} | r.loc["darkness"].to_dict())
        feel.append(r.loc[SHARES].rename_axis("feeling").reset_index().assign(character=n))
    feel = pd.concat(feel)
    feel["feeling"] = feel["feeling"].str[4:]
    return ranges(pd.DataFrame(mood), len(names)), ranges(feel, len(feel))


def feelings_chart(feel, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    order = [s[4:] for s in SHARES]
    names = feel["character"].drop_duplicates().tolist()
    grid = lambda c: feel.pivot(index="character", columns="feeling", values=c).loc[names, order].to_numpy(float) * 100
    clear = (feel.assign(clear=(feel["low"] > 0) | (feel["high"] < 0))
             .pivot(index="character", columns="feeling", values="clear").loc[names, order].to_numpy())
    blues = LinearSegmentedColormap.from_list("b", ["#ffffff", "#257de0", "#0d3f7a"])
    both = LinearSegmentedColormap.from_list("d", ["#257de0", "#f0f0f0", "#ec4647"])
    book, movie, change = grid("book"), grid("movie"), grid("change")
    top, lim = max(book.max(), movie.max()), np.abs(change).max()
    fig, axes = plt.subplots(1, 3, figsize=(19, 0.42 * len(names) + 1.6), sharey=True, gridspec_kw={"wspace": 0.05})
    for ax, data, title in zip(axes, (book, movie, change), ("Books: % of their lines", "Movies: % of their lines", "Movie minus book (points)")):
        diff = data is change
        ax.pcolormesh(np.arange(len(order) + 1), np.arange(len(names) + 1), data, cmap=both if diff else blues,
                      vmin=-lim if diff else 0, vmax=lim if diff else top, edgecolor="white", lw=2)
        for i in range(len(names)):
            for j in range(len(order)):
                strong = diff and clear[i, j]
                dark = abs(data[i, j]) > (lim * 0.6 if diff else top * 0.45)
                ax.text(j + 0.5, i + 0.5, (f"{data[i, j]:+.0f}" if abs(data[i, j]) >= 0.5 else "0") + ("*" if strong else "") if diff else f"{data[i, j]:.0f}",
                        ha="center", va="center", fontsize=10.5, color="white" if dark else INK, fontweight="bold" if strong else "normal")
        ax.set_xticks(np.arange(len(order)) + 0.5, [NAMES[o] for o in order], fontsize=9.5)
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(len(names)) + 0.5, names, fontsize=11)
        ax.set_title(title, loc="left", fontsize=12.5, pad=12, color=INK)
        ax.tick_params(length=0, colors=INK)
        ax.spines[:].set_visible(False)
    axes[0].invert_yaxis()
    h = fig.get_figheight()
    fig.suptitle("Harry Potter: what each character feels in the books and in the movies", x=0.09, ha="left", fontsize=16, fontweight="bold", y=0.88 + 1.15 / h)
    fig.text(0.09, 0.09, "* = clear difference; the rest could be luck. A line can have more than one feeling, so rows don't add up to 100. EmoLit's guesses, "
             "comparing lines of similar length from the same stories.", color=MUTED, fontsize=10, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")


def matched(df):
    """Spoken lines of the strongest scene matches, book side and movie side."""
    sys.path.insert(0, str(PREPROCESSING))
    from find_passages import find
    every = read_sentences()
    found = find(every)
    keep = found[found["rows"].between(*ROWS) & (found["dialogue"] >= DIALOGUE) & (found["same_lines"] >= MIN_SAME_LINES)
                 & (found["likeness"] >= MIN_LIKENESS)].copy()
    place = {u: i for i, u in enumerate(every["uid"])}
    at = df["uid"].map(place)
    # scenes that share book sentences are redrawn together
    keep["a"], keep["b"] = keep["first"].map(place), keep["last"].map(place)
    keep = keep.sort_values("a")
    keep["group"] = (keep["a"] > keep["b"].cummax().shift(fill_value=-1)).cumsum()
    b, m = [], []
    for k in keep.itertuples():
        bb = df[at.between(k.a, k.b) & (df["source"] == "book")]
        mm = df[(df["source"] == "movie") & (df["book_title"] == k.book_title) & (df["chapter_num"] == k.scene.removeprefix("Scene "))]
        if len(bb) and len(mm):
            b.append(bb.assign(part=k.group))
            m.append(mm.assign(part=k.group))
    return pd.concat(b), pd.concat(m), len(found)


def paired(b, m, values):
    """Like spread(), but a movie scene and its book passage are always redrawn together."""
    rng = np.random.default_rng(SEED)
    parts = sorted(set(b["part"]) & set(m["part"]))
    n, k = len(parts), int(max(b["bin"].max(), m["bin"].max())) + 1
    w = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1 / n), DRAWS)])
    row, rows = {p: i for i, p in enumerate(parts)}, []

    def add(df, value=None):
        t = np.zeros((n, k))
        np.add.at(t, (df["part"].map(row).to_numpy(), df["bin"].to_numpy(int)), 1 if value is None else df[value].to_numpy(float))
        return w @ t
    b, m = b[b["part"].isin(parts)], m[m["part"].isin(parts)]
    bn, mn = add(b), add(m)
    weight = np.where(bn > 0, mn, 0)
    weight = weight / weight.sum(1, keepdims=True)
    for v in values:
        x = (add(b, v) / np.maximum(bn, 1) * weight).sum(1)
        y = (add(m, v) / np.maximum(mn, 1) * weight).sum(1)
        rows.append(dict(book=x[0], movie=y[0], change=y[0] - x[0], se=(y - x)[1:].std()))
    return pd.DataFrame(rows, index=values)


def main():
    df = load()
    df["person"] = df["speaker"].str.replace(r"[’']s$", "", regex=True).map(lambda s: PERSON.get(s, s))
    df["length"] = pd.cut(df["sentence"].str.split().str.len().clip(lower=1), [0, 3, 8, 10_000], labels=False)
    last = df["sentence"].str.strip(" ”\"’'").str[-1]
    df["ending"] = last.where(last.isin(["?", "!"]), "other")
    book, movie = df[df["source"] == "book"], df[df["source"] == "movie"]
    CHARTS.mkdir(parents=True, exist_ok=True)
    save = lambda t, name: t.round(4).to_csv(COMPATIBILITY / f"{name}.csv", index=False, encoding="utf-8-sig")

    feel = overall(book, movie)
    print("EMOTIONS OVERALL (% of lines)\n" + feel.round(2).to_string(index=False))
    save(feel.rename(columns={"story": "feeling"}), "emotions_overall")
    chart(feel, CHARTS / "emotions_overall.png", "Harry Potter: which emotions differ between the books and the movies?", "% of spoken lines with each feeling",
          "← fewer lines        more lines →", 1, 6, "Average of the seven stories, comparing lines of similar length. EmoLit's guesses; "
          "a line can have more than one feeling.")
    same = overall(book, movie, ("bin", "ending"))
    print("\nThe same, also comparing only lines with the same ending (? or ! or neither)\n" + same.round(2).to_string(index=False))
    save(same.rename(columns={"story": "feeling"}), "emotions_overall_same_ending")
    chart(same, CHARTS / "emotions_overall_same_ending.png", "Harry Potter: which emotions differ, once questions and exclamations are matched?",
          "% of spoken lines with each feeling", "← fewer lines        more lines →", 1, 6, "Average of the seven stories, comparing lines of similar length "
          "that end the same way (?, ! or neither).\nEmoLit's guesses; a line can have more than one feeling.")

    mood, by_feeling = characters(book, movie)
    print("\nCHARACTERS: MOOD\n" + mood.round(3).to_string(index=False))
    clear = by_feeling[(by_feeling["low"] > 0) | (by_feeling["high"] < 0)]
    print(f"\nCHARACTERS: CLEAR FEELING DIFFERENCES ({len(clear)} of {len(by_feeling)})\n" + clear.round(3).to_string(index=False))
    _, ended = characters(book, movie, ("book_num", "length", "ending"))
    clear = ended[(ended["low"] > 0) | (ended["high"] < 0)]
    print(f"\nThe same with matching endings ({len(clear)} of {len(ended)})\n" + clear.round(3).to_string(index=False))
    save(ended, "characters_feelings_same_ending")
    save(mood.rename(columns={"story": "character"}), "characters_mood")
    save(by_feeling, "characters_feelings")
    chart(mood, CHARTS / "characters_mood.png", "Harry Potter: who is darker or lighter in the movies?", "Average mood of each character's lines",
          height=0.52 * len(mood) + 1.2, note="EmoLit's guesses (dark feelings minus joy), comparing lines of similar length from the same stories. "
          f"Characters with at least {MIN_LINES} lines in both, most movie lines first.")
    feelings_chart(by_feeling, CHARTS / "characters_feelings.png")

    b, m, scenes = matched(df)
    count = lambda x: x.drop_duplicates(["book_title", "chapter_num"]).shape[0]
    print(f"\nMATCHED SCENES: {count(m)} of {scenes} movie scenes, {len(m):,} movie lines and {b['uid'].nunique():,} different book lines")
    rows = [{"story": "All seven stories", "scenes": count(m)} | paired(b, m, ["darkness"]).iloc[0].to_dict()]
    for n, story in STORIES.items():
        bb, mm = b[b["book_num"] == str(n)], m[m["book_num"] == str(n)]
        rows.append({"story": story, "scenes": count(mm)} | paired(bb, mm, ["darkness"]).iloc[0].to_dict())
    res = pd.DataFrame(rows)
    print("Too few scenes to show on their own:", ", ".join(f"{r.story} ({r.scenes})" for r in res.itertuples() if r.scenes < MIN_SCENES))
    res = res[res["scenes"] >= MIN_SCENES].reset_index(drop=True)
    res = ranges(res, len(res))
    print(res.round(3).to_string(index=False))
    f = ranges(paired(b, m, SHARES), len(SHARES))
    print("\nFeelings in the matched scenes (%)\n" + (f * 100).round(1).to_string())
    rest = book[~book["uid"].isin(b["uid"])]
    print(f"\nBook lines inside the matched passages: darkness {b.drop_duplicates('uid')['darkness'].mean():.3f}; all other book lines {rest['darkness'].mean():.3f}")
    save(res, "matched_scenes_darkness")
    save(f.reset_index(names="feeling"), "matched_scenes_feelings")
    label = res.assign(story=[f"{s} ({k})" for s, k in zip(res["story"], res["scenes"])])
    chart(label, CHARTS / "matched_scenes_darkness.png", "Harry Potter: when a scene is in both, is the movie darker or lighter?",
          "Average mood of the spoken lines (number of scenes)", height=6.4,
          note="Only movie scenes that share at least two spoken lines with a book passage, so heavily rewritten scenes are missing. EmoLit's guesses.\n"
               f"Stories with fewer than {MIN_SCENES} matched scenes count only in the top row.")


if __name__ == "__main__":
    main()
