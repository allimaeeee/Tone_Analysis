"""
Is a movie scene more positive or more negative than the book scene it is matched with? (sentiment, spoken lines only)

    python3 5_output_analysis_and_visuals/compare_scene_sentiment.py            # under a minute, no model needed
    python3 5_output_analysis_and_visuals/compare_scene_sentiment.py --emolit   # the same with EmoLit's scores
                                                                                # (run compare_books_movies.py first)

--emolit scores a line as joy minus its strongest dark feeling, so above 0 is lighter, as above 0 is positive for sentiment.

Uses the matches in 1_preprocessing/output/harrypotter_scene_matches.csv and the sentence scores already in the combined
dataset (SST-2, a movie-review model, from -1 negative to 1 positive). Nearly every movie scene gets a link, even a weak
one, so only scenes with MIN_ALIGNED aligned script paragraphs and MIN_LINES spoken lines on both sides are compared.

Line length changes the scores and movie lines are shorter, so every line is scored against others of its length. Ranges
come from redrawing whole book chapters. The link between book and movie scenes is tested against shuffled pairs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from compare_books_movies import BINS, chart, load
from paths import CHARTS, COMPATIBILITY, GOLD_LABELS, SCENE_MATCHES, STORIES, read_sentences, spoken_text

MIN_ALIGNED, MIN_LINES, MIN_SCENES = 3, 4, 8
DRAWS, SEED = 5000, 42


def spoken_lines(emolit=False):
    if emolit:
        df = load()
        df["raw"] = -df["darkness"]
    else:
        df = read_sentences()
        df = df[(df["type"] == "dialogue") & ~df["flags"].str.contains("ocr_garbled|camera|credits")].copy()
        df["raw"] = pd.to_numeric(df["sentiment_score"])
    words = df["sentence"].map(spoken_text).str.split().str.len().clip(lower=1)
    df["bin"] = pd.cut(words, BINS, labels=False)
    # the effect of length, averaged over book and movie so that neither side sets it
    effect = df.groupby(["source", "bin"])["raw"].mean().unstack("source")
    effect = effect.sub(effect.mean()).mean(axis=1)
    df["adjusted"] = df["raw"] - df["bin"].map(effect)
    return df


def scene_table(lines):
    links = pd.read_csv(SCENE_MATCHES, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    links["aligned"] = (pd.to_numeric(links["scene_match_score"]) * pd.to_numeric(links["script_paragraphs"])).round()
    for side in ("movie", "book"):
        g = lines[lines["source"] == side].groupby("scene_id")
        links[f"{side}_lines"] = links[f"{side}_scene_id"].map(g.size()).fillna(0).astype(int)
        for c in ("raw", "adjusted"):
            links[f"{side}_{c}"] = links[f"{side}_scene_id"].map(g[c].mean())
    links["chapter"] = links["book_num"] + "-" + links["book_chapter_num"]
    return links


def gap(t, c, level=95.0):
    """Average movie minus book, with a range from redrawing whole book chapters."""
    d = t[f"movie_{c}"] - t[f"book_{c}"]
    g = d.groupby(t["chapter"]).agg(["sum", "size"]).to_numpy(float)
    use = np.random.default_rng(SEED).multinomial(len(g), np.full(len(g), 1 / len(g)), DRAWS)
    draws = (use @ g[:, 0]) / (use @ g[:, 1])
    low, high = np.percentile(draws, [(100 - level) / 2, (100 + level) / 2])
    return dict(book=t[f"book_{c}"].mean(), movie=t[f"movie_{c}"].mean(), change=d.mean(), low=low, high=high)


def likeness(t, c="adjusted"):
    """Rank correlation of book and movie scenes, and how often shuffling the pairs within a story gives as much."""
    ranks = lambda x: x.groupby(t["book_num"]).transform(lambda v: v.rank() - v.rank().mean()).to_numpy()
    b, m = ranks(t[f"book_{c}"]), ranks(t[f"movie_{c}"])
    rng, groups = np.random.default_rng(SEED), [np.flatnonzero(t["book_num"] == n) for n in t["book_num"].unique()]
    size = np.sqrt((b @ b) * (m @ m))
    luck = np.zeros(DRAWS)
    for i in range(DRAWS):
        s = b.copy()
        for g in groups:
            s[g] = b[rng.permutation(g)]
        luck[i] = s @ m / size
    real = b @ m / size
    return real, (1 + (luck >= real).sum()) / (1 + DRAWS)


def hand_check(lines, links):
    read = lambda f: pd.read_csv(GOLD_LABELS / f, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key, done = read("scene_pairs_20_key.csv"), read("scene_pairs_20_done.csv").set_index("#")
    rows = []
    for k in key.itertuples():
        k = k._asdict()
        b = lines[(lines["source"] == "book") & lines["uid"].between(k["first"], k["last"])]
        n = k["scene"].removeprefix("Scene ")
        m = lines[(lines["source"] == "movie") & (lines["book_title"] == k["book_title"]) & (lines["chapter_num"] == n)]
        assert len(b) and len(m), k
        link = links[(links["movie_book_title"] == k["book_title"]) & (links["movie_chapter_num"] == n)].iloc[0]
        rows.append(dict(same=done.loc[k["_1"], "Same scene?"], hand=done.loc[k["_1"], "Movie is..."],
                         change=m["adjusted"].mean() - b["adjusted"].mean(), aligned=link["aligned"],
                         link_right=link["book_first_uid"] <= k["last"] and link["book_last_uid"] >= k["first"]))
    t = pd.DataFrame(rows)
    s = t[t["hand"].isin(["darker", "lighter"])]
    ok = np.where(s["change"] > 0, "lighter", "darker") == s["hand"]
    print(f"\nHand-checked pairs: the model agrees on {ok.sum()} of {len(s)} (always 'lighter': {(s['hand'] == 'lighter').sum()});"
          f" darker {ok[s['hand'] == 'darker'].sum()}/{(s['hand'] == 'darker').sum()}")
    yes = t[t["same"] == "yes"]
    strong = yes[yes["aligned"] >= MIN_ALIGNED]
    print(f"Pairs marked as the same scene: the new link points to that passage for {yes['link_right'].sum()} of {len(yes)},"
          f" and for {strong['link_right'].sum()} of the {len(strong)} that pass the match rule")


def main():
    emolit = "--emolit" in sys.argv[1:]
    name, up, down = ("scene_emolit", "lighter", "darker") if emolit else ("scene_sentiment", "more positive", "more negative")
    lines = spoken_lines(emolit)
    links = scene_table(lines)
    talk = links[(links["movie_lines"] >= MIN_LINES) & (links["book_lines"] >= MIN_LINES)]
    use = talk[talk["aligned"] >= MIN_ALIGNED]
    print(f"{len(links):,} movie scenes, {len(talk)} with {MIN_LINES}+ spoken lines on both sides, {len(use)} of them with a solid match"
          f" ({use['book_scene_id'].nunique()} different book scenes)")

    print(f"\nMovie minus book (above 0 = movie {up})")
    for kind, t in (("solid matches", use), ("any match", talk)):
        for c in ("adjusted", "raw"):
            r = gap(t, c)
            print(f"  {kind:<14} {c:<9} book {r['book']:+.3f}  movie {r['movie']:+.3f}  change {r['change']:+.3f} ({r['low']:+.3f} to {r['high']:+.3f})")
        real, p = likeness(t)
        print(f"  {kind:<14} book scene against movie scene: rank correlation {real:.2f} (as high by luck: {p:.1%})")
    d = use["movie_adjusted"] - use["book_adjusted"]
    print(f"  solid matches: movie {up} in {(d > 0).sum()}, {down} in {(d < 0).sum()}")

    rows = [dict(story="All stories", scenes=len(use)) | gap(use, "adjusted")]
    enough = [(n, s) for n, s in STORIES.items() if (use["book_num"] == str(n)).sum() >= MIN_SCENES]
    for n, story in enough:
        t = use[use["book_num"] == str(n)]
        rows.append(dict(story=story, scenes=len(t)) | gap(t, "adjusted", 100 - 5 / len(enough)))
    res = pd.DataFrame(rows)
    print("\n" + res.round(3).to_string(index=False))
    print("Too few scenes to show alone:", [f"{s} ({(use['book_num'] == str(n)).sum()})" for n, s in STORIES.items() if (n, s) not in enough])
    hand_check(lines, links)

    out = use.assign(change=d).sort_values("change")
    columns = ["book_num", "movie_book_title", "movie_chapter_num", "movie_chapter_title", "book_chapter_num", "aligned", "book_lines",
               "movie_lines", "book_adjusted", "movie_adjusted", "change", "book_scene_text", "movie_scene_text"]
    COMPATIBILITY.mkdir(parents=True, exist_ok=True)
    out[columns].round(3).to_csv(COMPATIBILITY / f"{name}.csv", index=False, encoding="utf-8-sig")
    res.round(4).to_csv(COMPATIBILITY / f"{name}_by_story.csv", index=False, encoding="utf-8-sig")
    chart(res.assign(story=res["story"] + " (" + res["scenes"].astype(str) + " scenes)"), CHARTS / f"{name}.png",
          title=f"Harry Potter: are matched movie scenes {'lighter or darker' if emolit else 'more positive or negative'} than the book's?",
          left=f"Average {'mood' if emolit else 'sentiment'} of the spoken lines", ends=f"← {down}        {up} →", digits=2, height=6,
          note=("EmoLit's guesses (joy minus the strongest dark feeling)." if emolit else
                "Guesses from a sentiment model trained on movie reviews, unreliable on Harry Potter.")
               + " Spoken lines only, adjusted for line length.\n"
               + f"Movie scenes with at least {MIN_ALIGNED} matching script paragraphs. Deathly Hallows is both films together.")


if __name__ == "__main__":
    main()
