"""
Find the book passage each movie scene comes from. (The scene_id only links a movie scene to a whole chapter.)

A passage is WINDOW book sentences in a row. It scores high when it shares unusual words with the movie scene (TF-IDF)
and when lines the characters say in the movie also appear in it. The whole book is searched, not only the linked
chapter, so the two methods can be compared.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

from collections import Counter

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags

from build_combined_dataset import tokens
from paths import read_sentences, spoken_text

WINDOW, STEP = 24, 4
SAME_LINE = 0.55        # how alike a movie line and a book sentence must be to count as the same line (0 to 1)
MIN_LINE_WORDS = 3      # distinctive words a movie line needs before we look for it
LEAVE_OUT = "ocr_noise|ocr_garbled|camera|credits"


def usable(df):
    return df[~df["flags"].str.contains(LEAVE_OUT)]


def tfidf(docs):
    """Same as the one in build_combined_dataset.py, but sparse: a whole book has too many sentences for a full table."""
    vocab, rows, cols, vals = {}, [], [], []
    for i, d in enumerate(docs):
        for w, c in Counter(d).items():
            rows.append(i)
            cols.append(vocab.setdefault(w, len(vocab)))
            vals.append(1 + np.log(c))
    m = csr_matrix((vals, (rows, cols)), shape=(len(docs), len(vocab)))
    m = m @ diags(np.log((1 + len(docs)) / (1 + np.bincount(cols, minlength=len(vocab)))) + 1)
    norm = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    return (diags(1 / np.where(norm == 0, 1, norm)) @ m).tocsr()


def find(df):
    """One row per movie scene, with its best passage."""
    out = []
    for book_num, part in df.groupby("book_num"):
        book = part[part["source"] == "book"].reset_index(drop=True)
        movie = usable(part[part["source"] == "movie"])
        scenes = [(k, g) for k, g in movie.groupby(["book_title", "chapter_num"], sort=False)]
        starts = [i for _, g in book.groupby("chapter_num", sort=False)
                  for i in range(g.index[0], max(g.index[0] + 1, g.index[-1] - WINDOW + 2), STEP)]
        ends = [min(s + WINDOW, len(book)) for s in starts]
        words = [tokens(s) for s in book["sentence"]]
        m = tfidf([sum(words[a:b], []) for a, b in zip(starts, ends)] + [tokens(" ".join(g["sentence"])) for _, g in scenes])
        likeness = (m[len(starts):] @ m[:len(starts)].T).toarray()

        lines = [(i, tokens(s)) for i, (_, g) in enumerate(scenes) for s in g.loc[g["type"] == "dialogue", "sentence"]]
        lines = [(i, w) for i, w in lines if len(set(w)) >= MIN_LINE_WORDS]
        spoken = [tokens(spoken_text(s)) for s in book["sentence"]]      # without the dialogue tags
        lm = tfidf(spoken + [w for _, w in lines])
        same = np.zeros((len(scenes), len(starts)))
        sims = (lm[len(words):] @ lm[:len(words)].T).tocsr()
        for k, (i, _) in enumerate(lines):
            row = sims[k]
            hits = row.indices[row.data >= SAME_LINE]
            if len(hits):
                same[i] += [any(a <= h < b for h in hits) for a, b in zip(starts, ends)]
        total = likeness + 0.1 * np.minimum(same, 5)
        for i, ((title, chapter), g) in enumerate(scenes):
            j = int(total[i].argmax())
            passage = book.iloc[starts[j]:ends[j]]
            passage = passage[passage["chapter_num"] == passage["chapter_num"].iloc[0]]
            out.append({"book_num": book_num, "book_title": title, "scene": f"Scene {chapter}", "heading": g["chapter_title"].iloc[0],
                        "rows": len(g), "dialogue": int((g["type"] == "dialogue").sum()), "linked": g["cross_reference_id"].iloc[0] != "",
                        "likeness": round(float(likeness[i, j]), 2), "same_lines": int(same[i, j]),
                        "book_chapter": f"Chapter {passage['chapter_num'].iloc[0]}", "first": passage["uid"].iloc[0], "last": passage["uid"].iloc[-1],
                        "in_linked_chapter": passage["chapter_num"].iloc[0] in set(book.loc[book["scene_id"] == g["cross_reference_id"].iloc[0], "chapter_num"])})
    return pd.DataFrame(out)


if __name__ == "__main__":
    found = find(read_sentences())
    print(found.to_string())
