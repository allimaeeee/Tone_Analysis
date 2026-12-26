"""
Book scenes and book-to-film matching, following Pial et al. 2023, "Analyzing Film Adaptation through Narrative
Alignment" (arXiv 2311.04020). build_combined_dataset.py calls split_and_match().

Book scenes ("book units" in the paper)
  Weighted Overlap Cut (Pethe et al. 2020, arXiv 2011.04163): at every point of a book, count the words (lemmas) that
  sentences on the two sides share, weighting close sentences more. Low points are changes of subject. Breaks are only
  placed between paragraphs, and are chosen by how deep the low point is (ALPHA) and how even the units come out.
Matching
  SBERT (MS MARCO) compares every book paragraph with every script paragraph of the same story, and a Smith-Waterman
  local alignment (many-to-many, any order) picks the pairs. Each aligned script paragraph then votes for the book
  unit it aligned to, and a movie scene gets the unit with the most votes.

Where this differs from the papers
  * a book unit never crosses a chapter
  * the number of units is set from UNIT_PARAGRAPHS (the paper says units are usually 5 to 10 paragraphs)
  * lemmas and stopwords come from spaCy, not CoreNLP
  * a "script paragraph" is a run of rows with the same scene, type and speaker (the line layout is not kept)
"""
from collections import Counter

import numpy as np
import pandas as pd

WINDOW = 200            # sentences on each side that are compared (the best size in Pethe et al.)
ALPHA = 0.8             # weight of the depth of a low point against evenness (their best value)
UNIT_PARAGRAPHS = 7.5   # average paragraphs in a book unit
MODEL = "sentence-transformers/msmarco-distilbert-base-v3"
Z_THRESHOLD = 0.6       # a pair scores above 0 only if it is this many standard deviations above a random pair
GAP = -0.7
SEED = 42
LEAVE_OUT = "ocr_noise|ocr_garbled|camera|credits"


# ---------------------------------------------------------------- book units
def lemma_sets(sentences):
    import spacy
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    return [{t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop} for doc in nlp.pipe(sentences, batch_size=512)]


def densities(lemmas):
    """density[i]: how strongly the text holds together across the gap after sentence i."""
    n = len(lemmas)
    out = np.zeros(n)
    for d in range(1, min(WINDOW, n - 1) + 1):
        shared = np.array([len(a & b) for a, b in zip(lemmas, lemmas[d:])], float)
        t = np.arange(d)
        out[:n - 1] += np.convolve(shared, 1 / ((t + 1) * (d - t)))       # 1 / (distance to x * distance to y)
    return out


def pick_breaks(candidates, depth, start, end, wanted):
    """Choose `wanted` of the candidate breaks inside sentences [start, end) by dynamic programming."""
    wanted = min(wanted, len(candidates))
    if wanted == 0:
        return []
    ideal = (end - start) / (wanted + 1)
    at = np.array(candidates)
    off = lambda gap: (1 - ALPHA) * np.abs(gap - ideal) / ideal
    cost = off(at - start + 1) - ALPHA * depth
    back = []
    for _ in range(wanted - 1):
        step = cost[None, :] + off(at[:, None] - at[None, :])            # [this break, previous break]
        step[at[:, None] <= at[None, :]] = np.inf
        back.append(step.argmin(1))
        cost = step.min(1) - ALPHA * depth
    i = int(np.argmin(cost + off(end - 1 - at)))
    chosen = [i]
    for b in reversed(back):
        i = int(b[i])
        chosen.append(i)
    return sorted(int(at[i]) for i in chosen)


def book_units(books):
    """One unit number (from 1, over all books) for every book row."""
    from scipy.signal import find_peaks, peak_prominences
    unit = pd.Series(0, index=books.index)
    next_unit = 1
    for _, book in books.groupby("book_num"):
        dens = densities(lemma_sets(book["sentence"]))
        para = book["paragraph"].to_numpy()
        ends = np.flatnonzero(para[:-1] != para[1:])                     # last sentence of each paragraph
        low = -dens[ends]
        peaks = find_peaks(low)[0]
        depth = peak_prominences(low, peaks)[0]
        depth = (depth - depth.min()) / max(depth.max() - depth.min(), 1e-9)
        at = ends[peaks]
        chapter = book["chapter_num"].to_numpy()
        starts = np.r_[0, np.flatnonzero(chapter[:-1] != chapter[1:]) + 1, len(book)]
        labels = np.zeros(len(book), int)
        for a, b in zip(starts[:-1], starts[1:]):
            inside = (at >= a) & (at < b - 1)
            wanted = max(0, round(len(np.unique(para[a:b])) / UNIT_PARAGRAPHS) - 1)
            cuts = [a] + [c + 1 for c in pick_breaks(at[inside].tolist(), depth[inside], a, b, wanted)] + [b]
            for x, y in zip(cuts[:-1], cuts[1:]):
                labels[x:y] = next_unit
                next_unit += 1
        unit.loc[book.index] = labels
    return unit


# ---------------------------------------------------------------- alignment
def embed(texts):
    """Unit-length SBERT vectors (mean of the token vectors)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval().to(device)
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), np.float32)
    for i in range(0, len(texts), 64):
        rows = order[i:i + 64]
        batch = tokenizer([texts[j] for j in rows], truncation=True, max_length=512, padding=True,
                          return_tensors="pt").to(device)
        with torch.no_grad():
            hidden = model(**batch).last_hidden_state
        keep = batch["attention_mask"].unsqueeze(-1)
        vec = ((hidden * keep).sum(1) / keep.sum(1)).cpu().numpy()
        out[rows] = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    return out


def scores(book_vec, script_vec):
    """Paper eq. 2: z-score against random paragraph pairs, shifted by the threshold, squashed to -1..1."""
    rng = np.random.default_rng(SEED)
    random = (book_vec[rng.integers(len(book_vec), size=100_000)] * script_vec[rng.integers(len(script_vec), size=100_000)]).sum(1)
    z = (book_vec @ script_vec.T - random.mean()) / random.std()
    return 2 / (1 + np.exp(-(z - Z_THRESHOLD))) - 1


def align(score):
    """Paper eq. 1: Smith-Waterman where a gap step keeps a positive score (many-to-many). Returns {(i, j)} of the
    aligned pairs from all local alignments, best first, never using a cell twice."""
    m, n = score.shape
    H = np.zeros((m + 1, n + 1))
    move = np.zeros((m + 1, n + 1), np.int8)            # 0 stop, 1 diagonal, 2 up, 3 left
    above = [0.0] * (n + 1)
    for i, row in enumerate(score.tolist(), start=1):
        here, how = [0.0] * (n + 1), [0] * (n + 1)
        for j in range(1, n + 1):
            s = row[j - 1]
            gap = GAP + (s if s > 0 else 0.0)
            best, c = 0.0, 0
            for value, code in ((above[j - 1] + s, 1), (above[j] + gap, 2), (here[j - 1] + gap, 3)):
                if value > best:
                    best, c = value, code
            here[j], how[j] = best, c
        H[i], move[i], above = here, how, here
    used, pairs = np.zeros((m + 1, n + 1), bool), set()
    cells = np.flatnonzero(H.ravel() > 0)
    for cell in cells[np.argsort(-H.ravel()[cells], kind="stable")]:
        i, j = divmod(int(cell), n + 1)
        while move[i, j] and not used[i, j]:
            used[i, j] = True
            if score[i - 1, j - 1] > 0:
                pairs.add((i - 1, j - 1))
            i, j = i - (move[i, j] != 3), j - (move[i, j] != 2)
    return pairs


# ---------------------------------------------------------------- one row per scene
def all_scenes(df):
    """One row per book scene and movie scene, linked or not (cross_reference_id empty). Story by story, each book
    scene is followed by the movie scenes linked to it; unlinked movie scenes come at the end of their story."""
    d = df.assign(_row=np.arange(len(df)))
    out = d.groupby("scene_id", sort=False).agg(
        source=("source", "first"), book_num=("book_num", "first"), book_title=("book_title", "first"),
        chapter_num=("chapter_num", "first"), chapter_title=("chapter_title", "first"), first_uid=("uid", "first"),
        last_uid=("uid", "last"), sentences=("sentence", "size"), cross_reference_id=("cross_reference_id", "first"),
        scene_match_score=("scene_match_score", "first"), _row=("_row", "first")).reset_index()
    text = d.groupby("scene_id", sort=False)["sentence"].agg(" ".join)
    out["scene_text"] = out["scene_id"].map(text)
    movie = out["source"] == "movie"
    link = pd.to_numeric(out["cross_reference_id"].where(movie))        # a movie scene's book scene
    place = out["_row"].where(~movie)
    place = place.fillna(link.map(out.set_index("scene_id")["_row"])).fillna(np.inf)
    out = out.assign(_story=pd.to_numeric(out["book_num"]), _place=place, _movie=movie)
    out = out.sort_values(["_story", "_place", "_movie", "_row"])
    return out[["scene_id", "source", "book_num", "book_title", "chapter_num", "chapter_title", "first_uid",
                "last_uid", "sentences", "cross_reference_id", "scene_match_score", "scene_text"]]


def scene_matches(df, matches):
    """One row per movie scene with the columns of both linked scenes side by side (book_* empty if unlinked).
    dialogue_sentiment_score is the mean over the scene's dialogue rows, leaving out rows not fit for scoring."""
    scenes = all_scenes(df).set_index("scene_id")
    talk = df[(df["type"] == "dialogue") & ~df["flags"].fillna("").str.contains(LEAVE_OUT)]
    scenes["dialogue_sentiment_score"] = pd.to_numeric(talk["sentiment_score"]).groupby(talk["scene_id"]).mean().round(4)
    side = ["book_title", "chapter_num", "chapter_title", "first_uid", "last_uid", "sentences",
            "dialogue_sentiment_score", "scene_text"]
    movie = scenes[scenes["source"] == "movie"].sort_index()
    link = pd.to_numeric(movie["cross_reference_id"]).astype("Int64")
    book = scenes.reindex(link)[side].set_axis(movie.index)
    out = movie[["book_num"]].assign(movie_scene_id=movie.index, book_scene_id=link,
                                     scene_match_score=movie["scene_match_score"])
    out["script_paragraphs"] = matches.set_index("movie_scene_id")["script_paragraphs"].reindex(movie.index)
    out = out.join(movie[side].add_prefix("movie_"))
    book = book.rename(columns={"book_title": "title"}).add_prefix("book_")
    book["book_sentences"] = book["book_sentences"].astype("Int64")
    return out.join(book)


# ---------------------------------------------------------------- both
def split_and_match(df, report):
    """Fill scene_id, cross_reference_id and scene_match_score. Returns the frame and one row per movie scene."""
    books = df[df["source"] == "book"]
    unit = book_units(books)
    df["scene_id"] = unit.reindex(df.index)
    per_unit = books.groupby(unit)["paragraph"].nunique()
    report.append(f"\nbook units: {len(per_unit)}, paragraphs per unit median {per_unit.median():.0f} "
                  f"(10th to 90th percentile {per_unit.quantile(.1):.0f} to {per_unit.quantile(.9):.0f})")

    paras = books.assign(unit=unit).groupby(["book_num", "paragraph"], sort=True).agg(
        text=("sentence", " ".join), unit=("unit", "first"), chapter=("chapter_num", "first")).reset_index()
    movie = df[df["source"] == "movie"]
    films = {t: i for i, t in enumerate(movie["book_title"].drop_duplicates())}
    movie = movie.assign(_film=movie["book_title"].map(films)).sort_values(["_film", "sequence_num"], kind="stable")
    usable = movie[movie["type"].isin(["dialogue", "stage_direction"]) & ~movie["flags"].str.contains(LEAVE_OUT)]
    key = usable[["_film", "chapter_num", "type", "speaker"]].fillna("").astype(str)
    run = (key != key.shift()).any(axis=1).cumsum()
    script = usable.groupby(run).agg(book_num=("book_num", "first"), title=("book_title", "first"),
                                     scene=("chapter_num", "first"), text=("sentence", " ".join)).reset_index(drop=True)

    print(f"  aligning {len(paras):,} book paragraphs with {len(script):,} script paragraphs", flush=True)
    book_vec, script_vec = embed(paras["text"].tolist()), embed(script["text"].tolist())
    votes = {}                                         # (film title, scene) -> Counter of book units
    for num, part in script.groupby("book_num"):
        mine = np.flatnonzero(paras["book_num"] == num)
        score = scores(book_vec[mine], script_vec[part.index])
        best = {}                                      # script paragraph -> its best aligned book paragraph
        for i, j in align(score):
            if j not in best or score[i, j] > score[best[j], j]:
                best[j] = i
        for j, i in best.items():
            row = part.iloc[j]
            votes.setdefault((row["title"], row["scene"]), Counter())[int(paras.at[mine[i], "unit"])] += 1
        print(f"  story {int(num)} aligned", flush=True)

    chapter_of = paras.drop_duplicates("unit").set_index("unit")["chapter"]
    size = script.groupby(["title", "scene"]).size()
    scenes = movie.drop_duplicates(["book_title", "chapter_num"])
    next_id = int(unit.max()) + 1
    rows = []
    for _, sc in scenes.iterrows():
        k = (sc["book_title"], sc["chapter_num"])
        found = sorted(votes.get(k, {}).items(), key=lambda v: (-v[1], v[0]))
        book_scene, count = found[0] if found else (None, 0)
        rows.append({"book_num": sc["book_num"], "book_title": k[0], "movie_scene_num": k[1],
                     "movie_scene": sc["chapter_title"], "movie_scene_id": next_id, "book_scene_id": book_scene,
                     "score": round(count / size[k], 3) if count else None, "script_paragraphs": int(size.get(k, 0)),
                     "book_chapter": int(chapter_of[book_scene]) if found else None})
        next_id += 1
    matches = pd.DataFrame(rows).astype({"book_scene_id": "Int64", "book_chapter": "Int64"})

    key = matches.set_index(["book_title", "movie_scene_num"])
    is_movie = df["source"] == "movie"
    idx = pd.MultiIndex.from_arrays([df.loc[is_movie, "book_title"], df.loc[is_movie, "chapter_num"]])
    df.loc[is_movie, "scene_id"] = key["movie_scene_id"].reindex(idx).to_numpy()
    df["scene_id"] = df["scene_id"].astype("Int64")
    df["scene_match_score"] = np.nan
    df.loc[is_movie, "scene_match_score"] = key["score"].reindex(idx).to_numpy()
    back = matches.dropna(subset=["book_scene_id"]).groupby("book_scene_id")["movie_scene_id"].apply(
        lambda s: ";".join(map(str, s)))
    df["cross_reference_id"] = df["scene_id"].map(back).where(~is_movie)
    df.loc[is_movie, "cross_reference_id"] = key["book_scene_id"].astype("string").reindex(idx).to_numpy()

    summ = matches.groupby("book_title").agg(scenes=("movie_scene_id", "size"), matched=("book_scene_id", "count"),
                                              mean_score=("score", "mean"))
    report.append("\nmovie scenes matched to a book unit:\n" + summ.round(2).to_string())
    return df, matches
