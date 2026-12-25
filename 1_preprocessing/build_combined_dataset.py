"""
build_combined_dataset.py - stack the Harry Potter book sentences and movie sentences into one dataset, clean up
anomalies, give every row a unique ID, and link each movie scene to the book scene it comes from through a shared
scene_id.

    python3 1_preprocessing/build_combined_dataset.py

Reads   output/harrypotter_book_sentences.csv      (harrypotter_to_sentences.py)
        output/harrypotter_movie_sentences.csv     (harrypotter_scripts_to_sentences.py)
Writes  output/harrypotter_all_sentences.csv       (utf-8-sig so Excel shows curly quotes correctly)
        output/harrypotter_scene_matches.csv       one row per movie scene: which book scene it was matched to
        output/harrypotter_anomaly_report.txt      what was changed and why

IDs
  sentence_id   1..N, unique over the whole file (all book rows first, then all movie rows).
  uid           readable key: B<book>-<sequence_num> for books, M<film>-<sequence_num> for movies, plus ".2", ".3"
                for the extra pieces of a split sentence.
  sequence_num  position inside its own book / film, 1 = first sentence (unchanged by the clean-up; it is
                renumbered after rows are split or dropped, so it always runs 1..n without gaps).

scene_id (links books and movies)
  Every book scene (a chapter, or a subsection of it when the chapter has scene breaks) gets a scene_id.
  Every movie scene is compared with the book scenes of the same story and gets the scene_id of its best match.
  A movie scene with no believable match gets a scene_id of its own (scene_match = "unmatched"), so no row is empty.
  How a movie scene is matched:
    1. Words: TF-IDF vectors of the scene text (names, places and spells are what tie a movie scene to the book).
    2. Cosine similarity between every movie scene (plus half of each neighbouring scene, as context) and every
       book scene of that book.
    3. Order: the films follow the books in order, so the best path is picked with dynamic programming:
       movie scenes in order may only move forward (or stay) through the book's scenes. Scenes whose best
       similarity is below MIN_SCORE stay unmatched. The two Deathly Hallows films are one book, aligned in sequence.
  scene_match_score is the cosine similarity of the chosen pair (0-1). Many movie scenes can map to one book scene.

Anomalies handled (details in the report file)
  * very long cells: sentences over MAX_CHARS are cut at dashes, semicolons or commas into pieces (split_part = "1/3")
  * OCR junk in the movie scripts (rows with no real words) is dropped; weak ones are flagged
  * speaker names that are really sentence fragments (OCR) are set empty
  * stray scanning marks (| » = ~) are trimmed from movie lines and speaker names
  * a few spoken lines filed as stage directions are put right (MISFILED)
  * flags column: split_long, fragment, ocr_noise, speaker_suspect (can hold several, separated by ;), and for movies
    ocr_garbled (scanned script with misread words), camera (only a camera move), credits (the studio's end page)
"""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
BOOKS_CSV = OUT / "harrypotter_book_sentences.csv"
MOVIES_CSV = OUT / "harrypotter_movie_sentences.csv"

MAX_CHARS = 350       # longer cells are split
MIN_SCORE = 0.12      # cosine below this = no match
CONTEXT_WEIGHT = 0.5  # share of each neighbouring movie scene mixed into a scene before matching
SPLIT_AT = [r"\s—\s|—", r";\s", r":\s", r",\s", r"\s"]  # preferred cut points, strongest first

STOPWORDS = set("""a about above after again all also am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our
ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves said say says one back like get got go going know see well oh yes right come look think want
int ext day night continued cont""".split())

SCANNED = {"Harry Potter and the Sorcerer’s Stone", "Harry Potter and the Goblet of Fire",
           "Harry Potter and the Order of the Phoenix"}      # the scripts that were read with OCR
GARBLED_SHARE = 0.15  # flag a scanned line when this share of its words are not real words
DICTIONARY = Path("/usr/share/dict/words")  # comes with macOS; without it a few more lines get flagged
CAMERA_MAX_WORDS = 12
CAMERA = re.compile(r"(?<!BOX )\bCAMERA\b|\b(?:ANGLE|CLOSE ON|WIDER|CLOSER|POV|DISSOLVE|FADE|CRANE|TRACKING|CLOSEUP|"
                    r"PULL BACK|PUSH IN|MOMENTS LATER|MINUTES LATER|HELICOPTER SHOT)\b|^We (?:[A-Z]{3,})\b")
PERSON = re.compile(r"\b(?:he|she|they|his|her|their|him|them|face|faces|eyes)\b", re.I)

# spoken lines the script parser filed as stage directions: (film, line) -> speaker, checked by reading the scene
MISFILED = {
    ("Sorcerer’s Stone", "Seventeen Sickles an ounce for Dragon Liver, can you imagine?"): "Plump Woman",
    ("Sorcerer’s Stone", "They’re mad!"): "Plump Woman",
    ("Sorcerer’s Stone", "I prefer Sir Nicolas, if you don’t mind."): "Nearly Headless Nick",
    ("Sorcerer’s Stone", "I know what you're."): "Oliver Wood",
    ("Sorcerer’s Stone", "thinking, Harry."): "Oliver Wood",
    ("Sorcerer’s Stone", "I’m"): "Harry",
    ("Sorcerer’s Stone", "_...I have strength enough...for this."): "Voldemort",
    ("Sorcerer’s Stone", ": blood can sustain me, but it cannot"): "Voldemort",
    ("Sorcerer’s Stone", "ee since then I’m afraid I’ve lost my liking"): "Dumbledore",
    ("Prisoner of Azkaban", "I could've killed him."): "Harry",
    ("Prisoner of Azkaban", "There are stories about him and your mother, you know."): "Professor Lupin",
    ("Prisoner of Azkaban", "Some are even true."): "Professor Lupin",
    ("Prisoner of Azkaban", "But I think it's safe to say, in the end, you'll know them best by getting to know yourself."): "Professor Lupin",
}

COMBINED_COLUMNS = [
    "sentence_id", "uid", "source", "book_num", "book_title", "chapter", "chapter_num", "chapter_title",
    "subsection", "scene_id", "scene_match", "scene_match_score", "sequence_num", "sentence", "type", "speaker",
    "voice", "pdf_page", "split_part", "flags", "characters_involved", "primary_emotion", "secondary_emotions",
    "tone", "intensity", "method", "confidence_score", "cross_reference_id", "alignment",
]


# ---------------------------------------------------------------- anomalies
def split_long(text, limit=MAX_CHARS):
    """Cut a long sentence into pieces of at most `limit` characters, at the strongest punctuation near the middle."""
    if len(text) <= limit:
        return [text]
    parts_needed = -(-len(text) // limit)
    target = len(text) / parts_needed
    pieces, rest = [], text
    while len(rest) > limit:
        cut = None
        for pat in SPLIT_AT:
            # last match at or before `limit` and not too early (at least a third of the target)
            hits = [m for m in re.finditer(pat, rest[:limit]) if m.end() > target / 3]
            if hits:
                # prefer the cut closest to the target length
                m = min(hits, key=lambda m: abs(m.end() - target))
                cut = m.end()
                break
        if cut is None:
            cut = limit
        pieces.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        pieces.append(rest)
    return [p for p in pieces if p]


def letters(s):
    return sum(c.isalpha() for c in s)


def clean_rows(df, report):
    """Row level fixes. Returns the new frame and writes counts into `report`."""
    df = df.copy()
    df["flags"] = ""
    df["split_part"] = None
    n_start = len(df)

    # 1. OCR junk: nothing readable (movies only; books come from a text layer)
    movie = df["source"] == "movie"
    junk = movie & (df["type"] != "scene_heading") & (df["sentence"].map(letters) < 2) & ~df["sentence"].str.fullmatch(r"[A-Za-z]{1}[!?.]*")
    report.append(f"dropped {int(junk.sum())} movie rows with fewer than 2 letters (OCR junk such as 'S]', '(CS)', '~ - ~')")
    df = df[~junk]

    # 2. weak OCR rows are kept but flagged
    ratio = df["sentence"].map(lambda s: letters(s) / max(len(s), 1))
    weak = (df["source"] == "movie") & (ratio < 0.5) & (df["sentence"].map(letters) < 8) & (df["type"] != "scene_heading")
    df.loc[weak, "flags"] += "ocr_noise;"
    report.append(f"flagged {int(weak.sum())} movie rows as ocr_noise (mostly symbols, under 8 letters)")

    # 3. fragments: 1-3 letters (No, / Oh, / Ah!) are real speech cut off by the quote split, so they are kept
    frag = df["sentence"].map(letters) <= 3
    df.loc[frag, "flags"] += "fragment;"
    report.append(f"flagged {int(frag.sum())} rows as fragment (3 letters or fewer, e.g. 'No,'); they are real, kept")

    # 4. speakers that are sentence pieces
    spk = df["speaker"].fillna("").astype(str)
    bad = (spk != "") & ((spk.str.split().str.len() > 3) | spk.str.contains(r"[!?,]|^[a-z]", regex=True))
    df.loc[bad, "flags"] += "speaker_suspect;"
    report.append(f"set {int(bad.sum())} implausible speaker names to empty (more than 3 words or contains punctuation); "
                  f"examples: {spk[bad].drop_duplicates().head(5).tolist()}")
    df.loc[bad, "speaker"] = None

    # 5. split very long cells
    rows, n_split_rows, n_new = [], 0, 0
    for rec in df.to_dict("records"):
        if len(rec["sentence"]) > MAX_CHARS:
            pieces = split_long(rec["sentence"])
            n_split_rows += 1
            n_new += len(pieces) - 1
            for i, piece in enumerate(pieces, start=1):
                r = dict(rec)
                r["sentence"], r["split_part"] = piece, f"{i}/{len(pieces)}"
                r["flags"] = rec["flags"] + "split_long;"
                rows.append(r)
        else:
            rows.append(rec)
    df = pd.DataFrame(rows)
    report.append(f"split {n_split_rows} sentences longer than {MAX_CHARS} characters into {n_split_rows + n_new} pieces "
                  f"(longest piece now {df['sentence'].str.len().max()} characters)")
    df["flags"] = df["flags"].str.rstrip(";")
    df = clean_movie_rows(df, report)
    report.append(f"rows: {n_start} -> {len(df)}")
    return df.reset_index(drop=True)


def words(text):
    return [w.lower().replace("’", "'") for w in re.findall(r"[A-Za-z]+(?:['’][a-z]+)?", text) if len(w) > 1]


def clean_speaker(name):
    """'‘Harry' -> 'Harry', 'Firenze |' -> 'Firenze'. None if no real word is left."""
    name = re.sub(r"[^\w\s.'’&/#()-]|_|\b\d+\b", " ", name)
    name = re.sub(r"(?<!\w)['’.&/-]+|['’&/-]+(?!\w)", lambda m: m.group() if m.group() in "&/" else " ", name)
    name = " ".join(name.split()).strip(" &/-")
    return name if re.search(r"[A-Za-z]{2}", name) else None


def clean_movie_rows(df, report):
    """Movie lines only: trim scanning marks, fix misfiled speech, and flag lines not to score. No row is dropped."""
    movie, scanned = df["source"] == "movie", df["book_title"].isin(SCANNED)

    n = 0
    for (film, line), speaker in MISFILED.items():
        hit = movie & (df["book_title"] == f"Harry Potter and the {film}") & (df["sentence"] == line) & (df["type"] == "stage_direction")
        df.loc[hit, ["type", "speaker"]] = ["dialogue", speaker]
        n += int(hit.sum())
    report.append(f"moved {n} spoken lines from stage direction to dialogue")

    trimmed = df["sentence"].str.replace(r"^[\s|»«=~_:;©°•]+|[\s|»«=~_]+$", "", regex=True)
    change = movie & (trimmed != df["sentence"]) & (trimmed.map(letters) > 0)
    df.loc[change, "sentence"] = trimmed[change]
    report.append(f"trimmed stray marks from {int(change.sum())} movie lines")

    spk = df["speaker"].fillna("").astype(str)
    odd = movie & scanned & spk.str.contains(r"[^\w\s.'’&/#()-]|_|^\W|\W$", regex=True)
    new = spk[odd].map(clean_speaker)
    change = new[new.fillna("") != spk[odd]]
    df.loc[change.index, "speaker"] = change
    report.append(f"cleaned {len(change)} speaker names, e.g. '‘Harry' -> 'Harry'")

    # real words: in a book, a clean script, the computer's dictionary, or 3+ times in the scanned scripts (names, spells)
    known = {w for s in df.loc[~(movie & scanned), "sentence"] for w in words(s)}
    known |= {w for w, c in Counter(w for s in df.loc[movie & scanned, "sentence"] for w in words(s)).items() if c >= 3 and len(w) > 3}
    if DICTIONARY.exists():
        known |= {w.lower() for w in DICTIONARY.read_text().split()}
    def real(w):
        w = w.split("'")[0]
        return any(x in known for x in (w, *(re.sub(end + "$", new, w) for end, new in
                   (("s", ""), ("es", ""), ("d", ""), ("ed", ""), ("ing", ""), ("ing", "e"), ("ly", ""), ("er", "")))))
    def share(text):
        w = words(text)
        return sum(not real(x) for x in w) / len(w) if w else 0
    text_rows = movie & (df["type"] != "scene_heading")
    garbled = text_rows & scanned & (df["sentence"].map(share) >= GARBLED_SHARE)

    names = {n.lower() for s in df.loc[movie, "speaker"].dropna() for n in re.findall(r"[A-Z][a-z]{2,}", s)}
    def only_camera(text):
        return (bool(CAMERA.search(text)) and len(text.split()) <= CAMERA_MAX_WORDS
                and not PERSON.search(text) and not names.intersection(words(text)))
    camera = movie & (df["type"] == "stage_direction") & df["sentence"].map(only_camera)
    credits = movie & (df["speaker"] == "The End")
    for flag, rows, what in (("ocr_garbled", garbled, "misread words"), ("camera", camera, "only a camera move"),
                             ("credits", credits, "end page")):
        df.loc[rows, "flags"] = (df.loc[rows, "flags"] + ";" + flag).str.lstrip(";")
        report.append(f"flagged {int(rows.sum())} movie rows as {flag} ({what}); kept, but leave them out of scoring")
    return df


# ---------------------------------------------------------------- scene matching
def tokens(text):
    return [w for w in re.findall(r"[a-z][a-z’']{2,}", text.lower().replace("’", "'")) if w not in STOPWORDS]


def tfidf(docs):
    """docs: list of token lists -> L2-normalised TF-IDF matrix (docs x vocab)."""
    vocab = {}
    for d in docs:
        for w in d:
            vocab.setdefault(w, len(vocab))
    tf = np.zeros((len(docs), len(vocab)), dtype=np.float32)
    for i, d in enumerate(docs):
        for w, c in Counter(d).items():
            tf[i, vocab[w]] = 1 + np.log(c)
    df_ = (tf > 0).sum(axis=0)
    idf = np.log((1 + len(docs)) / (1 + df_)) + 1
    m = tf * idf
    norm = np.linalg.norm(m, axis=1, keepdims=True)
    norm[norm == 0] = 1
    return m / norm


def align(sim, min_score=MIN_SCORE):
    """sim[i, j]: movie scene i vs book scene j. Best order-preserving matching (j never goes back).
    Returns list with the matched j (or -1) for each i."""
    n, k = sim.shape
    gain = sim - min_score
    G = np.zeros((n + 1, k + 1))           # G[i][j]: best total for scenes < i using book scenes < j
    choice = np.zeros((n + 1, k + 1), dtype=np.int8)  # 0 = skip scene, 1 = match scene i-1 to j-1, 2 = skip book scene
    for i in range(1, n + 1):
        for j in range(1, k + 1):
            best, c = G[i - 1][j], 0                       # scene i-1 unmatched
            if G[i][j - 1] > best:
                best, c = G[i][j - 1], 2                   # book scene j-1 unused
            # matching scene i-1 to book scene j-1: later scenes may still use j-1 again (many-to-one)
            m = G[i - 1][j] + gain[i - 1, j - 1]
            if gain[i - 1, j - 1] > 0 and m > best:
                best, c = m, 1
            G[i][j], choice[i][j] = best, c
    out = [-1] * n
    i, j = n, k
    while i > 0 and j > 0:
        c = choice[i][j]
        if c == 1:
            out[i - 1] = j - 1
            i -= 1                      # stay on the same book scene: the next movie scene may match it too
        elif c == 2:
            j -= 1
        else:
            i -= 1
    return out


def assign_scene_ids(df, report):
    """Fill scene_id / scene_match / scene_match_score for books and movies."""
    # book scenes
    books = df[df["source"] == "book"]
    unit_keys = books[["book_num", "chapter_num", "subsection"]].drop_duplicates().sort_values(
        ["book_num", "chapter_num", "subsection"]).reset_index(drop=True)
    unit_keys["scene_id"] = np.arange(1, len(unit_keys) + 1)
    df = df.merge(unit_keys, on=["book_num", "chapter_num", "subsection"], how="left")
    df["scene_match"] = np.where(df["source"] == "book", "book scene", None)
    df["scene_match_score"] = np.nan
    next_id = int(unit_keys["scene_id"].max()) + 1

    unit_text = books.groupby(["book_num", "chapter_num", "subsection"])["sentence"].apply(" ".join).reset_index()
    unit_text = unit_text.merge(unit_keys, on=["book_num", "chapter_num", "subsection"])

    movies = df[df["source"] == "movie"]
    film_order = {t: i for i, t in enumerate(movies["book_title"].drop_duplicates())}
    match_rows = []
    for book_num, mv in movies.groupby("book_num"):
        units = unit_text[unit_text["book_num"] == book_num].sort_values("scene_id").reset_index(drop=True)
        scenes = (mv.assign(_film=mv["book_title"].map(film_order))
                  .groupby(["_film", "book_title", "chapter_num", "chapter_title"], dropna=False)["sentence"]
                  .apply(" ".join).reset_index().sort_values(["_film", "chapter_num"]).reset_index(drop=True))
        mat = tfidf([tokens(t) for t in units["sentence"]] + [tokens(t) for t in scenes["sentence"]])
        movie_vec = mat[len(units):]
        # a short scene says little on its own: borrow half of each neighbouring scene (same film) as context
        ctx = movie_vec.copy()
        same_film = scenes["_film"].to_numpy()
        for i in range(len(scenes)):
            for nb in (i - 1, i + 1):
                if 0 <= nb < len(scenes) and same_film[nb] == same_film[i]:
                    ctx[i] += CONTEXT_WEIGHT * movie_vec[nb]
        norm = np.linalg.norm(ctx, axis=1, keepdims=True)
        norm[norm == 0] = 1
        sim = (ctx / norm) @ mat[:len(units)].T
        best = align(sim)
        for (idx, sc), j in zip(scenes.iterrows(), best):
            if j >= 0:
                sid, status, score = int(units.loc[j, "scene_id"]), "matched", float(sim[idx, j])
                label = f"Chapter {int(units.loc[j, 'chapter_num'])}.{int(units.loc[j, 'subsection'])}"
            else:
                sid, status, score = next_id, "unmatched", float(sim[idx].max())
                next_id += 1
                label = ""
            match_rows.append({"book_num": book_num, "book_title": sc["book_title"], "movie_scene_num": sc["chapter_num"],
                               "movie_scene": sc["chapter_title"], "scene_id": sid, "scene_match": status,
                               "score": round(score, 3), "book_chapter_subsection": label,
                               "scene_text": sc["sentence"][:80]})
    matches = pd.DataFrame(match_rows)
    key = matches.set_index(["book_title", "movie_scene_num"])
    is_movie = df["source"] == "movie"
    idx = pd.MultiIndex.from_arrays([df.loc[is_movie, "book_title"], df.loc[is_movie, "chapter_num"]])
    df.loc[is_movie, "scene_id"] = key["scene_id"].reindex(idx).to_numpy()
    df.loc[is_movie, "scene_match"] = key["scene_match"].reindex(idx).to_numpy()
    df.loc[is_movie, "scene_match_score"] = key["score"].reindex(idx).to_numpy()
    df["scene_id"] = df["scene_id"].astype("Int64")

    summ = matches.groupby("book_title").agg(scenes=("scene_id", "size"),
                                              matched=("scene_match", lambda s: (s == "matched").sum()),
                                              mean_score=("score", "mean"))
    report.append("\nmovie scenes matched to a book scene:\n" + summ.round(2).to_string())
    return df, matches


# ---------------------------------------------------------------- build
def main():
    for p in (BOOKS_CSV, MOVIES_CSV):
        if not p.exists():
            sys.exit(f"{p} not found. Run harrypotter_to_sentences.py and harrypotter_scripts_to_sentences.py first.")
    books = pd.read_csv(BOOKS_CSV, keep_default_na=False, dtype=str)
    movies = pd.read_csv(MOVIES_CSV, keep_default_na=False, dtype=str)
    report = [f"books: {len(books)} rows, movies: {len(movies)} rows"]

    df = pd.concat([books, movies], ignore_index=True)
    for col in ("book_num", "chapter_num", "subsection", "pdf_page", "sequence_num"):
        df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="coerce")
    df = df.replace({"": None})
    df = clean_rows(df, report)

    # sequence numbers restart per book / film and have no gaps after the clean-up
    df["_order"] = np.arange(len(df))
    df = df.sort_values(["source", "book_num", "book_title", "_order"], ascending=[False, True, True, True])
    df["sequence_num"] = df.groupby(["source", "book_title"]).cumcount() + 1
    df = df.sort_values("_order").drop(columns="_order")

    df["subsection"] = df["subsection"].where(df["source"] == "book")
    df, matches = assign_scene_ids(df, report)

    df["sentence_id"] = np.arange(1, len(df) + 1)
    prefix = np.where(df["source"] == "book", "B", "M")
    unit = np.where(df["source"] == "book", df["book_num"].astype(int).astype(str),
                    df["book_title"].map({t: str(i + 1) for i, t in enumerate(df.loc[df["source"] == "movie", "book_title"].drop_duplicates())}))
    part = df["split_part"].fillna("").map(lambda s: "" if not s or s.startswith("1/") else "." + s.split("/")[0])
    df["uid"] = pd.Series(prefix, index=df.index) + pd.Series(unit, index=df.index) + "-" + df["sequence_num"].astype(str).str.zfill(6) + part
    for col in COMBINED_COLUMNS:
        if col not in df:
            df[col] = None
    df = df[COMBINED_COLUMNS]
    assert df["sentence_id"].is_unique and df["uid"].is_unique, "ids must be unique"

    df.to_csv(OUT / "harrypotter_all_sentences.csv", index=False, encoding="utf-8-sig")
    matches.to_csv(OUT / "harrypotter_scene_matches.csv", index=False, encoding="utf-8-sig")
    report.append(f"\nwrote {len(df):,} rows, {df['scene_id'].nunique():,} distinct scene_ids "
                  f"({int(df.groupby('scene_id')['source'].nunique().eq(2).sum())} shared by a book and a movie scene)")
    report.append("\nflags: " + str(Counter(f for fl in df["flags"].fillna("") for f in fl.split(";") if f)))
    text = "\n".join(report)
    (OUT / "harrypotter_anomaly_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
