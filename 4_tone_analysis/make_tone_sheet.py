"""
Makes the blank tone labelling sheet, following 1_preprocessing/goldlabel/tone_definition.md.

    python3 4_tone_analysis/make_tone_sheet.py

Writes to 1_preprocessing/goldlabel/:
    tone_labels_todo.csv     300 windows; fill in darkness, intensity and tone, then save as tone_labels_done.csv
    tone_labels_second.csv   40 of them, blank, for the second labeller
    tone_labels_key.csv      which scene and rows each window is (not for labellers)

A window is a scene. Movie scenes over 30 rows are cut into pieces of about 15, and windows under 5 rows are left
out. Scene headings and transitions do not count. Half the windows are from books and half from films, spread over
each book or film and its beginning, middle and end, with at most one piece per scene. Matched scenes are not shown. Split is filled in: 60% train, 20% validation, 20% test.
It will not overwrite an existing file.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from paths import GOLD_SHEETS, read_sentences     # importing paths lets the next line work
from emotion_common import split_rows

SEED, PER_SOURCE, SECOND = 42, 150, 40
MIN_ROWS, MAX_ROWS, PIECE = 5, 30, 15


def line(row):
    """One row as the labeller sees it. Speakers are shown for films only (book speakers are guesses)."""
    if row.source == "book":
        return row.sentence
    if row.type == "stage_direction":
        return f"[{row.sentence}]"
    if row.type == "parenthetical":
        return f"({row.sentence.strip('()')})"
    return f"{row.speaker}: {row.sentence}" if row.speaker else row.sentence


def windows(df):
    out = []
    for scene_id, scene in df.groupby("scene_id", sort=False):
        first = scene.iloc[0]
        pieces = [np.arange(len(scene))]
        if first.source == "movie" and len(scene) > MAX_ROWS:
            pieces = np.array_split(pieces[0], round(len(scene) / PIECE))
        for piece in pieces:
            part = scene.iloc[piece]
            if len(part) < MIN_ROWS or (part["flags"].str.contains("ocr|credits")).mean() > 0.3:
                continue
            unit = "Chapter" if first.source == "book" else "Scene"
            out.append({"source": first.source, "book_title": first.book_title, "scene_id": scene_id,
                        "first_uid": part.uid.iat[0], "last_uid": part.uid.iat[-1], "order": part.index[0],
                        "From": f"{first.source.title()}: {first.book_title.replace('Harry Potter and the ', '')}, "
                                f"{unit} {first.chapter_num}",
                        "PASSAGE TO LABEL": "\n".join(line(r) for r in part.itertuples())})
    w = pd.DataFrame(out).sort_values("order").reset_index(drop=True)
    w["Window before (context only)"] = w.groupby(["source", "book_title"])["PASSAGE TO LABEL"].shift().fillna("")
    w["position"] = w.groupby(["source", "book_title"])["order"].transform(
        lambda s: (np.arange(len(s)) * 3 // len(s)))
    return w


def sample(w):
    """PER_SOURCE windows, taking turns over the books or films and, within each, over its three thirds."""
    w = w.sample(frac=1, random_state=SEED).drop_duplicates("scene_id")
    w["turn"] = w.groupby(["book_title", "position"]).cumcount()
    w = w.sort_values(["turn", "position"], kind="stable")
    w["turn"] = w.groupby("book_title").cumcount()
    return w.sort_values("turn", kind="stable").head(PER_SOURCE)


def main():
    out = {name: GOLD_SHEETS / f"tone_labels_{name}.csv" for name in ("todo", "second", "key")}
    existing = [str(p) for p in out.values() if p.exists()]
    if existing:
        sys.exit(f"Not overwriting {existing}. Move them away first.")

    df = read_sentences()
    w = windows(df[~df["type"].isin(["scene_heading", "transition"])])
    sheet = pd.concat([sample(w[w["source"] == s]) for s in ("book", "movie")])

    sheet = sheet.sort_values(["source", "book_title", "position"], kind="stable").reset_index(drop=True)
    sheet["Split"] = split_rows(sheet, ["source", "book_title", "position"])
    sheet = sheet.sample(frac=1, random_state=SEED).reset_index(drop=True)
    sheet["#"] = range(1, len(sheet) + 1)
    sheet["darkness"] = sheet["intensity"] = sheet["tone"] = sheet["notes"] = ""

    columns = ["#", "From", "Window before (context only)", "PASSAGE TO LABEL",
               "darkness", "intensity", "tone", "notes", "Split"]
    GOLD_SHEETS.mkdir(parents=True, exist_ok=True)
    sheet[columns].to_csv(out["todo"], index=False, encoding="utf-8-sig")
    sheet[columns].sample(SECOND, random_state=SEED).sort_values("#").to_csv(
        out["second"], index=False, encoding="utf-8-sig")
    sheet[["#", "scene_id", "first_uid", "last_uid", "Split"]].to_csv(out["key"], index=False, encoding="utf-8-sig")
    print(sheet.groupby(["source", "Split"]).size().to_string())
    print("\nWrote", *out.values(), sep="\n  ")


if __name__ == "__main__":
    main()
