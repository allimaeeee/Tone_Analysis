"""
Make a sheet of 20 book/movie scene pairs to check by hand: is it the same scene, and is the movie darker or lighter?

    python3 1_preprocessing/make_scene_sheet.py

Scenes are picked at random from those that share at least MIN_SAME_LINES spoken lines with a book passage
(find_passages.py) and are short enough to read in a cell. So the sheet says how movies treat the scenes they kept, and
nothing about scenes that were cut or rewritten. An existing sheet is never overwritten.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from find_passages import find, usable
from paths import GOLD_LABELS, read_sentences

SEED, PAIRS, MIN_SAME_LINES = 42, 20, 2
MIN_LIKENESS = 0.1      # below this the shared lines are just common phrases
ROWS, DIALOGUE = (10, 30), 4
WIDTH, MAX_LINES, LINE_HEIGHT = 85, 29, 13.5       # so that the whole text fits in one cell
OUT = GOLD_LABELS / "scene_pairs_20.xlsx"

RULES = [
    "How to fill in this sheet",
    "1. On the Scenes tab, read the book passage and then the movie scene. They are cut out by a program, so one may start earlier or end later.",
    "2. Same scene?  yes = the same moment in the story, even if details changed.  partly = only some of it overlaps.  no = different moments.",
    "3. Movie is...  Compare the mood of the parts that overlap. darker = scarier, sadder, angrier or more tense than the book. lighter = funnier, warmer or calmer.",
    "4. about the same = you wouldn't call either one darker. can't tell = the text isn't enough to judge. If Same scene? is no, leave this empty.",
    "5. Judge only the text in the sheet, not how you remember the film (music, acting and lighting aren't in the script).",
    "6. Use Notes for anything odd, such as a cut-off passage or a wrong speaker.",
]


def book_text(rows):
    return " ".join(f"“{r.sentence}”" if r.type == "dialogue" else r.sentence for r in rows.itertuples())


def movie_text(rows):
    out, last = [], None
    for r in rows.itertuples():
        kind = (r.type == "dialogue", r.speaker)
        if kind == last:
            out[-1] += " " + r.sentence
        else:
            out.append(f"{(r.speaker or '(speaker unknown)').upper()}: {r.sentence}" if kind[0] else r.sentence)
        last = kind
    return "\n".join(out)


def lines(text):
    return sum(math.ceil(max(len(part), 1) / WIDTH) for part in text.split("\n"))


def main():
    if OUT.exists():
        sys.exit(f"{OUT} already exists and may hold your answers. Rename or move it first.")
    df = read_sentences()
    place = {u: i for i, u in enumerate(df["uid"])}
    found = find(df)
    found = found[found["rows"].between(*ROWS) & (found["dialogue"] >= DIALOGUE) & (found["same_lines"] >= MIN_SAME_LINES)
                  & (found["likeness"] >= MIN_LIKENESS)]
    movie = usable(df[(df["source"] == "movie") & ~df["type"].isin(["scene_heading", "transition"])])
    scenes = dict(list(movie.groupby(["book_title", "chapter"])))
    found["movie"] = [movie_text(scenes[t, s]) for t, s in zip(found["book_title"], found["scene"])]
    found["book"] = [book_text(df.iloc[place[a]:place[b] + 1]) for a, b in zip(found["first"], found["last"])]
    found = found[(found["movie"].map(lines) <= MAX_LINES) & (found["book"].map(lines) <= MAX_LINES)]
    # at most one movie scene per book passage, then take turns between the films until there are enough
    mixed = found.sample(frac=1, random_state=SEED).drop_duplicates(["book_num", "first"])
    mixed["turn"] = mixed.groupby("book_title").cumcount()
    chosen = mixed.sort_values("turn", kind="stable").head(PAIRS).sort_values(["book_num", "book_title", "first"])

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    edge = Side(style="thin", color="D0D0D0")
    top = Alignment(wrap_text=True, vertical="top")
    wb = Workbook()
    ws = wb.active
    ws.title = "Scenes"
    ws.append(["#", "Movie scene", "Book passage from", "BOOK", "MOVIE", "Same scene?", "Movie is...", "Notes"])
    for k, r in enumerate(chosen.itertuples(), 1):
        ws.append([k, f"{r.book_title.replace('Harry Potter and the ', '')}, {r.scene}\n{r.heading}",
                   r.book_chapter, r.book, r.movie])
    for row in ws.iter_rows():
        for c in row:
            c.font, c.alignment, c.border = font, top, Border(edge, edge, edge, edge)
            if c.row == 1:
                c.font, c.fill = bold, PatternFill("solid", fgColor="E7E6E6")
            elif c.column >= 6:
                c.fill = PatternFill("solid", fgColor="FFF9DB")
            if isinstance(c.value, str):
                c.data_type = "s"
    for k, r in enumerate(chosen.itertuples(), 2):
        ws.row_dimensions[k].height = min(409, LINE_HEIGHT * (max(lines(r.book), lines(r.movie)) + 1))
    for col, width in zip("ABCDEFGH", (5, 24, 14, 80, 80, 13, 16, 28)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"
    for col, options in (("F", "yes,partly,no"), ("G", "darker,lighter,about the same,can't tell")):
        menu = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True, showErrorMessage=True,
                              errorTitle="Not in the list", error="Pick one from the dropdown.")
        ws.add_data_validation(menu)
        menu.add(f"{col}2:{col}{len(chosen) + 1}")
    info = wb.create_sheet("How to fill in")
    for i, text in enumerate(RULES):
        info.append([text])
        info.cell(i + 1, 1).font, info.cell(i + 1, 1).alignment = (font if i else bold), top
    info.column_dimensions["A"].width = 110

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    # what the program thinks, kept apart so that it doesn't influence the answers
    key = chosen.drop(columns=["movie", "book", "turn"]).reset_index(drop=True)
    key.insert(0, "#", key.index + 1)
    key.to_csv(OUT.with_name("scene_pairs_20_key.csv"), index=False, encoding="utf-8-sig")
    print(f"saved {len(chosen)} pairs to {OUT} (picked from {len(mixed)})")


if __name__ == "__main__":
    main()
