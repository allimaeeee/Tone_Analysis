"""
Make a blind sheet to check by hand: for 40 movie scenes, which links to the right book passage, the old chapter-based
matcher or the new one (scene_split.py)?

    python3 1_preprocessing/make_link_sheet.py --old OLD_all_sentences.csv    # make the sheet (never overwrites one)
    python3 1_preprocessing/make_link_sheet.py --score                        # after filling it in

--old is a combined dataset built with the old matcher (chapter-sized scene_id, cross_reference_id).

Both methods are shown the same way, so they can't be told apart: from the book text each one linked, the run of whole
paragraphs (at most MAX_PARAGRAPHS, and short enough for one cell) that SBERT finds most like the movie scene. Which
method is passage A is random and kept in the key file. Scenes are drawn at random, the same number from each film,
from those that BOTH methods linked. So the sheet says nothing about scenes that only the new method links.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd

from find_passages import usable
from make_scene_sheet import LINE_HEIGHT, lines, movie_text
from paths import BOOK_SENTENCES, GOLD_LABELS, read_sentences
from scene_split import embed

SEED, PER_FILM = 42, 5
ROWS = (5, 30)                      # rows in a movie scene: enough to judge, short enough for one cell
MAX_LINES, MAX_PARAGRAPHS = 29, 8
OUT = GOLD_LABELS / "scene_links_40.xlsx"
KEY = GOLD_LABELS / "scene_links_40_key.csv"
ANSWERS = ["yes", "partly", "no"]

RULES = [
    "How to fill in this sheet",
    "1. On the Scenes tab, read the movie scene, then book passage A and book passage B.",
    "2. A matches? / B matches?  yes = the passage shows the same moment in the story, even if details changed.  "
    "partly = only some of it overlaps.  no = a different moment.",
    "3. Better  A or B = that one is closer to the movie scene.  same = equally good.  neither = both are wrong.",
    "4. In the book?  If you know the scene has no counterpart in the book at all, pick no. Otherwise leave it empty.",
    "5. Passages are excerpts cut by a program, so one may start late or end early. Judge the moment, not the cut.",
]


def paragraphs(book):
    """Paragraph number (within its story) of every book row, taken from the stage 1 table (same rows, same order,
    except that long sentences were split into pieces)."""
    own = read_sentences(BOOK_SENTENCES)
    whole = book["split_part"].eq("") | book["split_part"].str.startswith("1/")
    assert whole.sum() == len(own), "the combined dataset is out of date: rebuild it"
    found = pd.Series(np.nan, index=book.index)
    found[whole] = own["paragraph"].astype(int).to_numpy()
    return found.ffill().astype(int)


def windows(part):
    """Every longest run of paragraphs that fits: [(first uid, last uid, text)]."""
    paras = [(g["uid"].iloc[0], g["uid"].iloc[-1], " ".join(g["sentence"])) for _, g in part.groupby("para", sort=False)]
    out, reached = [], 0
    for i in range(len(paras)):
        j = i + 1
        while j < len(paras) and j - i < MAX_PARAGRAPHS and lines("\n".join(p[2] for p in paras[i:j + 1])) <= MAX_LINES:
            j += 1
        if j > reached:                       # skip runs that sit inside the one before
            out.append((paras[i][0], paras[j - 1][1], "\n".join(p[2] for p in paras[i:j])))
            reached = j
    return out


def make(old_path):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.worksheet.datavalidation import DataValidation

    if OUT.exists():
        sys.exit(f"{OUT} already exists and may hold your answers. Rename or move it first.")
    data = {"old": read_sentences(old_path), "new": read_sentences()}
    assert data["old"]["uid"].tolist() == data["new"]["uid"].tolist(), "the two files do not have the same rows"
    new = data["new"]
    book = new[new["source"] == "book"].copy()
    book["para"] = paragraphs(book)

    movie = usable(new[(new["source"] == "movie") & ~new["type"].isin(["scene_heading", "transition"])])
    scenes = []
    links = {name: d[d["source"] == "movie"].drop_duplicates(["book_title", "chapter_num"])
             .set_index(["book_title", "chapter_num"])["cross_reference_id"] for name, d in data.items()}
    for key, g in movie.groupby(["book_title", "chapter_num"], sort=False):
        text = movie_text(g)
        if ROWS[0] <= len(g) <= ROWS[1] and lines(text) <= MAX_LINES and all(links[n][key] for n in links):
            scenes.append({"book_title": key[0], "scene": key[1], "heading": g["chapter_title"].iloc[0], "movie": text,
                           "plain": " ".join(g["sentence"])})
    scenes = pd.DataFrame(scenes)
    chosen = scenes.groupby("book_title", sort=False).sample(PER_FILM, random_state=SEED)
    chosen = chosen.sample(frac=1, random_state=SEED).reset_index(drop=True)      # films mixed, so tiredness is spread

    rng = np.random.default_rng(SEED)
    rows, key_rows = [], []
    for k, sc in enumerate(chosen.itertuples(), 1):
        target = embed([sc.plain])[0]
        shown = {}
        for name, d in data.items():
            linked = d.loc[book.index, "scene_id"] == links[name][(sc.book_title, sc.scene)]
            found = windows(book[linked])
            best = int(np.argmax(embed([w[2] for w in found]) @ target))
            shown[name] = found[best]
        order = ["old", "new"] if rng.random() < 0.5 else ["new", "old"]
        rows.append([k, f"{sc.book_title.replace('Harry Potter and the ', '')}, Scene {sc.scene}\n{sc.heading}",
                     sc.movie, shown[order[0]][2], shown[order[1]][2]])
        key_rows.append({"#": k, "book_title": sc.book_title, "scene": sc.scene, "A": order[0], "B": order[1],
                         **{f"{n}_{e}": shown[n][i] for n in ("old", "new") for i, e in enumerate(("first", "last"))}})

    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    edge = Side(style="thin", color="D0D0D0")
    top = Alignment(wrap_text=True, vertical="top")
    wb = Workbook()
    ws = wb.active
    ws.title = "Scenes"
    ws.append(["#", "Movie scene", "MOVIE", "BOOK PASSAGE A", "BOOK PASSAGE B", "A matches?", "B matches?", "Better",
               "In the book?", "Notes"])
    for row in rows:
        ws.append(row)
    for row in ws.iter_rows():
        for c in row:
            c.font, c.alignment, c.border = font, top, Border(edge, edge, edge, edge)
            if c.row == 1:
                c.font, c.fill = bold, PatternFill("solid", fgColor="E7E6E6")
            elif c.column >= 6:
                c.fill = PatternFill("solid", fgColor="FFF9DB")
            if isinstance(c.value, str):
                c.data_type = "s"
    for i, row in enumerate(rows, 2):
        ws.row_dimensions[i].height = min(409, LINE_HEIGHT * (max(lines(t) for t in row[2:]) + 1))
    for col, width in zip("ABCDEFGHIJ", (5, 22, 80, 80, 80, 12, 12, 11, 13, 28)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "C2"
    for cols, options in (("FG", ",".join(ANSWERS)), ("H", "A,B,same,neither"), ("I", "yes,no")):
        menu = DataValidation(type="list", formula1=f'"{options}"', allow_blank=True, showErrorMessage=True,
                              errorTitle="Not in the list", error="Pick one from the dropdown.")
        ws.add_data_validation(menu)
        menu.add(f"{cols[0]}2:{cols[-1]}{len(rows) + 1}")
    info = wb.create_sheet("How to fill in")
    for i, text in enumerate(RULES):
        info.append([text])
        info.cell(i + 1, 1).font, info.cell(i + 1, 1).alignment = (font if i else bold), top
    info.column_dimensions["A"].width = 110
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    pd.DataFrame(key_rows).to_csv(KEY, index=False, encoding="utf-8-sig")
    print(f"saved {len(rows)} scenes to {OUT} (drawn from {len(scenes)} that both methods linked)")


def score():
    sheet = pd.read_excel(OUT, sheet_name="Scenes", dtype=str, keep_default_na=False)
    key = pd.read_csv(KEY, dtype=str, encoding="utf-8-sig")
    assert sheet["#"].tolist() == key["#"].tolist(), "rows were re-ordered or removed; sort the sheet by # first"
    done = sheet["A matches?"].isin(ANSWERS) & sheet["B matches?"].isin(ANSWERS)
    print(f"{done.sum()} of {len(sheet)} scenes answered")
    for method in ("old", "new"):
        got = pd.Series(np.where(key["A"] == method, sheet["A matches?"], sheet["B matches?"]))[done]
        n = max(len(got), 1)
        print(f"  {method}: yes {(got == 'yes').sum()} ({(got == 'yes').sum() / n:.0%}), "
              f"yes or partly {(got != 'no').sum()} ({(got != 'no').sum() / n:.0%})")
    better = pd.Series([r[b] if b in ("A", "B") else b for b, (_, r) in zip(sheet["Better"], key.iterrows())])
    print("  better:", better[better != ""].value_counts().to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", help="combined dataset built with the old matcher")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if args.score:
        score()
    elif args.old:
        make(args.old)
    else:
        ap.error("give --old to make the sheet, or --score")
