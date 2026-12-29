"""
Makes the blank sentence sheet for the Harry Potter gold labels (sentiment and emotion on the same sentences).

    python3 3_emotion_analysis/make_gold_sheet.py

Writes to 1_preprocessing/goldlabel/:
    emotion_labels_todo.csv     600 sentences, blank
    emotion_labels_second.csv   100 of them, blank, for the second labeller
    emotion_labels_*.xlsx       the same two sheets with dropdowns for Sentiment, Emotion, Also 1 and Also 2: label in these, then
                                save the Label tab as emotion_labels_done.csv (CSV UTF-8)
    emotion_labels_key.csv      which sentence each row is, and how it was picked (not for labellers)

400 rows are "enriched" (likely to carry feeling: an emotion word or "!"), 100 each of book narration, book dialogue,
film dialogue and stage direction, spread over the books and films. 200 are "natural", drawn at random from
everything eligible. Flagged rows, parentheticals, scene headings and transitions are left out. Split is filled in: 60% train, 20% validation,
20% test. No model is used to pick rows. It will not overwrite an existing file.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd

from paths import GOLD_SHEETS, read_sentences
from emotion_common import GOLD_COLUMNS, split_rows
from make_label_sheet import CHOICES, GROUPS, SENTIMENTS

SEED, NATURAL, ENRICHED_PER_TYPE, SECOND = 42, 200, 100, 100
TYPES = [("book", "narration"), ("book", "dialogue"), ("movie", "dialogue"), ("movie", "stage_direction")]
FEELING = re.compile(
    r"!|\b(?:happy|happily|glad|joy|delight\w*|laugh\w*|smil\w*|grin\w*|cheer\w*|love[ds]?|wonderful|brilliant|"
    r"sad|sadly|cry\w*|cried|sob\w*|tears?|miserabl\w*|grief|sorry|lonely|dead|death|died|"
    r"angry|angrily|furious\w*|rage|hate[ds]?|snarl\w*|glar\w*|shout\w*|yell\w*|"
    r"afraid|scared|frighten\w*|terrif\w*|terror|fear\w*|panic\w*|horror|scream\w*|nervous\w*|"
    r"disgust\w*|revolt\w*|sicken\w*|foul|filthy|loath\w*|sneer\w*|"
    r"surpris\w*|astonish\w*|amaz\w*|shock\w*|stunned|gasp\w*|startl\w*)\b", re.IGNORECASE)


def take(pool, n):
    """n rows, spread as evenly as possible over the books or films."""
    pool = pool.sample(frac=1, random_state=SEED)
    order = pool.groupby("book_title").cumcount()
    return pool.loc[order.sort_values(kind="stable").index].head(n)


def write_xlsx(sheet, path):
    """The sheet as a workbook laid out like make_label_sheet.py's: yellow cells to fill in, with dropdowns."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    font, bold = Font(name="Arial", size=11), Font(name="Arial", size=11, bold=True)
    grey, yellow = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF9DB")
    edge = Side(style="thin", color="D0D0D0")
    top = Alignment(wrap_text=True, vertical="top")
    fill_in = ["Emotion", "Also 1", "Also 2", "Sentiment"]
    widths = {"#": 5, "From": 24, "Type": 14, "Speaker": 13, "Just before": 46, "SENTENCE TO LABEL": 46,
              "Just after": 36, "Emotion": 16, "Also 1": 16, "Also 2": 16, "Sentiment": 14, "Split": 11}

    book = Workbook()
    ws = book.active
    ws.title = "Label"
    ws.append(list(sheet.columns))
    for values in sheet.itertuples(index=False):
        ws.append([v if v != "" else None for v in values])
    for row in ws.iter_rows():
        for c in row:
            name = sheet.columns[c.column - 1]
            c.font, c.alignment, c.border = font, top, Border(edge, edge, edge, edge)
            if c.row == 1:
                c.font, c.fill = bold, grey
            elif name in fill_in:
                c.fill = yellow
            elif name == "SENTENCE TO LABEL":
                c.font = bold
            if isinstance(c.value, str):
                c.data_type = "s"               # a line starting with "=" is text, not a formula
    for k, name in enumerate(sheet.columns, 1):
        ws.column_dimensions[get_column_letter(k)].width = widths[name]
    ws.freeze_panes = "A2"
    names = book.create_sheet("Emotions")
    names.append(["Group", "Emotion", "Meaning", "Dropdown list"])
    for group, items in GROUPS.items():
        for emotion, meaning in items.items():
            names.append([group, emotion, meaning])
    for k, choice in enumerate(CHOICES, 2):
        names.cell(k, 4, choice)
    for row in names.iter_rows():
        for c in row:
            c.font, c.alignment = (bold if c.row == 1 or c.column == 2 else font), top
    for col, width in zip("ABCD", (36, 18, 56, 16)):
        names.column_dimensions[col].width = width

    # the 40 emotion choices are too long to write inside the rule, so they are read from the Emotions tab
    emotions = f"Emotions!$D$2:$D${len(CHOICES) + 1}"
    for name, source in (("Sentiment", f'"{",".join(SENTIMENTS)}"'), ("Emotion", emotions), ("Also 1", emotions),
                         ("Also 2", emotions)):
        menu = DataValidation(type="list", formula1=source, allow_blank=True, showErrorMessage=True,
                              errorTitle="Not in the list", error="Pick one from the dropdown.")
        ws.add_data_validation(menu)
        col = get_column_letter(list(sheet.columns).index(name) + 1)
        menu.add(f"{col}2:{col}{len(sheet) + 1}")

    info = book.create_sheet("How to label")
    for text in [
        "Fill in the yellow cells. Read \"Just before\" and \"Just after\", but label only the SENTENCE TO LABEL.",
        "Sentiment: positive, negative or neutral (neutral if it is neither).",
        "Emotion: the main feeling of the speaker or the character. The meanings are on the Emotions tab.",
        "Also 1 and Also 2: other feelings that are clearly there. Leave them empty if there are none.",
        "Choose neutral if there is no clear feeling, and leave Also 1 and Also 2 empty. Choose unsure if you can't decide.",
        "Split is already filled in. Don't change it.",
    ]:
        info.append([text])
    for row in info.iter_rows():
        row[0].font, row[0].alignment = font, top
    info.column_dimensions["A"].width = 100
    book.save(path)


def main():
    out = {name: GOLD_SHEETS / f"emotion_labels_{name}.csv" for name in ("todo", "second", "key")}
    books = {name: out[name].with_suffix(".xlsx") for name in ("todo", "second")}
    existing = [str(p) for p in [*out.values(), *books.values()] if p.exists()]
    if existing:
        sys.exit(f"Not overwriting {existing}. Move them away first.")

    df = read_sentences()
    rows = df.index.to_series()
    same = df["source"] + "|" + df["book_title"] + "|" + df["chapter_num"]
    df["before"] = [df["sentence"].iat[i - 1] if i and same.iat[i - 1] == same.iat[i] else "" for i in rows]
    df["after"] = [df["sentence"].iat[i + 1] if i + 1 < len(df) and same.iat[i + 1] == same.iat[i] else ""
                   for i in rows]

    ok = df[(df["flags"] == "") & df["type"].isin(["narration", "dialogue", "stage_direction"])
            & (df["sentence"].str.count(r"[A-Za-z]{2,}") >= 2)].drop_duplicates("sentence")
    picks = [take(ok[(ok["source"] == s) & (ok["type"] == t) & ok["sentence"].str.contains(FEELING)],
                  ENRICHED_PER_TYPE).assign(sample="enriched") for s, t in TYPES]
    used = pd.concat(picks).index
    picks.append(ok.drop(used).sample(NATURAL, random_state=SEED).assign(sample="natural"))
    sheet = pd.concat(picks)

    # 60/20/20 within each kind of row
    sheet = sheet.sample(frac=1, random_state=SEED)
    sheet = sheet.sort_values(["sample", "source", "type"], kind="stable")
    sheet["Split"] = split_rows(sheet, ["sample", "source", "type"])
    sheet = sheet.sample(frac=1, random_state=SEED + 1).reset_index(drop=True)

    sheet["#"] = range(1, len(sheet) + 1)
    unit = sheet["source"].map({"book": "Chapter", "movie": "Scene"})
    sheet["From"] = (sheet["source"].str.title() + ": " + sheet["book_title"].str.replace("Harry Potter and the ", "")
                     + ", " + unit + " " + sheet["chapter_num"])
    sheet["Type"], sheet["Speaker"] = sheet["type"], sheet["speaker"]
    sheet["Just before"], sheet["SENTENCE TO LABEL"], sheet["Just after"] = (
        sheet["before"], sheet["sentence"], sheet["after"])
    sheet["Emotion"] = sheet["Also 1"] = sheet["Also 2"] = sheet["Sentiment"] = ""

    columns = GOLD_COLUMNS + ["Also 1", "Also 2", "Sentiment", "Split"]
    GOLD_SHEETS.mkdir(parents=True, exist_ok=True)
    sheet[columns].to_csv(out["todo"], index=False, encoding="utf-8-sig")
    second = sheet[columns].sample(SECOND, random_state=SEED).sort_values("#")
    second.to_csv(out["second"], index=False, encoding="utf-8-sig")
    write_xlsx(sheet[columns], books["todo"])
    write_xlsx(second, books["second"])
    sheet[["#", "uid", "scene_id", "sample", "Split"]].to_csv(out["key"], index=False, encoding="utf-8-sig")
    print(sheet.groupby(["sample", "source", "type"]).size().to_string())
    print("\nWrote", *out.values(), *books.values(), sep="\n  ")


if __name__ == "__main__":
    main()
