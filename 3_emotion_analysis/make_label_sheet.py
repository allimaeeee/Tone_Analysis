"""
Make a sheet for hand-labelling Harry Potter sentences with EmoLit's 38 emotions (plus neutral and unsure).

    python3 3_emotion_analysis/make_label_sheet.py                  # practice sheet: 4 per book and per movie (60)

Half of each book's sentences are narration and half dialogue; half of each movie's are dialogue and half stage
directions. They are picked at random, leaving out flagged rows (bad scans, fragments) and very short lines.
Each row also has a Sentiment cell to fill in (positive, negative, neutral) and a Split already filled in: 60% train,
20% validation, 20% test, spread over each type of each source, so it is fixed before anything is labelled.
No model's answers are in the sheet. An existing sheet is never overwritten, so your labels are safe.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from paths import GOLD_LABELS, read_sentences
from emotion_common import split_rows

SEED = 42
MIN_WORDS = 4
TYPES = {"book": ["narration", "dialogue"], "movie": ["dialogue", "stage_direction"]}

# EmoLit's labels, with similar ones next to each other. Meanings shortened from the model's page.
GROUPS = {
    "Happy and warm": {
        "joy": "happy, pleased, delighted", "amusement": "finds something funny",
        "excitement": "eager, very enthusiastic", "love": "strong affection or romantic attachment",
        "caring": "kindness, sympathy or concern for someone", "gratitude": "thankful",
        "pride": "proud of oneself or someone close", "relief": "tension or worry has gone",
        "optimism": "hopeful about what is coming", "calmness": "calm, peaceful"},
    "Good opinion of someone or something": {
        "admiration": "finds something impressive or worthy of respect", "approval": "agrees with or supports something",
        "trust": "believes someone is good, honest or reliable", "faith": "religious belief or trust in god",
        "courage": "brave, does something frightening"},
    "Angry or against": {
        "anger": "furious or strongly displeased", "annoyance": "irritated (milder than anger)",
        "frustration": "upset at not being able to change or do something",
        "disapproval": "disagrees with or thinks badly of something", "disgust": "revulsion, finds something hateful",
        "envy": "jealous, resents what someone has", "greed": "selfishly wants more than needed",
        "indifference": "cold, uncaring towards someone"},
    "Afraid or unsure": {
        "fear": "scared of a threat or danger", "nervousness": "anxious, worried, tense (milder than fear)",
        "doubt": "uncertain, confused, bewildered", "embarrassment": "awkward, ashamed, humiliated"},
    "Sad or hurt": {
        "sadness": "unhappy, low", "grief": "intense sorrow, usually over a death",
        "despair": "hopeless, powerless", "disappointment": "let down, hopes not met",
        "guilt": "sorry for having done wrong", "nostalgia": "longing for the past or for home",
        "pain": "physical pain"},
    "Other": {
        "surprise": "astonished or shocked by something unexpected", "curiosity": "interested, wants to know",
        "desire": "wants or wishes for something", "boredom": "uninterested, finds things dull"},
    "Not an emotion": {
        "neutral": "facts, actions or description with no clear feeling",
        "unsure": "you can't decide even after reading the context"},
}
EMOTIONS = sorted(e for g, d in GROUPS.items() if g != "Not an emotion" for e in d)
CHOICES = ["neutral", "unsure"] + EMOTIONS
SENTIMENTS = ["positive", "negative", "neutral"]

RULES = [
    "How to label",
    "1. On the Label tab, fill in the yellow cells. Read \"Just before\" and \"Just after\" to understand the moment, but label only the SENTENCE TO LABEL.",
    "2. Emotion: the main feeling. For dialogue, what is the speaker feeling? For narration and stage directions, what is the character in the sentence feeling?",
    "3. Also 1 and Also 2: other feelings that are clearly there. Leave them empty if there aren't any. Most sentences need only one.",
    "4. Choose neutral if there is no clear feeling. Many sentences are neutral, and that is fine.",
    "5. Choose unsure if you can't decide. Don't look at a model's answer to help you.",
    "6. Type a few letters in a cell to narrow the dropdown. The meanings are on the Emotions tab.",
    "7. Speaker names were filled in by a program. If one is missing or wrong, say so in Notes.",
    "8. Sentiment: is the sentence positive, negative or neutral? Choose neutral if it is neither.",
    "9. Split (train, validation or test) is already filled in. Don't change it.",
]
EXAMPLE = ["Example (made up)", "\"Who's there?\" he whispered, backing against the wall.", "negative", "fear", "nervousness", "",
           "He is scared of a possible threat, and tense."]


def pick(df, per_source):
    """per_source rows from each book and movie, split evenly over the two sentence types."""
    good = df[(df["flags"] == "") & (df["sentence"].str.split().str.len() >= MIN_WORDS)
              & ~((df["source"] == "movie") & (df["type"] == "dialogue") & df["speaker"].isin(["", "The End"]))]
    good = good.drop_duplicates("sentence")
    picked = []
    for (source, _), rows in good.groupby(["source", "uid_group"]):
        for kind in TYPES[source]:
            picked.append(rows[rows["type"] == kind].sample(per_source // 2, random_state=SEED))
    return pd.concat(picked).sample(frac=1, random_state=SEED)      # mixed order, so no book is all done when tired


def line(row):
    return f"{row['speaker']}: {row['sentence']}" if row["type"] == "dialogue" and row["speaker"] else row["sentence"]


def context(df, i, steps):
    """The neighbouring lines, as long as they are in the same chapter or scene."""
    here = df.loc[i]
    rows = [df.loc[i + s] for s in steps if i + s in df.index]
    return "\n".join(line(r) for r in rows if (r["uid_group"], r["chapter_num"]) == (here["uid_group"], here["chapter_num"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-source", type=int, default=4, help="sentences per book and per movie (an even number)")
    n = parser.parse_args().per_source
    if n < 2 or n % 2:
        sys.exit("--per-source must be an even number")

    df = read_sentences().reset_index(drop=True)
    df["uid_group"] = df["uid"].str.split("-").str[0]
    chosen = pick(df, n)
    out = GOLD_LABELS / ("emolit_practice_60.xlsx" if n == 4 else f"emolit_labels_{len(chosen)}.xlsx")
    if out.exists():
        sys.exit(f"{out} already exists and may hold your labels. Rename or move it first.")

    font, bold = Font(name="Arial", size=11), Font(name="Arial", size=11, bold=True)
    grey, yellow = PatternFill("solid", fgColor="E7E6E6"), PatternFill("solid", fgColor="FFF9DB")
    edge = Side(style="thin", color="D0D0D0")
    top = Alignment(wrap_text=True, vertical="top")
    book = Workbook()

    ws = book.active
    ws.title = "Label"
    header = ["#", "From", "Type", "Speaker", "Just before", "SENTENCE TO LABEL", "Just after",
              "Sentiment", "Emotion", "Also 1", "Also 2", "Notes", "Split", "uid"]
    ws.append(header)
    splits = split_rows(chosen, ["source", "type"])
    for k, (i, r) in enumerate(chosen.iterrows(), 1):
        title = r["book_title"].replace("Harry Potter and the ", "")
        ws.append([k, f"{r['source'].title()}: {title}, {'Chapter' if r['source'] == 'book' else 'Scene'} {r['chapter_num']}", r["type"].replace("_", " "), r["speaker"],
                   context(df, i, (-3, -2, -1)), r["sentence"], context(df, i, (1, 2)), None, None, None, None, None, splits[i], r["uid"]])
    for row in ws.iter_rows():
        for c in row:
            c.font, c.alignment, c.border = font, top, Border(edge, edge, edge, edge)
            if c.row == 1:
                c.font, c.fill = bold, grey
            elif c.column in (8, 9, 10, 11, 12):
                c.fill = yellow
            elif c.column == 6:
                c.font = bold
            if isinstance(c.value, str):
                c.data_type = "s"               # a line starting with "=" is text, not a formula
    for col, width in zip("ABCDEFGHIJKLMN", (5, 24, 12, 13, 46, 46, 36, 14, 16, 16, 16, 26, 8, 12)):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"

    info = book.create_sheet("How to label")
    for text in RULES:
        info.append([text])
    info.append([])
    info.append(["", "Sentence", "Sentiment", "Emotion", "Also 1", "Also 2", "Why"])
    info.append(EXAMPLE)
    for row in info.iter_rows():
        for c in row:
            c.font = bold if c.row in (1, len(RULES) + 2) else font
            c.alignment = top
    for col, width in zip("ABCDEFG", (95, 40, 14, 14, 14, 14, 36)):
        info.column_dimensions[col].width = width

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
    names.freeze_panes = "A2"

    menu = DataValidation(type="list", formula1=f"Emotions!$D$2:$D${len(CHOICES) + 1}", allow_blank=True,
                          showErrorMessage=True, errorTitle="Not in the list", error="Pick one from the dropdown.")
    ws.add_data_validation(menu)
    menu.add(f"I2:K{len(chosen) + 1}")
    feeling = DataValidation(type="list", formula1=f'"{",".join(SENTIMENTS)}"', allow_blank=True,
                             showErrorMessage=True, errorTitle="Not in the list", error="Pick one from the dropdown.")
    ws.add_data_validation(feeling)
    feeling.add(f"H2:H{len(chosen) + 1}")

    out.parent.mkdir(parents=True, exist_ok=True)
    book.save(out)
    print(f"saved {len(chosen)} sentences to {out}")


if __name__ == "__main__":
    main()
