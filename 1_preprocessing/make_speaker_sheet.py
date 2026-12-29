"""
Make a blank sheet for checking the speakers the book parser guessed, and score it once it is filled in.

    python3 1_preprocessing/make_speaker_sheet.py            # writes goldlabel/speaker_check_todo.csv and _key.csv
    python3 1_preprocessing/make_speaker_sheet.py --score    # reads goldlabel/speaker_check_done.csv

In the sheet, put yes, no or unsure in Correct. 120 book lines: 40 for each way a speaker was found (speaker_source).
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
BOOKS = HERE / "output" / "harrypotter_book_sentences.csv"
GOLD = HERE / "goldlabel"
TODO, KEY, DONE = (GOLD / f"speaker_check_{n}.csv" for n in ("todo", "key", "done"))
SEED, PER_SOURCE, CONTEXT = 42, 40, 6


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)


def make():
    if TODO.exists():
        sys.exit(f"{TODO} already exists; delete it first if it holds no answers.")
    from speaker_names import canonical
    d = read(BOOKS)
    picked = d[d["speaker"] != ""].groupby("speaker_source").sample(PER_SOURCE, random_state=SEED)
    picked = picked.sample(frac=1, random_state=SEED)          # mixed, so the labeller cannot tell the groups apart
    rows, key = [], []
    for n, (i, r) in enumerate(picked.iterrows(), start=1):
        same = lambda part: " ".join(part[(part["book_num"] == r["book_num"]) &
                                          (part["chapter_num"] == r["chapter_num"])]["sentence"])
        rows.append({"#": n, "From": f"Book {r['book_num']}, Chapter {r['chapter_num']}",
                     "Just before": same(d.iloc[max(0, i - CONTEXT):i]), "LINE": r["sentence"],
                     "Just after": same(d.iloc[i + 1:i + 1 + CONTEXT]), "Guessed speaker": canonical(r["speaker"]),
                     "Correct": "", "Right speaker": ""})
        key.append({"#": n, "speaker_source": r["speaker_source"], "sentence_id": r["sentence_id"]})
    pd.DataFrame(rows).to_csv(TODO, index=False, encoding="utf-8-sig")
    pd.DataFrame(key).to_csv(KEY, index=False, encoding="utf-8-sig")
    print(f"Wrote {len(rows)} lines to {TODO}. Save the filled sheet as {DONE.name}.")


def score():
    if not DONE.exists():
        sys.exit(f"{DONE} not found.")
    d = read(DONE).merge(read(KEY), on="#", validate="one_to_one")
    d["Correct"] = d["Correct"].str.strip().str.lower()
    if bad := sorted(set(d["Correct"]) - {"yes", "no", "unsure", ""}):
        sys.exit(f"Correct must be yes, no or unsure, not {bad}")
    d = d[d["Correct"].isin(["yes", "no"])]
    share = d.assign(ok=d["Correct"] == "yes").groupby("speaker_source")["ok"].agg(["sum", "size", "mean"])
    print(share.rename(columns={"sum": "right", "size": "checked", "mean": "accuracy"}).round(2).to_string())
    books = read(BOOKS)
    weight = books[books["speaker"] != ""]["speaker_source"].value_counts()[share.index]
    print(f"\nAccuracy over all named book lines (weighted by group size): {(share['mean'] * weight).sum() / weight.sum():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true")
    score() if ap.parse_args().score else make()
