"""
Compare EmoLit with the hand-filled scene pairs (labels/scene_pairs_20_done.csv): is the movie scene darker or lighter?

    python3 3_emotion_analysis/validation/check_scene_pairs.py

Darkness of a sentence = its strongest dark feeling (sadness, anger, fear, disgust) minus joy, from -1 to 1.
A scene's darkness is the average over its spoken lines (rows flagged as garbled, camera or credits are left out).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd

from combine_emolit import EMOLIT, FEELINGS, scores
from paths import GOLD_LABELS, ROOT, end_quote, spoken_text

DATA = ROOT / "1_preprocessing" / "output" / "harrypotter_all_sentences.csv"
DARK = [FEELINGS.index(f) for f in ("sadness", "anger", "fear", "disgust")]
JOY = FEELINGS.index("joy")


def main():
    read = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    key, done, data = read(GOLD_LABELS / "scene_pairs_20_key.csv"), read(GOLD_LABELS / "scene_pairs_20_done.csv"), read(DATA)
    data = data[~data["flags"].str.contains("ocr_garbled|camera|credits")]
    data = data[data["type"].isin(["dialogue", "narration", "stage_direction"])]
    book, movie = data[data["source"] == "book"], data[data["source"] == "movie"]
    parts = []
    for _, k in key.iterrows():
        b = book[book["uid"].between(k["first"], k["last"])]
        m = movie[(movie["book_title"] == k["book_title"]) & (movie["chapter_num"] == k["scene"].removeprefix("Scene "))]
        assert len(b) and len(m), k["#"]
        parts += [b.assign(pair=k["#"], side="book"), m.assign(pair=k["#"], side="movie")]
    rows = pd.concat(parts)
    rows["sentence"] = rows["sentence"].map(spoken_text).map(end_quote).where(rows["type"] == "dialogue", rows["sentence"])
    p = scores(EMOLIT, rows["sentence"].tolist())
    rows["darkness"] = p[:, DARK].max(1) - p[:, JOY]

    out = done[["#", "Movie scene", "Same scene?", "Movie is..."]].copy()
    for name, part in (("spoken", rows[rows["type"] == "dialogue"]), ("all", rows)):
        mean = part.groupby(["pair", "side"])["darkness"].mean().unstack()
        out[f"{name}_book"], out[f"{name}_movie"] = out["#"].map(mean["book"]), out["#"].map(mean["movie"])
        out[f"{name}_change"] = out[f"{name}_movie"] - out[f"{name}_book"]
    print(rows.groupby(["side", "type"]).size().to_string())
    print(out.drop(columns="Movie scene").round(2).to_string(index=False))
    sided = out[out["Movie is..."].isin(["darker", "lighter"])]
    for name in ("spoken", "all"):
        guess = sided[f"{name}_change"].gt(0).map({True: "darker", False: "lighter"})
        ok = guess == sided["Movie is..."]
        print(f"{name}: EmoLit agrees on {ok.sum()} of {len(sided)}"
              f" (your darker {ok[sided['Movie is...'] == 'darker'].sum()}/{(sided['Movie is...'] == 'darker').sum()},"
              f" your lighter {ok[sided['Movie is...'] == 'lighter'].sum()}/{(sided['Movie is...'] == 'lighter').sum()})")
    print("always 'lighter' would agree on", (sided["Movie is..."] == "lighter").sum())
    out.round(3).to_csv(GOLD_LABELS / "scene_pairs_20_results.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
