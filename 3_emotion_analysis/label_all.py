"""
Label every Harry Potter book and movie sentence with the 2-of-3 vote from validation/combine_models.py.

    python3 3_emotion_analysis/label_all.py --trial   # time a small batch of each model and estimate the full run
    python3 3_emotion_analysis/label_all.py           # label everything -> output/harrypotter_sentences_with_emotions.csv

Reads 1_preprocessing/output/harrypotter_all_sentences.csv. Only dialogue, narration and stage directions of 3+ words
are labelled (scene headings, parentheticals, transitions and rows flagged ocr_noise keep an empty emotion).
Progress is saved in output/progress/, so a stopped run can be continued.

Columns added: emotion_small / emotion_large / emotion_distilbert (each model), emotion (the 2-of-3 vote, or
"uncertain"), models_agreeing (1-3), and the shared schema columns primary_emotion (= emotion), method ("model") and
confidence_score (models_agreeing / 3: 1.0 = unanimous, 0.67 = a majority; this is agreement, not a probability).
"""
import argparse
import re
import time
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from paths import EMOTION_MODEL as OUT, EMOTION_PROGRESS as PROGRESS, SENTENCES_WITH_EMOTIONS, read_sentences
from emotion_common import LARGE, MODEL_NAME, vote

TYPES = ["dialogue", "narration", "stage_direction"]
MODELS = {"small": MODEL_NAME, "large": LARGE, "distilbert": OUT}
CHUNK = 2048


def load():
    """All sentences, plus the text each model sees and whether to label the row."""
    df = read_sentences().sort_values("sentence_id", key=lambda s: s.astype(int), kind="stable").reset_index(drop=True)
    words = df["sentence"].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.split().str.len()
    df["to_label"] = df["type"].isin(TYPES) & (words >= 3) & ~df["flags"].str.contains("ocr_noise")
    shown = [f"{who}: {text}" if kind == "dialogue" and who else text
             for who, text, kind in zip(df["speaker"], df["sentence"], df["type"])]
    # context never crosses a chapter / scene boundary (movie scenes: chapter_num is the scene number)
    place = list(zip(df["source"], df["book_title"], df["chapter_num"], df["subsection"]))
    tidy = lambda text: re.sub(r"\s+", " ", text.replace("’", "'")).strip()
    df["alone"] = [tidy(t) for t in df["sentence"]]
    df["context"] = [tidy(" ".join([shown[j] for j in (i - 2, i - 1) if j >= 0 and place[j] == place[i]]
                                   + [df["sentence"].iat[i]])) for i in range(len(df))]
    return df


@torch.no_grad()
def label(texts, tokenizer, model, device):
    """Emotion for each text. Similar lengths go together, which is faster."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for i in range(0, len(order), 32):
        rows = order[i:i + 32]
        batch = tokenizer([texts[r] for r in rows], truncation=True, max_length=512,
                          padding=True, pad_to_multiple_of=16, return_tensors="pt").to(device)
        for r, k in zip(rows, model(**batch).logits.argmax(-1).tolist()):
            out[r] = model.config.id2label[k]
    return out


def run(name, df, device, save=True):
    """Label df with one model, saving after every chunk."""
    texts = df["alone" if name == "distilbert" else "context"].tolist()
    path = PROGRESS / f"{name}.csv"
    done = []
    if save and path.exists():
        saved = pd.read_csv(path, dtype=str, keep_default_na=False)
        if saved["text"].tolist() == texts[:len(saved)]:  # only reuse it if the text is unchanged
            done = saved["emotion"].tolist()
    tokenizer = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForSequenceClassification.from_pretrained(MODELS[name]).eval().to(device)
    while len(done) < len(texts):
        done += label(texts[len(done):len(done) + CHUNK], tokenizer, model, device)
        if save:
            pd.DataFrame({"text": texts[:len(done)], "emotion": done}).to_csv(path, index=False)
            print(f"  {name}: {len(done)}/{len(texts)}", flush=True)
    return done


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true")
    trial = parser.parse_args().trial
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    df = load()
    todo = df[df["to_label"]]
    print(f"{len(todo)} of {len(df)} sentences to label, on {device}")

    if trial:
        sample, total = todo.sample(512, random_state=42), 0
        for name in MODELS:
            start = time.time()
            run(name, sample, device, save=False)
            minutes = (time.time() - start) * len(todo) / len(sample) / 60
            total += minutes
            print(f"  {name}: about {minutes:.0f} minutes for all")
        print(f"Everything: about {total:.0f} minutes")
        return
    if not Path(OUT).exists():
        raise SystemExit(f"{OUT} not found. Train it first:  python3 3_emotion_analysis/training/train_emotion_model.py")

    PROGRESS.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        df[f"emotion_{name}"] = ""
        df.loc[todo.index, f"emotion_{name}"] = run(name, todo, device)
    votes = df.loc[todo.index, [f"emotion_{n}" for n in MODELS]].to_numpy().tolist()
    df["emotion"] = ""
    df.loc[todo.index, "emotion"] = [vote(v, 2) for v in votes]
    df["models_agreeing"] = ""
    df.loc[todo.index, "models_agreeing"] = [str(4 - len(set(v))) for v in votes]
    # the shared schema columns (see CLAUDE.md); confidence_score is the share of models that agree
    df["primary_emotion"] = df["emotion"]
    df["method"] = ""
    df.loc[todo.index, "method"] = "model"
    df["confidence_score"] = ""
    df.loc[todo.index, "confidence_score"] = [f"{(4 - len(set(v))) / 3:.2f}" for v in votes]
    df = df.drop(columns=["to_label", "alone", "context"])
    SENTENCES_WITH_EMOTIONS.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(SENTENCES_WITH_EMOTIONS, index=False, encoding="utf-8-sig")
    print(f"saved {SENTENCES_WITH_EMOTIONS}")
    print(df["emotion"].replace("", "(not labelled)").value_counts().to_string())


if __name__ == "__main__":
    main()
