"""
Label every book and movie sentence with the 2-of-3 vote from combine_models.py.

    python3 label_all.py --trial   # time a small batch and check it matches the test
    python3 label_all.py           # label everything -> data/sentences_with_emotions.csv

Only dialogue, narration and stage directions of 3+ words are labelled, because
that is what the hand-labelled test covered. Other rows keep an empty emotion.
Progress is saved in data/emotion_progress/, so a stopped run can be continued.
"""
import argparse
import re
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from combine_models import LARGE, vote
from test_emotion_model import LABELS, MODEL_NAME
from train_emotion_model import OUT

DATA = Path(__file__).parent / "data"
PROGRESS = DATA / "emotion_progress"
TYPES = ["dialogue", "narration", "stage_direction"]
MODELS = {"small": MODEL_NAME, "large": LARGE, "distilbert": OUT}
CHUNK = 2048


def load():
    """All sentences, plus the text each model sees and whether to label the row."""
    df = pd.read_csv(DATA / "sentences.csv", dtype=str, keep_default_na=False)
    words = df["sentence"].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.split().str.len()
    df["to_label"] = df["type"].isin(TYPES) & (words >= 3)
    shown = [f"{who}: {text}" if kind == "dialogue" and who else text
             for who, text, kind in zip(df["speaker"], df["sentence"], df["type"])]
    place = list(zip(df["source"], df["book_title"], df["chapter"], df["scene_id"]))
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
        key = pd.read_csv(LABELS / "emotion_test_set_key.csv", dtype=str, keep_default_na=False)
        test = pd.read_csv(LABELS / "emotion_combined_results.csv", dtype=str, keep_default_na=False,
                           encoding="utf-8-sig")
        ids = key.set_index("number")["sentence_id"].reindex(test["#"])
        same = df.set_index("sentence_id").loc[ids]
        assert same["sentence"].tolist() == test["SENTENCE TO LABEL"].tolist()
        sample, total = todo.sample(512, random_state=1), 0
        for name in MODELS:
            match = sum(a == b for a, b in zip(run(name, same, device, save=False), test[name]))
            start = time.time()
            run(name, sample, device, save=False)
            minutes = (time.time() - start) * len(todo) / len(sample) / 60
            total += minutes
            print(f"  {name}: same answer as the test on {match}/{len(test)}, about {minutes:.0f} minutes for all")
        print(f"Everything: about {total:.0f} minutes")
        return

    PROGRESS.mkdir(exist_ok=True)
    for name in MODELS:
        df[f"emotion_{name}"] = ""
        df.loc[todo.index, f"emotion_{name}"] = run(name, todo, device)
    votes = df.loc[todo.index, [f"emotion_{n}" for n in MODELS]].to_numpy().tolist()
    df["emotion"] = ""
    df.loc[todo.index, "emotion"] = [vote(v, 2) for v in votes]
    df["models_agreeing"] = ""
    df.loc[todo.index, "models_agreeing"] = [str(4 - len(set(v))) for v in votes]
    df = df.drop(columns=["to_label", "alone", "context"])
    df.to_csv(DATA / "sentences_with_emotions.csv", index=False)
    print("saved data/sentences_with_emotions.csv")
    print(df["emotion"].replace("", "(not labelled)").value_counts().to_string())


if __name__ == "__main__":
    main()
