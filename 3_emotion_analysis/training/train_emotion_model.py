"""
Fine-tune DistilBERT on GoEmotions (Reddit comments), grouped into our 7 emotions,
then compare it with the hand-labelled Harry Potter sentences (if they exist yet).

    python3 3_emotion_analysis/training/train_emotion_model.py --trial   # quick check: small sample, estimates the full time
    python3 3_emotion_analysis/training/train_emotion_model.py           # full training, saves to models/emotion_distilbert/

The best epoch is chosen on GoEmotions' own dev set. The hand labels (1_preprocessing/goldlabel/emotion_labels_done.csv) are only
used once, at the very end, so that score stays honest. Without them the script trains and scores on GoEmotions only.
"""
import argparse
import copy
import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import pandas as pd
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from paths import EMOTION_MODEL as OUT, GOEMOTIONS as DATA, GOLD_FILE
from emotion_common import add_split_option, EMOTIONS, LABELS, load_gold, score, per_class_recall

MODEL_NAME = "distilbert-base-uncased"
SEED = 42
MAX_LENGTH = 64         # comments are short; longer ones are cut off
BATCH_SIZE = 32
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.1
MAX_EPOCHS = 4
PATIENCE = 1            # stop after this many epochs without improvement
TRIAL_ROWS = 3200


def load_goemotions(split):
    """Return a DataFrame (text, emotion). Comments whose labels fall into
    more than one of our 7 emotions are dropped, because we predict only one."""
    names = (DATA / "emotions.txt").read_text().split()
    groups = json.loads((DATA / "ekman_mapping.json").read_text())
    to_group = {fine: big for big, fines in groups.items() for fine in fines}
    to_group["neutral"] = "neutral"
    # quoting=3: comments contain stray " characters
    df = pd.read_csv(DATA / f"{split}.tsv", sep="\t", header=None, quoting=3,
                     names=["text", "ids", "comment_id"], dtype=str, keep_default_na=False)
    found = df["ids"].map(lambda ids: {to_group[names[int(i)]] for i in ids.split(",")})
    keep = found.map(len) == 1
    return pd.DataFrame({"text": df["text"][keep].str.replace("’", "'"),
                         "emotion": found[keep].map(lambda s: next(iter(s)))}).reset_index(drop=True)


def batches(df, tokenizer, device):
    """Shuffled training batches."""
    order = torch.randperm(len(df)).tolist()
    for i in range(0, len(order), BATCH_SIZE):
        rows = df.iloc[order[i:i + BATCH_SIZE]]
        batch = tokenizer(rows["text"].tolist(), truncation=True, max_length=MAX_LENGTH,
                          padding=True, pad_to_multiple_of=16, return_tensors="pt")
        yield batch.to(device), torch.tensor([EMOTIONS.index(e) for e in rows["emotion"]]).to(device)


@torch.no_grad()
def guess(model, texts, tokenizer, device):
    """Predicted emotion for each text."""
    model.eval()
    out = []
    for i in range(0, len(texts), 64):
        batch = tokenizer(texts[i:i + 64], truncation=True, max_length=128, padding=True,
                          pad_to_multiple_of=16, return_tensors="pt").to(device)
        out += model(**batch).logits.argmax(-1).tolist()
    return [EMOTIONS[k] for k in out]


def show(name, truth, guesses):
    s = score(truth, guesses)
    print(f"  {name:<34} accuracy {s['accuracy']:.2f} | macro F1 {s['macro_f1']:.2f}"
          f" | neutral or not {s['neutral_or_not']:.2f}", flush=True)
    return s


def test_on_hand_labels(model, tokenizer, device, split):
    if not GOLD_FILE.exists():
        print(f"\nNo Harry Potter hand labels yet ({GOLD_FILE.name} not found), so only the GoEmotions scores above count.")
        return
    df = load_gold(split)
    sentence = df["SENTENCE TO LABEL"].str.replace("’", "'")
    context = (df["Just before"].str.replace("’", "'").str.replace("\n", " ") + " " + sentence).str.strip()
    truth = df["Emotion"].tolist()
    print(f"\nHarry Potter hand labels ({len(df)} {split} sentences)")
    show("always neutral", truth, ["neutral"] * len(df))
    alone, with_context = (guess(model, t.tolist(), tokenizer, device) for t in (sentence, context))
    show("this model, sentence only", truth, alone)
    show("this model, with context", truth, with_context)
    print("  recall per emotion (with context):", {e: round(r, 2) for e, r in per_class_recall(truth, with_context).items()})
    print("\nRows = your label, columns = this model (with context)")
    print(pd.crosstab(df["Emotion"].to_numpy(), pd.Series(with_context),
                      rownames=["label"], colnames=["model"]).to_string())
    LABELS.mkdir(parents=True, exist_ok=True)
    df[["#", "SENTENCE TO LABEL", "Emotion"]].assign(model=alone, model_with_context=with_context).to_csv(
        LABELS / "emotion_distilbert_results.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true", help="small, quick run; saves nothing")
    add_split_option(parser)
    args = parser.parse_args()
    trial = args.trial

    set_seed(SEED)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    train_df, dev_df, test_df = (load_goemotions(s) for s in ("train", "dev", "test"))
    full_size, full_dev = len(train_df), len(dev_df)
    print(f"train {full_size} | dev {full_dev} | test {len(test_df)} | device {device}")
    counts = train_df["emotion"].value_counts()
    print(counts.to_string())
    if trial:
        train_df = train_df.sample(TRIAL_ROWS, random_state=SEED)
        dev_df = dev_df.sample(640, random_state=SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(EMOTIONS), id2label=dict(enumerate(EMOTIONS)),
        label2id={e: i for i, e in enumerate(EMOTIONS)}).to(device)

    # Rare emotions (fear, disgust) count for more, or the model would ignore them.
    # The square root keeps that from going too far.
    weights = torch.tensor([(full_size / (len(EMOTIONS) * counts[e])) ** 0.5 for e in EMOTIONS],
                           dtype=torch.float).to(device)
    loss_function = torch.nn.CrossEntropyLoss(weight=weights)
    epochs = 1 if trial else MAX_EPOCHS
    steps = epochs * -(-len(train_df) // BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRACTION * steps), steps)

    best_f1, best_state, stale = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        start, total, n = time.time(), 0.0, 0
        for batch, labels in batches(train_df, tokenizer, device):
            loss = loss_function(model(**batch).logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total += loss.item()
            n += 1
            if n % 200 == 0:
                print(f"  epoch {epoch}, batch {n}: loss {total / n:.3f}", flush=True)
        train_seconds = time.time() - start
        start = time.time()
        guesses = guess(model, dev_df["text"].tolist(), tokenizer, device)
        dev_seconds = time.time() - start
        print(f"epoch {epoch}: loss {total / n:.3f} | {train_seconds + dev_seconds:.0f}s")
        s = show("GoEmotions dev", dev_df["emotion"].tolist(), guesses)
        if s["macro_f1"] > best_f1:
            best_f1, best_state, stale = s["macro_f1"], copy.deepcopy(
                {k: v.cpu() for k, v in model.state_dict().items()}), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    if trial:
        epoch_minutes = (train_seconds * full_size / len(train_df)
                         + dev_seconds * full_dev / len(dev_df)) / 60
        print(f"\nTrial finished. Full training: about {epoch_minutes:.0f} minutes per epoch, "
              f"up to {epoch_minutes * MAX_EPOCHS:.0f} minutes for {MAX_EPOCHS} epochs.")
        return

    model.load_state_dict(best_state)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ".gitignore").write_text("*\n")  # about 270 MB, too big for GitHub
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print(f"\nsaved to {OUT}")
    show("GoEmotions test", test_df["emotion"].tolist(),
         guess(model, test_df["text"].tolist(), tokenizer, device))
    test_on_hand_labels(model, tokenizer, device, args.split)


if __name__ == "__main__":
    main()
