"""
Teach the sentiment model (SST-2, movie reviews) to read fiction, with three answers: negative, neutral, positive.

    python3 2_sentiment_analysis/training/finetune_fiction_sentiment.py path/to/emolit --trial   # time estimate, saves nothing
    python3 2_sentiment_analysis/training/finetune_fiction_sentiment.py path/to/emolit

path/to/emolit is the unzipped https://zenodo.org/record/7883954. Its sentences come from novels and have 38 emotion scores,
mostly set by a machine. A sentence is positive or negative by its strongest feeling, and neutral if none reaches 0.5
(surprise, curiosity, confusion and doubt take no side, so alone they count as neutral). The best epoch is chosen on
val.tsv. Hand labels are never used here: test with validation/test_fiction_sentiment.py.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from paths import EMOTION, SENTIMENT_FICTION_MODEL as OUT

sys.path[:0] = [str(EMOTION / "training"), str(EMOTION / "validation")]
from combine_emolit import TO7
from train_emolit_model import batches, encode, load

START = "distilbert-base-uncased-finetuned-sst-2-english"
SIDES = ["negative", "neutral", "positive"]
SIDE = {"joy": "positive", "sadness": "negative", "anger": "negative", "fear": "negative", "disgust": "negative",
        "surprise": "neutral", "neutral": "neutral"}
SEED, ROWS, VAL_ROWS, EPOCHS, LEARNING_RATE = 42, 40_000, 3000, 2, 3e-5
TRIAL_ROWS = 2560


def sides(scores, names):
    """38 emotion scores per row -> 0 negative, 1 neutral, 2 positive."""
    top = {s: scores[:, [SIDE[TO7[n]] == s for n in names]].max(1) for s in ("negative", "positive")}
    return np.where(np.maximum(top["negative"], top["positive"]) < 0.5, 1, np.where(top["positive"] >= top["negative"], 2, 0))


def sample(folder, name, rows):
    """A random part of the file (val and tst are not in random order)."""
    texts, scores, names = load(folder, name)
    pick = np.random.default_rng(SEED).permutation(len(texts))[:rows]
    return [texts[i] for i in pick], sides(scores[pick], names)


@torch.no_grad()
def predict(model, tokenizer, texts, device):
    model.eval()
    order, out = np.argsort([len(t) for t in texts]), np.zeros((len(texts), model.config.num_labels), "float32")
    for i in range(0, len(texts), 64):
        rows = order[i:i + 64]
        out[rows] = model(**encode(tokenizer, [texts[j] for j in rows], device)).logits.softmax(-1).cpu().numpy()
    return out


def macro_f1(guess, truth):
    return float(np.mean([2 * ((guess == k) & (truth == k)).sum() / max((guess == k).sum() + (truth == k).sum(), 1) for k in range(3)]))


def train(start_model, out, texts, target, val_texts, val_truth, epochs, full_rows=None):
    """target: class numbers, or one probability per class. full_rows: only time a small run and save nothing."""
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(start_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        start_model, num_labels=3, id2label=dict(enumerate(SIDES)), label2id={s: i for i, s in enumerate(SIDES)},
        ignore_mismatched_sizes=True).to(device)
    steps = epochs * -(-len(texts) // 32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    best = -1.0
    for epoch in range(1, epochs + 1):
        model.train()
        start, total, todo = time.time(), 0.0, batches(texts, epoch)
        for n, rows in enumerate(todo, 1):
            logits = model(**encode(tokenizer, [texts[j] for j in rows], device)).logits
            loss = torch.nn.functional.cross_entropy(logits, torch.from_numpy(target[rows]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if n % 20 == 0:
                total += loss.item()
            if n % 200 == 0:
                print(f"  epoch {epoch}, batch {n} of {len(todo)}: loss {total / (n // 20):.3f} | {time.time() - start:.0f}s", flush=True)
        seconds = time.time() - start
        guess = predict(model, tokenizer, val_texts, device).argmax(1)
        f1 = macro_f1(guess, val_truth)
        print(f"epoch {epoch}: {seconds / 60:.1f} min | val right {(guess == val_truth).mean():.1%}, macro F1 {f1:.3f}", flush=True)
        if full_rows:
            print(f"Full training: about {seconds * full_rows / len(texts) / 60:.0f} minutes per epoch, {EPOCHS} epochs")
        elif f1 > best:
            best = f1
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
    if not full_rows:
        print(f"saved the best epoch to {out} (val macro F1 {best:.3f})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--trial", action="store_true", help="small, quick run; saves nothing")
    args = parser.parse_args()
    texts, truth = sample(args.folder, "trn.tsv", TRIAL_ROWS if args.trial else ROWS)
    val_texts, val_truth = sample(args.folder, "val.tsv", 500 if args.trial else VAL_ROWS)
    train(START, OUT, texts, truth, val_texts, val_truth, 1 if args.trial else EPOCHS, ROWS if args.trial else None)


if __name__ == "__main__":
    main()
