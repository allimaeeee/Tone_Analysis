"""
Teach our DistilBERT (already trained on GoEmotions' Reddit comments) EmoLit's 38 emotions from old novels.

    python3 3_emotion_analysis/training/train_emolit_model.py path/to/emolit --trial   # quick check and time estimate
    python3 3_emotion_analysis/training/train_emolit_model.py path/to/emolit           # full training; run again to resume

path/to/emolit is the unzipped https://zenodo.org/record/7883954 (trn.tsv, val.tsv). A sentence can have several emotions.
The best epoch is chosen on EmoLit's val.tsv. Hand labels are never used here: test with validation/test_emolit_models.py.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from paths import EMOLIT_MODEL as OUT, EMOTION_MODEL

SEED, MAX_LENGTH, BATCH_SIZE, EPOCHS = 42, 64, 32, 2
LEARNING_RATE, WEIGHT_DECAY, WARMUP_FRACTION = 3e-5, 0.01, 0.06
TRIAL_ROWS = 9600


def load(folder, name):
    df = pd.read_csv(Path(folder) / name, sep="\t", quoting=3)
    return df["text"].str.replace("’", "'").tolist(), df[df.columns[2:]].to_numpy("float32"), list(df.columns[2:])


def macro_f1(probabilities, truth):
    guess, truth = probabilities >= 0.5, truth > 0.5
    return float(np.mean(2 * (guess & truth).sum(0) / np.maximum(guess.sum(0) + truth.sum(0), 1)))


def batches(texts, epoch):
    """Random order, but sentences of similar length go together (less padding, so faster)."""
    rng = np.random.default_rng(SEED + epoch)
    order, size = rng.permutation(len(texts)), BATCH_SIZE * 50
    out = []
    for i in range(0, len(order), size):
        chunk = sorted(order[i:i + size], key=lambda j: len(texts[j]))
        out += [chunk[k:k + BATCH_SIZE] for k in range(0, len(chunk), BATCH_SIZE)]
    return [out[i] for i in rng.permutation(len(out))]


def encode(tokenizer, texts, device):
    return tokenizer(texts, truncation=True, max_length=MAX_LENGTH, padding=True, pad_to_multiple_of=16, return_tensors="pt").to(device)


@torch.no_grad()
def predict(model, tokenizer, texts, device):
    model.eval()
    order, out = np.argsort([len(t) for t in texts]), np.zeros((len(texts), model.config.num_labels), "float32")
    for i in range(0, len(texts), 64):
        rows = order[i:i + 64]
        out[rows] = model(**encode(tokenizer, [texts[j] for j in rows], device)).logits.sigmoid().cpu().numpy()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--trial", action="store_true", help="small, quick run; saves nothing")
    args = parser.parse_args()
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    texts, target, names = load(args.folder, "trn.tsv")
    val_texts, val_target, _ = load(args.folder, "val.tsv")
    full, epochs = len(texts), EPOCHS
    if args.trial:
        texts, target, val_texts, val_target, epochs = texts[:TRIAL_ROWS], target[:TRIAL_ROWS], val_texts[:1500], val_target[:1500], 1

    tokenizer = AutoTokenizer.from_pretrained(EMOTION_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        EMOTION_MODEL, num_labels=len(names), id2label=dict(enumerate(names)), label2id={n: i for i, n in enumerate(names)},
        problem_type="multi_label_classification", ignore_mismatched_sizes=True).to(device)
    steps = epochs * -(-len(texts) // BATCH_SIZE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(WARMUP_FRACTION * steps), steps)
    # the targets are EmoLit's scores from 0 to 1, not just yes or no
    loss_function = torch.nn.BCEWithLogitsLoss()

    progress, first, best = OUT / "progress.pt", 1, -1.0
    if progress.exists() and not args.trial:
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        first, best = saved["epoch"] + 1, saved["best"]
        print(f"resuming at epoch {first}")
    for epoch in range(first, epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        todo = batches(texts, epoch)
        for n, rows in enumerate(todo, 1):
            loss = loss_function(model(**encode(tokenizer, [texts[j] for j in rows], device)).logits, torch.from_numpy(target[rows]).to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            if n % 100 == 0:
                total += loss.item()
            if n % 1000 == 0:
                print(f"  epoch {epoch}, batch {n} of {len(todo)}: loss {total / (n // 100):.3f} | {time.time() - start:.0f}s", flush=True)
        seconds = time.time() - start
        f1 = macro_f1(predict(model, tokenizer, val_texts, device), val_target)
        print(f"epoch {epoch}: training {seconds / 60:.1f} min | val macro F1 {f1:.3f}", flush=True)
        if args.trial:
            print(f"Full training: about {seconds * full / len(texts) / 60:.0f} minutes per epoch, {EPOCHS} epochs")
            return
        OUT.mkdir(parents=True, exist_ok=True)
        if f1 > best:
            best = f1
            model.save_pretrained(OUT)
            tokenizer.save_pretrained(OUT)
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), epoch=epoch, best=best), progress)
    print(f"saved the best epoch to {OUT} (val macro F1 {best:.3f})")


if __name__ == "__main__":
    main()
