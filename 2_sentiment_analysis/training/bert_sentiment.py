"""
Fine-tune DistilBERT on the same splits as the Naive Bayes baseline.

    pip install torch transformers
    python3 2_sentiment_analysis/training/bert_sentiment.py

Trains on the amazon + imdb review sentences and tests on yelp (see sentiment_analysis.py), so the score says
how well the method works, not how well it reads Harry Potter. Uses raw text (no stopword removal or lemmatizing).
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
import paths  # noqa: E402  (puts 2_sentiment_analysis/ on sys.path for the import below)

import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup, set_seed)

from sentiment_analysis import (SEED, compute_metrics, cutoff_report,
                                format_metrics, load_splits)

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 128
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_FRACTION = 0.1
MAX_EPOCHS = 5
PATIENCE = 2


def batches(df, tokenizer, device, shuffle=False):
    order = torch.randperm(len(df)).tolist() if shuffle else list(range(len(df)))
    for i in range(0, len(order), BATCH_SIZE):
        rows = df.iloc[order[i:i + BATCH_SIZE]]
        batch = tokenizer(list(rows["text"]), truncation=True, max_length=MAX_LENGTH,
                          padding=True, return_tensors="pt")
        batch["labels"] = torch.tensor([int(x) for x in rows["score"]])
        yield batch.to(device)


@torch.no_grad()
def evaluate(model, df, tokenizer, device):
    """Return (metrics, p_positive per sentence)."""
    model.eval()
    probabilities = []
    for batch in batches(df, tokenizer, device):
        probabilities += model(**batch).logits.softmax(-1)[:, 1].tolist()
    pairs = [(int(p >= 0.5), int(t)) for p, t in zip(probabilities, df["score"])]
    metrics = compute_metrics(pairs.count((1, 1)), pairs.count((0, 0)),
                              pairs.count((1, 0)), pairs.count((0, 1)))
    return metrics, probabilities


def main():
    set_seed(SEED)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    train_df, dev_df, test_df = load_splits()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    steps = MAX_EPOCHS * -(-len(train_df) // BATCH_SIZE)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(WARMUP_FRACTION * steps), steps)

    best_f1, best_state, stale = -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch in batches(train_df, tokenizer, device, shuffle=True):
            loss = model(**batch).loss  # cross-entropy
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            n_batches += 1

        dev_f1 = evaluate(model, dev_df, tokenizer, device)[0]["macro_f1"]
        print(f"epoch {epoch}: loss {total_loss / n_batches:.3f} | dev macro F1 {dev_f1:.3f}")
        if dev_f1 > best_f1:
            best_f1, best_state, stale = dev_f1, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.save_pretrained(paths.SENTIMENT_MODEL)
    tokenizer.save_pretrained(paths.SENTIMENT_MODEL)
    metrics, probabilities = evaluate(model, dev_df, tokenizer, device)
    print("\ndev: ", format_metrics(metrics))
    print("\nConfidence cutoffs (dev):")
    print(cutoff_report(list(dev_df["score"]), probabilities)
          .to_string(index=False, float_format="%.3f"))
    print("\ntest:", format_metrics(evaluate(model, test_df, tokenizer, device)[0]))


if __name__ == "__main__":
    main()
