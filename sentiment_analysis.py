import math
import re
import ssl
from collections import Counter
from pathlib import Path

import nltk
import pandas as pd


# macOS python.org builds often lack root certs, which breaks nltk.download.
try:
    import certifi
    ssl._create_default_https_context = lambda *a, **k: ssl.create_default_context(cafile=certifi.where())
except ImportError:
    ssl._create_default_https_context = ssl._create_unverified_context

from nltk.corpus import wordnet
for _pkg in ("stopwords", "wordnet", "punkt", "punkt_tab",
        "averaged_perceptron_tagger_eng", "averaged_perceptron_tagger"):
    nltk.download(_pkg, quiet=True)
#lemmatizer = WordNetLemmatizer()
#english_stopwords = set(nltk.corpus.stopwords.words('english'))

"""CLEANING"""

def clean_text(text):
    # convert to lowercase
    text = text.lower()
    # remove s's with whitespace or at end of words
    text = re.sub(r"'s(?=\s|$)", "", text)
    # remove apostrophes
    text = re.sub(r"'", "", text)
    return text.strip()

def tokenize(cleaned_text):
    tokens = nltk.word_tokenize(cleaned_text)
    final_tokens = []
    for token in tokens:
        sub_tokens = re.findall(r'[0-9a-zA-Z]+', token)
        final_tokens.extend(sub_tokens)
    return final_tokens

def lemmatize(tokens, stopwords = {}):
    lemmatized_tokens = []
    lemmatizer = nltk.stem.WordNetLemmatizer()
    for token in tokens:
        pos_tag = nltk.pos_tag([token])[0][1]

        if pos_tag.startswith('J'):
            pos = wordnet.ADJ
        elif pos_tag.startswith('V'):
            pos = wordnet.VERB
        elif pos_tag.startswith('R'):
            pos = wordnet.ADV
        else:
            pos = wordnet.NOUN

        lemma = lemmatizer.lemmatize(token, pos)

        if lemma not in stopwords and len(lemma) >= 2:
            lemmatized_tokens.append(lemma)

    return lemmatized_tokens

def preprocess_text(text, stopwords = {}):
    # do not modify this function
    cleaned_text = clean_text(text)
    tokens = tokenize(cleaned_text)
    return lemmatize(tokens, stopwords)

"""
LOADING DATA
Each .txt is "sentence<TAB>label" with 1 = positive, 0 = negative.
Two files train the model (amazon + imdb); the third (yelp) is held out
for testing, so the score reflects how well the model generalizes to a
domain (restaurant reviews) it has never seen.
"""

DATA_DIR = Path(__file__).parent / "training-tools" / "sentiment_sent"


def load_dataset(path):
    """Read a labelled .txt into a DataFrame with columns: text, score."""
    # quoting=3 (QUOTE_NONE): reviews contain stray " characters that would
    # otherwise confuse the csv parser and swallow multiple lines.
    df = pd.read_csv(path, sep="\t", header=None, names=["text", "score"],
                     quoting=3, encoding="utf-8")
    return df.dropna().reset_index(drop=True)


"""
WORD --> SENTIMENT
Model: a Naive-Bayes-style log-odds table.

For every word w we estimate how much more likely it is to show up in a
positive sentence than in a negative one:

    log_odds(w)    = log P(w | positive) - log P(w | negative)
    p_positive(w)  = sigmoid(log_odds(w) + prior_log_odds)

A word with log_odds > 0 leans positive ("excellent"), < 0 leans negative
("waste"), ~0 is uninformative ("phone").
"""

# Negations flip meaning ("not good"), and the model only sees single words,
# so we KEEP them even though they are classic stopwords.
NEGATIONS = {"no", "not", "nor", "never", "nt", "cannot", "without"}


def default_stopwords():
    """NLTK English stopwords minus negations."""
    return set(nltk.corpus.stopwords.words("english")) - NEGATIONS


def sigmoid(x):
    """Squash a log-odds value to a 0-1 probability (overflow-safe)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def build_word_table(training_df, alpha=1.0, min_count=1, stopwords=None):
    """
    Learn the word table from a DataFrame with 'text' and 'score' columns.

    Parameters you can tune (and what happens when you do):

    alpha (Laplace smoothing strength, default 1.0)
        Pretend every word was seen `alpha` extra times in BOTH classes.
        - alpha -> 0 : trusts raw counts completely. A word seen once in a
          positive sentence and never in a negative one gets a huge log-odds
          (log(1/0) -> inf-ish), so rare words dominate and the model
          overfits the training set.
        - alpha larger (e.g. 2-5): rare words are pulled toward 0 (neutral),
          so only words with consistent evidence matter. Too large (e.g. 50+)
          flattens everything toward 0 and accuracy drops (underfitting).
        Typical sweet spot for datasets this small: 0.5 - 2.

    min_count (minimum sentences a word must appear in, default 1)
        - 1 : keep every word, including one-off typos and names (noisy).
        - 2-3 : drop very rare words; smaller table, usually slightly more
          robust on new data, but loses genuinely useful rare words
          ("flawless"). Very high values leave too few words to predict.

    stopwords (set of words to discard, default NLTK English minus negations)
        - empty set : every filler word ("the", "is") stays in; they are
          roughly neutral so they add noise but little harm.
        - bigger list : less noise, but remove sentiment-bearing words by
          accident (e.g. "very", "too", "not") and accuracy can drop.
    """
    if stopwords is None:
        stopwords = default_stopwords()

    pos_counts, neg_counts = Counter(), Counter()
    n_pos = n_neg = 0

    for text, score in zip(training_df["text"], training_df["score"]):
        # set(): count each word ONCE per sentence, so "good good good"
        # doesn't count three times as strongly as "good".
        words = set(preprocess_text(text, stopwords))
        if score == 1:
            n_pos += 1
            pos_counts.update(words)
        else:
            n_neg += 1
            neg_counts.update(words)

    # Prior: how common is positivity overall? With balanced data this is ~0.
    # With imbalanced data it nudges predictions toward the majority class.
    prior_log_odds = math.log(n_pos / n_neg)

    rows = []
    for w in set(pos_counts) | set(neg_counts):
        pc, nc = pos_counts[w], neg_counts[w]
        if pc + nc < min_count:
            continue
        # Smoothed probability that a positive / negative sentence contains w.
        # "+ 2*alpha" in the denominator because each word is a two-outcome
        # (present / absent) event, so smoothing adds alpha to both outcomes.
        p_w_pos = (pc + alpha) / (n_pos + 2 * alpha)
        p_w_neg = (nc + alpha) / (n_neg + 2 * alpha)
        log_odds = math.log(p_w_pos) - math.log(p_w_neg)
        rows.append({
            "word": w,
            "pos_count": pc,
            "neg_count": nc,
            "log_odds": log_odds,
            "p_positive": sigmoid(log_odds + prior_log_odds),
        })

    table = (pd.DataFrame(rows).set_index("word")
             .sort_values("log_odds", ascending=False))
    model = {
        "log_odds": table["log_odds"].to_dict(),
        "prior_log_odds": prior_log_odds,
        "stopwords": stopwords,
    }
    return table, model


def predict(tokens, model, threshold=0.5):
    """
    Return (label, p_positive) for an already-preprocessed token list.

    Sentence score = prior + sum of each known word's log-odds
    (the "naive" assumption: words contribute independently).
    Unseen words are ignored, so a sentence with no known words falls back
    to the prior alone.

    threshold (default 0.5)
        - raise it (e.g. 0.6): model must be more confident to say
          "positive" -> fewer false positives (precision up, recall down).
        - lower it (e.g. 0.4): more sentences labelled positive
          (recall up, precision down).
    """
    score = model["prior_log_odds"]
    for t in set(tokens):  # set(): same once-per-sentence rule as training
        score += model["log_odds"].get(t, 0.0)
    p_positive = sigmoid(score)
    return (1 if p_positive >= threshold else 0), p_positive


def evaluate(testing_df, model, threshold=0.5):
    """
    Predict every sentence in testing_df and report metrics.
    Positive (1) is treated as the "positive class" for precision/recall.

    accuracy  = (TP + TN) / (TP + TN + FP + FN)  overall fraction correct
    precision = TP / (TP + FP)  when we say positive, how often are we right?
    recall    = TP / (TP + FN)  of all truly positive, how many did we find?
    """
    tp = tn = fp = fn = 0
    for text, truth in zip(testing_df["text"], testing_df["score"]):
        label, _ = predict(preprocess_text(text, model["stopwords"]), model, threshold)
        if label == 1 and truth == 1:
            tp += 1
        elif label == 0 and truth == 0:
            tn += 1
        elif label == 1 and truth == 0:
            fp += 1
        else:
            fn += 1

    total = tp + tn + fp + fn
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


"""
WORD + SENTIMENT --> EMOTION
    - intensity
    - word + sentiment + probability --> fits emotion, or categorize it as its own
"""


if __name__ == "__main__":
    # 2 training sets, 1 test set
    train_df = pd.concat(
        [load_dataset(DATA_DIR / "amazon_cells_labelled.txt"),
         load_dataset(DATA_DIR / "imdb_labelled.txt")],
        ignore_index=True,
    )
    test_df = load_dataset(DATA_DIR / "yelp_labelled.txt")
    print(f"train: {len(train_df)} sentences | test: {len(test_df)} sentences")

    table, model = build_word_table(train_df, alpha=1.0, min_count=1)
    print(f"\nvocabulary size: {len(table)}")
    print("\nMost positive words:\n", table.head(10)[["pos_count", "neg_count", "log_odds"]])
    print("\nMost negative words:\n", table.tail(10)[["pos_count", "neg_count", "log_odds"]])

    metrics = evaluate(test_df, model)
    print("\nTest results on yelp_labelled.txt")
    for k in ("accuracy", "precision", "recall"):
        print(f"  {k:<9} {metrics[k]:.3f}")
    print(f"  confusion: TP={metrics['tp']} TN={metrics['tn']} "
          f"FP={metrics['fp']} FN={metrics['fn']}")

""" Metrics to focus on:
    - accuracy: overall fraction of sentences correctly classified
    - precision: when we say "positive", how often are we right?
    - recall: of all truly positive sentences, how many did we find?

    The model is trained on Amazon + IMDB reviews, then tested on Yelp reviews.
    If you want to see how well it generalizes to a domain it has never seen,
    look at the test set metrics. If you want to see how well it fits the
    training data, evaluate train_df instead of test_df.

    1. Have a gold dataset, which we already have
    2. Score the Baseline: set a number that the model must beat
    3. Adjust cutoffs for confidence score to see how it affects precision/recall
    for cutoff in [0.3,0.4,0.5,0.6,0.7]:
        keep labes where confidence score is above cutoff
        evaluate the model on the remaining sentences

    4. If baseline test is weak, train the model on pretrained DistillBERT or BERT, then evaluate on the test set. 
        calculate loss and see where Macro_F1_Dev stops improvin
    5. Compare methods on untouched test set

    Metrics to focus on:
        - macro F1 and see watch per class recall for non neutral emotions
        - Don't optimize accuracy
        - We store confidence_score so precision can be brought back later.


 """
