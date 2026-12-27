"""
paths.py - every folder and data file the pipeline scripts use, in one place.

Scripts in the numbered stage folders start with

    import sys
    from pathlib import Path
    sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
    from paths import ...

Importing this module also puts the stage folders on sys.path, so a script can import a helper that sits in
another folder of the same stage (for example `from emotion_common import EMOTIONS`) even though the folder names
start with a digit and cannot be imported as packages.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PREPROCESSING = ROOT / "1_preprocessing"
TONE = ROOT / "4_tone_analysis"
EMOTION = ROOT / "3_emotion_analysis"
SENTIMENT = ROOT / "2_sentiment_analysis"
OUTPUTS = ROOT / "5_output_analysis_and_visuals"

# stage 1: the sentence tables (books and movies share one layout)
BOOK_SENTENCES = PREPROCESSING / "output" / "harrypotter_book_sentences.csv"
MOVIE_SENTENCES = PREPROCESSING / "output" / "harrypotter_movie_sentences.csv"
ALL_SENTENCES = PREPROCESSING / "output" / "harrypotter_all_sentences.csv"
SCENE_MATCHES = PREPROCESSING / "output" / "harrypotter_scene_matches.csv"

# stage 3: emotion
GOEMOTIONS = EMOTION / "training" / "goemotions"
EMOTION_MODEL = ROOT / "models" / "emotion_distilbert"             # fine-tuned DistilBERT (git-ignored, ~270 MB)
EMOLIT_MODEL = ROOT / "models" / "emolit_distilbert"                # the same model trained further on EmoLit (38 emotions)
GOLD_LABELS = EMOTION / "labels"                                   # hand labels and every model's scores on them
GOLD_FILE = GOLD_LABELS / "emotion_labels_done.csv"                # the Harry Potter hand labels (to be made)
EMOTION_OUT = EMOTION / "output"
EMOTION_PROGRESS = EMOTION_OUT / "progress"                        # label_all.py saves here so a run can resume
SENTENCES_WITH_EMOTIONS = EMOTION_OUT / "harrypotter_sentences_with_emotions.csv"

# stage 2: sentiment
SENTIMENT_DATA = SENTIMENT / "training" / "data" / "sentiment_sent"
SENTIMENT_MODEL = ROOT / "models" / "sentiment_distilbert"        # saved by bert_sentiment.py (git-ignored)
SENTIMENT_FICTION_MODEL = ROOT / "models" / "sentiment_fiction"  # SST-2 model trained further on novels (git-ignored)
SENTIMENT_HP_MODEL = ROOT / "models" / "sentiment_harrypotter"    # and then on Harry Potter lines labelled by EmoLit (git-ignored)
SENTIMENT_OUT = SENTIMENT / "output"

# stage 5: results
CHARTS = OUTPUTS / "charts"
COMPATIBILITY = OUTPUTS / "compatibility"

# the seven books, in order, and the film(s) made from each (Deathly Hallows is two films)
STORIES = {
    1: "Sorcerer’s Stone", 2: "Chamber of Secrets", 3: "Prisoner of Azkaban", 4: "Goblet of Fire",
    5: "Order of the Phoenix", 6: "Half-Blood Prince", 7: "Deathly Hallows",
}

for _folder in (EMOTION, SENTIMENT, OUTPUTS):
    if str(_folder) not in sys.path:
        sys.path.insert(0, str(_folder))


def spoken_text(sentence):
    """The words inside the quote marks of a book dialogue row, without the dialogue tag. Text with no quote marks
    (movie lines) comes back unchanged."""
    import re
    quotes = re.findall(r"“([^“”]*)", sentence)
    return " ".join(q.strip() for q in quotes).strip() or sentence


def end_quote(text):
    """A spoken line that ends in a comma ends in a full stop instead. Books write “Coming,” said Fred where a script
    writes Coming. and EmoLit finds a feeling more often after the comma."""
    import re
    return re.sub(r",\s*$", ".", text)


def read_sentences(path=ALL_SENTENCES):
    """Read a sentence table written by stage 1 (utf-8-sig, everything as text)."""
    import pandas as pd
    if not Path(path).exists():
        sys.exit(f"{path} not found. Build it first:  python3 1_preprocessing/build_combined_dataset.py")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
