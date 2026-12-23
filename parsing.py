import re
from pathlib import Path
import pandas as pd
import spacy
import pymupdf

books = {
    #Title,
    "books/The_Hunger_Games.pdf": ("The Hunger Games"),
    "books/Catching_Fire.pdf": ("Catching Fire"),
    "books/Mockingjay.pdf": ("Mockingjay")
}

movies = {
    "scripts/The_Hunger_Games_Movie.pdf": ("The Hunger Games"),
    "scripts/Catching_Fire_Movie.pdf": ("Catching Fire")
    

}

def get_text(pdf):
    doc = pymupdf.open(pdf)
    pages = [page.get_text() for page in doc]
    #Each book is currently a list of pages
    return pages

def get_source(pdf):
    """From the pdf if book, then source = book else movie """
    pass

def get_booktitle(pdf):
    """Whatever the name of the dataset is minus book or movie"""
    pass

def get_chapter(pdf):
    #current_chapter = 0
    #if text_font_size = whatever:
    #current_chapter += 1
    #how to handle epilogues or prologues
    pass

def get_sequence_num(pdf):
    #current_num = 0
    #for each sentence in each page:
        #current_num += 1
    pass

def get_sentence(pdf):
    """Adds each sentence to database with 
    Necessary information"""
    pass

def get_type(sentence):
    """If quotations then dialogue else narration"""
    pass

def get_pov_character(pdf):
    """if source == book, pov = katniss else...."""
    pass

# scene_id 
# cross_reference_id			
# speaker	
# Topic	
# emotion	
# tone	
# intensity 	
# method	
# confidence_score	

## 2D List. Each page has every sentence on that page
## [[sentence]] book[0] = page book[0][0] = sentence
## re.sub()
BASE_DIR = Path(__file__).resolve().parent

# Books are read from the CSVs that pdf_to_sentences.py makes, movie scripts from those of script_to_sentences.py.
SOURCES = [
    {"path": BASE_DIR / "books" / "The_Hunger_Games_sentences.csv", "book_title": "The Hunger Games", "source": "book"},
    {"path": BASE_DIR / "books" / "Catching_Fire_sentences.csv", "book_title": "Catching Fire", "source": "book"},
    {"path": BASE_DIR / "books" / "Mockingjay_sentences.csv", "book_title": "Mockingjay", "source": "book"},
    {"path": BASE_DIR / "scripts" / "The_Hunger_Games_Movie_sentences.csv", "book_title": "The Hunger Games", "source": "movie"},
    {"path": BASE_DIR / "scripts" / "Catching_Fire_Movie_sentences.csv", "book_title": "Catching Fire", "source": "movie"},
    {"path": BASE_DIR / "scripts" / "Mockingjay_Part_1_Movie_sentences.csv", "book_title": "Mockingjay", "source": "movie", "part": "Part 1"},
    {"path": BASE_DIR / "scripts" / "Mockingjay_Part_2_Movie_sentences.csv", "book_title": "Mockingjay", "source": "movie", "part": "Part 2"},
]

nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])  # only need sentence boundaries

# --- book patterns ---
MARKER_RE = re.compile(r"^(?:Chapter (\d+)|Prologue|Epilogue)\.$")  # marker rows in the book CSVs
QUOTE_RE = re.compile(r'([“"][^”"]{0,1500}[”"])')  # straight or curly double quotes


def split_sentences(texts):
    """Sentence-split many texts in one pass (far faster than one nlp() call each)."""
    for doc in nlp.pipe(texts, batch_size=256):
        yield [s.text.strip() for s in doc.sents if re.search(r"\w", s.text)]


# ---- books ----
def load_chapters(csv_path):
    """Book CSV from pdf_to_sentences.py -> [(chapter_num, label, text), ...]."""
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} not found. Make it first:  python3 pdf_to_sentences.py books/<book>.pdf")
    chapters, last_num = [], 0
    for text in pd.read_csv(csv_path, keep_default_na=False)["text"]:
        m = MARKER_RE.match(text)
        if m:
            label = text.rstrip(".")
            if label == "Prologue":
                num = 0
            elif label == "Epilogue":
                num = last_num + 1
            else:
                num = last_num = int(m.group(1))
            chapters.append((num, label, []))
        elif chapters:
            chapters[-1][2].append(text)
    if not chapters:
        raise SystemExit(f"{csv_path} has no chapter rows, so there is nothing to load.")
    return [(num, label, " ".join(sents)) for num, label, sents in chapters]


def split_dialogue(text):
    """Cut a chapter into ('dialogue' | 'narration', text) pieces, in reading order."""
    pieces = []
    for part in QUOTE_RE.split(text):
        if not re.search(r"\w", part):
            continue
        if QUOTE_RE.fullmatch(part):
            pieces.append(("dialogue", part.strip('“”" ')))
        else:
            pieces.append(("narration", part.strip()))
    return pieces


def parse_book(chapters, cfg):
    rows = []
    for num, label, text in chapters:
        pieces = split_dialogue(text)
        if not pieces:
            continue
        kinds, texts = zip(*pieces)
        for kind, sents in zip(kinds, split_sentences(texts)):
            for sent in sents:
                rows.append({
                    "source": cfg["source"],
                    "book_title": cfg["book_title"],
                    "chapter": label,
                    "chapter_num": num,
                    "scene_id": num,  # one "scene" per chapter for now
                    "type": kind,
                    "speaker": None,  # TODO: attribute book dialogue
                    "pov_character": "Katniss",
                    "sentence": sent,
                })
    return rows


# ---- movie scripts ----
def parse_script(script, cfg):
    """Movie CSV from script_to_sentences.py -> rows. Types: dialogue, stage_direction, scene_heading,
    parenthetical (how a line is said), transition and sound (Mockingjay only). Mockingjay is two films, so its
    "chapter" says Part 1 or Part 2; its scene_id is empty because the transcripts don't mark scenes."""
    return [{
        "source": cfg["source"],
        "book_title": cfg["book_title"],
        "chapter": cfg.get("part"),
        "chapter_num": None,
        "scene_id": row.scene_id if row.scene_id != "" else None,
        "type": row.type,
        "speaker": row.speaker or None,
        "pov_character": None,
        "sentence": row.text,
    } for row in script.itertuples()]


def build_dataset(sources=SOURCES):
    frames = []
    loaded_pages = {}  # books: list of chapters, movies: table of script sentences
    for cfg in sources:
        path = Path(cfg["path"])
        if cfg["source"] == "book":
            pages = load_chapters(path)
        else:
            if not path.exists():
                raise SystemExit(f"{path} not found. Make it first:  python3 script_to_sentences.py")
            pages = pd.read_csv(path, keep_default_na=False)
        loaded_pages[(cfg["book_title"], cfg["source"])] = pages
        parser = parse_book if cfg["source"] == "book" else parse_script
        frames.append(pd.DataFrame(parser(pages, cfg)))
    df = pd.concat(frames, ignore_index=True)
    df["scene_id"] = df["scene_id"].astype("Int64")  # whole numbers, even though some are empty
    df["sequence_num"] = df.groupby(["book_title", "source"]).cumcount() + 1
    df.insert(0, "sentence_id", range(1, len(df) + 1))
    return df, loaded_pages


if __name__ == "__main__":
    df, loaded_pages = build_dataset()
    out_dir = BASE_DIR / "data"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "sentences.csv", index=False)
    # one file per book and per movie as well (utf-8-sig so Excel shows curly quotes correctly)
    for (title, source), part in df.groupby(["book_title", "source"]):
        part.to_csv(out_dir / f"{title.replace(' ', '_')}_{source}.csv", index=False, encoding="utf-8-sig")
    print(df.groupby(["book_title", "source", "type"]).size())
    print(df.groupby(["book_title", "source"])["chapter_num"].nunique())
