import re
import string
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

THG_Book = get_text("C:/Users/anushkabhandarkar/Documents/News Sentiment Analysis/Tone_Analysis/books/The_Hunger_Games.pdf")
CF_Book = get_text("C:/Users/anushkabhandarkar/Documents/News Sentiment Analysis/Tone_Analysis/books/Catching_Fire.pdf")
MJ_Book = get_text("C:/Users/anushkabhandarkar/Documents/News Sentiment Analysis/Tone_Analysis/books/Mockingjay.pdf")

THG_Movie = get_text("C:/Users/anushkabhandarkar/Documents/News Sentiment Analysis/Tone_Analysis/scripts/The_Hunger_Games_Movie.pdf")
CF_Movie = get_text("C:/Users/anushkabhandarkar/Documents/News Sentiment Analysis/Tone_Analysis/scripts/Catching_Fire_Movie.pdf")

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

SOURCES = [
    # maybe a skip pages function to skip the first few pages of each book and movie script?
    {"path": "books/The_Hunger_Games.pdf", "book_title": "The Hunger Games", "source": "book"},
    {"path": "books/Catching_Fire.pdf", "book_title": "Catching Fire", "source": "book"},
    {"path": "books/Mockingjay.pdf", "book_title": "Mockingjay", "source": "book"},
    {"path": "scripts/The_Hunger_Games_Movie.pdf", "book_title": "The Hunger Games", "source": "movie"},
    {"path": "scripts/Catching_Fire_Movie.pdf", "book_title": "Catching Fire", "source": "movie"},
]

nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])  # only need sentence boundaries

# --- book patterns (tune once you've looked at your PDFs' raw text) ---
HEADING_RE = re.compile(r"^\s*(chapter\s+\d{1,2}|\d{1,2}|prologue|epilogue)\s*$", re.I)
NOISE_RE = re.compile(r"^\s*(part\s+[ivx\d]+|\d{1,4})\s*$", re.I)  # "PART II", stray page numbers
QUOTE_RE = re.compile(r'([“"][^”"]{0,1500}[”"])')  # straight or curly double quotes

# --- screenplay patterns ---
SCENE_RE = re.compile(r"^\s*(\d+\s+)?(INT|EXT)\b")
CUE_RE = re.compile(r"^[A-Z][A-Z0-9 .'’\-]{1,30}(\s*\([A-Za-z.' ’]+\))?$")  # KATNISS / KATNISS (V.O.)
CUE_SUFFIX_RE = re.compile(r"\s*\(.*?\)$")
PAREN_RE = re.compile(r"^\(.*\)$")  # (whispering) - free "tone" labels
SKIP_RE = re.compile(r"^\d+\.?$|^\(?(CONTINUED|MORE)\)?:?$|^(FADE|CUT|DISSOLVE|SMASH CUT)\b[A-Z .:]*$")


def clean(text):
    """Fix PDF artifacts: soft hyphens, words split across lines, line breaks mid-sentence."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(texts):
    """Sentence-split many texts in one pass (far faster than one nlp() call each)."""
    for doc in nlp.pipe(texts, batch_size=256):
        yield [s.text.strip() for s in doc.sents if re.search(r"\w", s.text)]


# ---- books ----
def parse_heading(line, last_num):
    """Return (chapter_num, label) if this line starts a chapter, else None."""
    m = HEADING_RE.match(line)
    if not m:
        return None
    word = m.group(1).lower()
    if word == "prologue":
        return 0, "Prologue"
    if word == "epilogue":
        return last_num + 1, "Epilogue"
    num = int(re.sub(r"\D", "", word))
    if num == last_num + 1:  # only accept the NEXT number so page numbers don't trigger it
        return num, f"Chapter {num}"
    return None


def split_chapters(pages):
    """Book pages -> [(chapter_num, label, clean_text), ...]. Front matter is dropped."""
    chapters, last_num = [], 0
    current = (None, "Front matter", [])
    for line in "\n".join(pages).splitlines():
        heading = parse_heading(line, last_num)
        if heading:
            chapters.append(current)
            num, label = heading
            if label != "Prologue":
                last_num = num
            current = (num, label, [])
        elif not NOISE_RE.match(line):
            current[2].append(line)
    chapters.append(current)
    return [(n, lab, clean("\n".join(lines))) for n, lab, lines in chapters if n is not None]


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


def parse_book(pages, cfg):
    rows = []
    for num, label, text in split_chapters(pages):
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
def script_blocks(pages):
    """Screenplay pages -> [(scene_id, type, speaker, text), ...]."""
    blocks, buf = [], []
    scene_id, kind, speaker = 0, "narration", None

    def flush():
        if buf:
            blocks.append((scene_id, kind, speaker, " ".join(buf)))
            buf.clear()

    for raw in "\n".join(pages).splitlines():
        line = raw.strip()
        if SKIP_RE.match(line) or PAREN_RE.match(line):
            continue
        if not line:
            flush()
            kind, speaker = "narration", None
        elif SCENE_RE.match(line):
            flush()
            scene_id += 1
            kind, speaker = "narration", None
        elif CUE_RE.match(line):
            flush()
            kind, speaker = "dialogue", string.capwords(CUE_SUFFIX_RE.sub("", line))
        else:
            buf.append(line)
    flush()
    return blocks


def parse_script(pages, cfg):
    blocks = script_blocks(pages)
    rows = []
    for (scene_id, kind, speaker, _), sents in zip(blocks, split_sentences([b[3] for b in blocks])):
        for sent in sents:
            rows.append({
                "source": cfg["source"],
                "book_title": cfg["book_title"],
                "chapter": None,
                "chapter_num": None,
                "scene_id": scene_id,
                "type": kind,
                "speaker": speaker,
                "pov_character": None,
                "sentence": sent,
            })
    return rows



def build_dataset(sources=SOURCES):
    frames = []
    for cfg in sources:
        pages = get_text(cfg["path"])[cfg.get("skip_pages", 0):]  # uses YOUR get_text
        parser = parse_book if cfg["source"] == "book" else parse_script
        frames.append(pd.DataFrame(parser(pages, cfg)))
    df = pd.concat(frames, ignore_index=True)
    df["sequence_num"] = df.groupby(["book_title", "source"]).cumcount() + 1
    df.insert(0, "sentence_id", range(1, len(df) + 1))
    return df


if __name__ == "__main__":
    df = build_dataset()
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/sentences.csv", index=False)
    print(df.groupby(["book_title", "source", "type"]).size())
    print(df.groupby(["book_title", "source"])["chapter_num"].nunique())
