"""
harrypotter_scripts_to_sentences.py - split the Harry Potter movie screenplays (scripts/*.pdf) into one sentence
CSV, in the same layout as books/harrypotter_to_sentences.py so the book and movie tables can be stacked.

    python3 1_preprocessing/harrypotter_scripts_to_sentences.py
    python3 1_preprocessing/harrypotter_scripts_to_sentences.py --films 2 3      (only some films, handy for testing)
    python3 1_preprocessing/harrypotter_scripts_to_sentences.py --per-film       (also one CSV per film)

Writes 1_preprocessing/output/harrypotter_movie_sentences.csv (utf-8-sig so Excel shows curly quotes correctly).

Needs: pip install pymupdf spacy pandas ; python -m spacy download en_core_web_sm ; tesseract (brew install tesseract)

The eight PDFs are eight films (Deathly Hallows is two). Five are clean text. Three need OCR: Sorcerer's Stone and
Goblet of Fire are scans with a poor built-in text layer, and Order of the Phoenix has a broken font encoding, so
its text layer is gibberish. Those pages are rendered and read with tesseract; the result is cached in
1_preprocessing/raw/scripts/ocr_cache/ so a second run is fast. Delete that folder to redo the OCR.

How a screenplay is read - by how far each line is indented (the three most common indents of each script are
found automatically, because they differ a little from film to film):
    left-most   stage direction, and scene headings (INT. / EXT. ...)
    middle      dialogue
    right       the name of the character who speaks next, e.g. "HARRY" or "SNAPE (V.O.)"
    in between  (parentheticals) how a line is said
    far right   transitions (CUT TO: ...)
Scene numbers in the margins, (CONTINUED) / (MORE) markers, page headers and revision stars are dropped.

Columns (same as the book file; for movies the chapter columns hold the scene):
    chapter = "Scene N", chapter_num = N, chapter_title = the scene heading (INT. GREAT HALL - NIGHT)
    book_num / book_title = which film. The two Deathly Hallows films share book_num 7 and have "Part 1" / "Part 2"
    in book_title. sequence_num restarts at 1 in every film. subsection is not used for movies.
    type: dialogue, stage_direction, scene_heading, parenthetical, transition
    speaker: set for dialogue (and its parentheticals); voice: V.O. / O.S. / O.C. when the script says so.
Columns that need labeling or the book data (characters_involved, emotions, tone, intensity, method,
confidence_score, cross_reference_id, alignment) are written empty.
"""
import argparse
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

try:
    import pymupdf
except ImportError:  # older PyMuPDF installs expose it as "fitz"
    import fitz as pymupdf

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw" / "scripts"
CACHE = RAW / "ocr_cache"
OCR_DPI = 200

# file name, film number (= the book it is based on), title, needs OCR
FILMS = [
    ("harry-potter-and-the-sorcerers-stone-2001.pdf", 1, "Harry Potter and the Sorcerer’s Stone", True),
    ("harry-potter-and-the-chamber-of-secrets-2002.pdf", 2, "Harry Potter and the Chamber of Secrets", False),
    ("harry-potter-and-the-prisoner-of-azkaban-2004.pdf", 3, "Harry Potter and the Prisoner of Azkaban", False),
    ("harry-potter-and-the-goblet-of-fire-2005.pdf", 4, "Harry Potter and the Goblet of Fire", True),
    ("harry-potter-and-the-order-of-the-phoenix-2007.pdf", 5, "Harry Potter and the Order of the Phoenix", True),
    ("harry-potter-and-the-half-blood-prince-2009.pdf", 6, "Harry Potter and the Half-Blood Prince", False),
    ("harry-potter-and-the-deathly-hallows-part-1-2010.pdf", 7, "Harry Potter and the Deathly Hallows - Part 1", False),
    ("harry-potter-and-the-deathly-hollows-part-2-2011.pdf", 7, "Harry Potter and the Deathly Hallows - Part 2", False),
]

# Scanned films drift sideways from page to page, so every page is shifted to fit that film's reference indents
# (action, dialogue, speaker) before its lines are classified. Phoenix is stable but is aligned the same way.
OCR_INDENTS = {
    "harry-potter-and-the-sorcerers-stone-2001.pdf": (124, 190, 260),
    "harry-potter-and-the-goblet-of-fire-2005.pdf": (132, 194, 282),
    "harry-potter-and-the-order-of-the-phoenix-2007.pdf": (90, 162, 234),
}

COLUMNS = [
    "sentence_id", "source", "book_title", "book_num", "pdf_page", "chapter", "chapter_num", "chapter_title",
    "subsection", "sequence_num", "sentence", "type", "speaker", "voice", "characters_involved",
    "primary_emotion", "secondary_emotions", "tone", "intensity", "method", "confidence_score",
    "cross_reference_id", "alignment",
]

HEADING_RE = re.compile(r"^(?:[A-Z]?\d+[A-Z]{0,2}\.?\s+)?((?:INT|EXT|INT\.?\s*/\s*EXT|EXT\.?\s*/\s*INT|I/E)[\.\s/].*)$", re.I)
SCENE_NUM_RE = re.compile(r"^\(?[A-Z]{0,2}\d{1,3}[A-Z]{0,2}\.?\)?$|^[*\-–—.°~|]+$")  # margin scene / page numbers, stars
CONTINUED_RE = re.compile(r"^\(?(CONTINUED|CONT’?D?|MORE)\)?:?\s*(\(\d+\))?$|^CONTINUED:?\s*\(?\d*\)?$", re.I)
HEADER_RE = re.compile(r"Rev\.|Revision|Shooting Draft|Blue Revision|Pink Revision|Yellow Revision|Green Revision|"
                       r"^\s*(?:HARRY POTTER|THE (?:CHAMBER|PRISONER))\b.*[-–]\s*\w*\.?", re.I)
TRANSITION_RE = re.compile(r"^(?:[A-Z][A-Z .'\-]*\bTO:?|FADE (?:IN|OUT)\.?:?|FADE TO [A-Z ]+:?|CUT TO\b.*|SMASH CUT.*|"
                           r"DISSOLVE.*|MATCH CUT.*|THE END\.?)$")
VOICE_RE = re.compile(r"\((V\.?O\.?|O\.?S\.?|O\.?C\.?|CONT[’']?D\.?|MORE)\)", re.I)
MC_FIX = re.compile(r"\bMc([a-z])")


# ---------------------------------------------------------------- text lines of every page
def clean_page_lines(page):
    """[(x0, y0, text)] of one text-layer page."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        for ln in block.get("lines", []):
            text = "".join(s["text"] for s in ln["spans"]).strip()
            if text:
                lines.append((ln["bbox"][0], ln["bbox"][1], text))
    return lines


def ocr_page_tsv(pdf_path, page_no):
    """tesseract TSV of one page (cached)."""
    cache = CACHE / pdf_path.stem / f"page_{page_no + 1:04d}.tsv"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    doc = pymupdf.open(str(pdf_path))
    png = doc[page_no].get_pixmap(dpi=OCR_DPI).tobytes("png")
    doc.close()
    res = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "4", "tsv"], input=png, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"tesseract failed on page {page_no + 1} of {pdf_path.name}: {res.stderr.decode()[:200]}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(res.stdout.decode("utf-8"), encoding="utf-8")
    return res.stdout.decode("utf-8")


def ocr_page_lines(tsv):
    """TSV -> [(x0, y0, text)] in points. A text line is cut where words are far apart (margin numbers)."""
    scale = OCR_DPI / 72
    rows = {}
    for rec in tsv.splitlines()[1:]:
        f = rec.split("\t")
        if len(f) < 12 or f[0] != "5" or not f[11].strip() or float(f[10]) < 0:
            continue
        key = (f[2], f[3], f[4])
        rows.setdefault(key, []).append((int(f[6]) / scale, int(f[7]) / scale, (int(f[6]) + int(f[8])) / scale, f[11].strip()))
    lines = []
    for words in rows.values():
        words.sort()
        seg = [words[0]]
        for w in words[1:]:
            if w[0] - seg[-1][2] > 30:  # a gap of 30+ points = another column
                lines.append((seg[0][0], min(s[1] for s in seg), " ".join(s[3] for s in seg)))
                seg = []
            seg.append(w)
        lines.append((seg[0][0], min(s[1] for s in seg), " ".join(s[3] for s in seg)))
    return lines


def read_film_lines(pdf_path, needs_ocr):
    """[[(x0, y0, text), ...] per page]."""
    doc = pymupdf.open(str(pdf_path))
    n = len(doc)
    if not needs_ocr:
        pages = [clean_page_lines(p) for p in doc]
        doc.close()
        return pages
    doc.close()
    todo = [i for i in range(n) if not (CACHE / pdf_path.stem / f"page_{i + 1:04d}.tsv").exists()]
    if todo:
        print(f"   OCR of {len(todo)} pages with tesseract ...", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        tsvs = list(pool.map(lambda i: ocr_page_tsv(pdf_path, i), range(n)))
    return [ocr_page_lines(t) for t in tsvs]


# ---------------------------------------------------------------- classify lines
def find_indents(pages):
    """The three most common left edges (action, dialogue, speaker), merged within 8 points."""
    counts = Counter()
    for page in pages:
        for x, _, text in page:
            if 60 < x < 400 and len(text) > 3 and not SCENE_NUM_RE.match(text):
                counts[round(x / 2) * 2] += 1
    merged = []
    for x, n in counts.most_common():
        for m in merged:
            if abs(m[0] - x) <= 8:
                m[1] += n
                break
        else:
            merged.append([x, n])
    top = sorted(sorted(merged, key=lambda m: -m[1])[:3])
    if len(top) < 3:
        raise RuntimeError("could not find the three screenplay indents")
    return top[0][0], top[1][0], top[2][0]


def align_pages(pages, indents, tol=5, max_shift=30):
    """Shift every page sideways so that most of its lines sit on the film's reference indents."""
    out, last = [], 0
    for page in pages:
        pts = [x for x, _, text in page if len(text) > 3 and not SCENE_NUM_RE.match(text) and 60 < x < 420]
        best, best_score = last, -1
        if len(pts) >= 4:
            for d in sorted(range(-max_shift, max_shift + 1), key=abs):
                score = sum(1 for x in pts if min(abs(x - d - r) for r in indents) <= tol)
                if score > best_score:
                    best, best_score = d, score
            last = best
        out.append([(x - best, y, text) for x, y, text in page])
    return out


def classify_pages(pages, title, indents=None):
    """-> [(page, kind, text, y)] with kind in scene_heading/action/dialogue/speaker/parenthetical/transition."""
    if indents:
        pages = align_pages(pages, indents)
        action_x, dialogue_x, speaker_x = indents
    else:
        action_x, dialogue_x, speaker_x = find_indents(pages)
    print(f"   indents: action {action_x}, dialogue {dialogue_x}, speaker {speaker_x}")
    paren_lo = (dialogue_x + speaker_x) / 2 - (speaker_x - dialogue_x) * 0.30
    out = []
    in_paren = False
    for page_no, page in enumerate(pages, start=1):
        for x, y, text in sorted(page, key=lambda l: (round(l[1] / 3), l[0])):
            text = re.sub(r"\s+", " ", text).strip()
            if (not text or SCENE_NUM_RE.match(text) or CONTINUED_RE.match(text) or HEADER_RE.search(text)
                    or x < action_x - 25 or text.upper().startswith("OMIT")):
                continue
            if x > speaker_x + 70:  # far right: transitions, page numbers
                if TRANSITION_RE.match(text.upper().rstrip(".") + ("" if text.endswith(":") else "")) or text.isupper():
                    out.append((page_no, "transition", text, y))
                continue
            if in_paren or (paren_lo <= x < speaker_x - 15 and text.startswith("(")):
                in_paren = not text.endswith(")")
                out.append((page_no, "parenthetical", text, y))
            elif x >= speaker_x - 20:
                out.append((page_no, "speaker", text, y))
            elif x >= dialogue_x - 20:
                out.append((page_no, "dialogue", text, y))
            else:
                kind = "scene_heading" if HEADING_RE.match(text) and text.upper() == text.upper() else "action"
                out.append((page_no, kind, text, y))
    return out


# ---------------------------------------------------------------- lines -> blocks (scene, speaker, text)
def speaker_name(raw):
    """'HARRY (V.O.)' -> ('Harry', 'V.O.')"""
    voice = None
    m = VOICE_RE.search(raw)
    for m in VOICE_RE.finditer(raw):
        tag = m.group(1).upper().replace(".", "")
        if not tag.startswith(("CONT", "MORE")):
            voice = {"VO": "V.O.", "OS": "O.S.", "OC": "O.C."}.get(tag, tag)
    name = VOICE_RE.sub("", raw)
    name = re.sub(r"\(.*?\)|\(.*$", "", name).strip(" .:,-")
    name = name.title().replace("’S", "’s").replace("'S", "'s")
    name = MC_FIX.sub(lambda m: "Mc" + m.group(1).upper(), name)
    name = name.replace("Madeye", "Mad-Eye")
    return name or None, voice


def build_blocks(items):
    """Join consecutive lines into blocks: [{page, scene_num, scene, kind, speaker, voice, text}]."""
    blocks, scene_num, scene = [], 0, None
    speaker = voice = None
    last = None  # the open block, if the next line may continue it
    last_y = {}
    for page, kind, text, y in items:
        if kind == "scene_heading":
            scene_num += 1
            scene = HEADING_RE.match(text).group(1).strip()
            blocks.append({"page": page, "scene_num": scene_num, "scene": scene, "kind": kind, "speaker": None,
                           "voice": None, "text": scene})
            speaker = voice = last = None
            continue
        if kind == "speaker":
            speaker, voice = speaker_name(text)
            last = None
            continue
        if kind == "transition":
            blocks.append({"page": page, "scene_num": scene_num, "scene": scene, "kind": kind, "speaker": None,
                           "voice": None, "text": text})
            last = None
            continue
        if kind == "action":
            speaker = voice = None
        join = (last is not None and last["kind"] == kind and last["page"] == page
                and 0 <= y - last_y["y"] < 20 and kind != "parenthetical")
        # an action paragraph also continues over a page break if the sentence is not finished
        if last is not None and last["kind"] == kind and last["page"] != page and kind in ("action", "dialogue") \
                and not last["text"].rstrip().endswith((".", "!", "?", "…", '"', "”", ":")):
            join = True
        if join:
            last["text"] = last["text"] + (text if last["text"].endswith("-") else " " + text)
        else:
            last = {"page": page, "scene_num": scene_num, "scene": scene, "kind": kind,
                    "speaker": speaker if kind in ("dialogue", "parenthetical") else None,
                    "voice": voice if kind in ("dialogue", "parenthetical") else None, "text": text}
            blocks.append(last)
        last_y["y"] = y
    return blocks


# ---------------------------------------------------------------- build
def build(films_wanted=None):
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])  # only sentence boundaries needed
    except OSError:
        sys.exit("spaCy model missing. Run:  python -m spacy download en_core_web_sm")
    rows = []
    for idx, (fname, num, title, needs_ocr) in enumerate(FILMS, start=1):
        if films_wanted and idx not in films_wanted:
            continue
        pdf = RAW / fname
        if not pdf.exists():
            sys.exit(f"{pdf} not found.")
        print(f"{idx}. {title}{'  (OCR)' if needs_ocr else ''}", flush=True)
        items = classify_pages(read_film_lines(pdf, needs_ocr), title, OCR_INDENTS.get(fname))
        blocks = build_blocks(items)
        # title page / credits come before the first scene heading and are not part of the story
        keep = [b for b in blocks if b["scene_num"] and re.search(r"\w", b["text"])]
        texts = [re.sub(r"\s+", " ", b["text"]) for b in keep]
        for b, text, doc in zip(keep, texts, nlp.pipe(texts, batch_size=256)):
            if b["kind"] in ("scene_heading", "parenthetical", "transition"):
                sents = [text]
            else:
                sents = [s.text.strip() for s in doc.sents if re.search(r"\w", s.text)]
            for s in sents:
                rows.append({
                    "source": "movie", "book_title": title, "book_num": num, "pdf_page": b["page"],
                    "chapter": f"Scene {b['scene_num']}" if b["scene_num"] else None,
                    "chapter_num": b["scene_num"] or None, "chapter_title": b["scene"],
                    "sentence": s, "type": {"action": "stage_direction"}.get(b["kind"], b["kind"]),
                    "speaker": b["speaker"], "voice": b["voice"], "_film": idx,
                })
    if not rows:
        sys.exit("No sentences were produced.")
    df = pd.DataFrame(rows)
    df["sequence_num"] = df.groupby("_film").cumcount() + 1  # 1 = first sentence of the film
    df.insert(0, "sentence_id", range(1, len(df) + 1))
    for col in COLUMNS:
        if col not in df:
            df[col] = None
    return df[COLUMNS + ["_film"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=HERE / "output" / "harrypotter_movie_sentences.csv")
    ap.add_argument("--films", type=int, nargs="+", help="only these films, 1-8 in the order of the FILMS list")
    ap.add_argument("--per-film", action="store_true", help="also write <out stem>_film<N>.csv for each film")
    args = ap.parse_args()
    df = build(set(args.films) if args.films else None)
    out = Path(args.out)
    if args.per_film:
        for n, part in df.groupby("_film"):
            part.drop(columns="_film").to_csv(out.with_name(f"{out.stem}_film{n}.csv"), index=False, encoding="utf-8-sig")
    film = df["_film"]
    df.drop(columns="_film").to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\nWrote {len(df):,} sentences to {out}")
    summary = df.assign(_film=film).groupby(["_film", "book_title"]).agg(
        scenes=("chapter_num", "nunique"), sentences=("sentence", "size"),
        dialogue=("type", lambda s: (s == "dialogue").sum()),
        stage_dir=("type", lambda s: (s == "stage_direction").sum()))
    print(summary.to_string())
    dialogue = df[df["type"] == "dialogue"]
    print(f"\nDialogue rows with a speaker: {dialogue['speaker'].notna().mean():.0%}")
    print("Top speakers:", dialogue["speaker"].value_counts().head(8).to_dict())


if __name__ == "__main__":
    main()
