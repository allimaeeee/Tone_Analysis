"""
harrypotter_to_sentences.py - split harrypotter.pdf (all seven books in one PDF) into one sentence CSV,
in the same spirit as parsing.py (narration / dialogue split on quotation marks, sentences split with spaCy).

    python 1_preprocessing/harrypotter_to_sentences.py
    python 1_preprocessing/harrypotter_to_sentences.py --books 1 2        (only some books, handy for testing)
    python 1_preprocessing/harrypotter_to_sentences.py --per-book         (also write one CSV per book)

Writes 1_preprocessing/output/harrypotter_book_sentences.csv (utf-8-sig so Excel shows curly quotes correctly).

Needs: pip install pymupdf spacy pandas ; python -m spacy download en_core_web_sm

How the seven books are separated
  The PDF carries a bookmark outline: a level-1 entry per book ("Harry Potter and the ...") with a level-2 entry
  per chapter ("Chapter 3 - The Letters from No One"), "Epilogue" for the last book and "Copyright page" after
  each book. That outline gives every chapter's page range, so nothing is guessed from fonts or page numbers.
  Front matter (title page, contents, dedication) and each book's copyright page are never read.

Per chapter
  * The first page starts with a drop cap, the CHAPTER heading and the title. The drop cap is re-attached to the
    first word ("M" + "r. and Mrs. Dursley" -> "Mr. and Mrs. Dursley") and the heading lines are dropped.
  * Paragraphs are the PDF's text blocks; one that runs over a page break is stitched back together.
  * subsection = scene break counter inside the chapter. A scene break is an unusually large vertical gap
    between two paragraphs on the same page. A break that falls exactly on a page boundary can't be seen.
  * Rows: one sentence each, except that a quote is never split, and a quote stays in one row with its dialogue tag
    ('“Hey!” he yelled.', '“I think,” said Harry, “that we should go.”'). A quote with no tag is a row of its own.
  * Quotes: a row holding a spoken quote is "dialogue" (quote marks kept, so the spoken words can be taken back out),
    everything else "narration". Rowling leaves multi-paragraph speeches unclosed until the last paragraph, so an
    unclosed quote ends with its paragraph.
  * speaker (dialogue only): a name next to a speech verb in the narration just before or after the quote
    ("said Hermione", "Ron muttered"); otherwise, in a back-and-forth of two speakers, the speaker from two
    paragraphs earlier. Left empty when neither applies. This is a heuristic: expect some errors.

Columns that need labeling or the movie data (characters_involved, emotions, tone, intensity, method,
confidence_score, cross_reference_id, alignment) are written empty so the file already has the final layout.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

try:
    import pymupdf
except ImportError:  # older PyMuPDF installs expose it as "fitz"
    import fitz as pymupdf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from speaker_names import canonical  # noqa: E402
SOURCE = "book"

BOOK_RE = re.compile(r"^Harry Potter and the ", re.I)
CHAPTER_TOC_RE = re.compile(r"^Chapter\s+(\d+)\s*[-–—]\s*(.+)$")
HEADING_RE = re.compile(r"^\s*(CHAPTER\s+[A-Z\-]+|EPILOGUE)\s*$")
THE_END_RE = re.compile(r"^\s*THE END\s*$")

SCENE_GAP = 30  # points; paragraphs are normally 13 apart, scene breaks are 60 or more
END_PUNCT = tuple('.!?”"’…—:;')
QUOTE_SPLIT_RE = re.compile(r"[“”]")
STOPS = (".", "?", "!", "…")

SPEECH_VERBS = (
    "said|asked|replied|answered|whispered|shouted|cried|yelled|muttered|snapped|called|exclaimed|added|"
    "continued|growled|hissed|snarled|sneered|squeaked|bellowed|roared|murmured|breathed|gasped|sobbed|"
    "groaned|sighed|laughed|interrupted|demanded|suggested|told|barked|screamed|shrieked|stammered|"
    "protested|insisted|agreed|bawled|panted|choked|whimpered|drawled|began|went on|said"
)
TITLE = r"(?:Mr\.|Mrs\.|Ms\.|Dr\.|Professor|Madam|Aunt|Uncle|Lord|Sir|Headmaster|Captain|Mad-Eye|Moaning|Moody)"
NAME = rf"((?:{TITLE}\s+)?[A-Z][\w’'\-]+(?:\s+[A-Z][\w’'\-]+)?)"
NAME_THEN_VERB = re.compile(rf"\b{NAME}\s+(?:\w+ly\s+)?(?:{SPEECH_VERBS})\b")
VERB_THEN_NAME = re.compile(rf"\b(?:{SPEECH_VERBS})\s+{NAME}")
NOT_NAMES = {"He", "She", "It", "They", "We", "I", "You", "The", "There", "Then", "But", "And", "As", "When",
             "Now", "What", "That", "This", "His", "Her", "Their", "Who", "How", "Why", "So", "If", "Not"}
# a tag that starts with a capital after ? or !: 'Harry said', 'said Harry'. ('He said nothing.' is its own sentence.)
TAG = re.compile(rf"(?!(?:{'|'.join(NOT_NAMES)})\b)(?:{NAME}\s+(?:\w+ly\s+)?(?:{SPEECH_VERBS})\b|(?:{SPEECH_VERBS})\s+{NAME})")

COLUMNS = [
    "sentence_id", "source", "book_title", "book_num", "chapter", "chapter_num", "chapter_title", "subsection",
    "paragraph", "sequence_num", "sentence", "type", "speaker", "speaker_source", "characters_involved", "primary_emotion",
    "secondary_emotions", "tone", "intensity", "method", "confidence_score", "cross_reference_id", "alignment",
]


# ---------------------------------------------------------------- outline -> chapters
def read_outline(doc):
    """[{book_num, book_title, chapters: [{num, label, title, start, end}]}] from the PDF bookmarks (pages 0-based)."""
    toc = doc.get_toc()
    books = []
    for i, (level, title, page) in enumerate(toc):
        if level == 1 and BOOK_RE.match(title):
            books.append({"book_num": len(books) + 1, "book_title": title, "chapters": [], "toc_index": i})
    if len(books) != 7:
        sys.exit(f"Expected 7 books in the PDF outline, found {len(books)}.")
    for book in books:
        i = book["toc_index"] + 1
        last_num = 0
        while i < len(toc) and toc[i][0] > 1:
            level, title, page = toc[i]
            end = (toc[i + 1][2] if i + 1 < len(toc) else len(doc) + 1) - 1  # 1-based page before the next entry
            m = CHAPTER_TOC_RE.match(title)
            if m:
                last_num = int(m.group(1))
                book["chapters"].append({"num": last_num, "label": f"Chapter {last_num}", "title": m.group(2).strip(),
                                         "start": page - 1, "end": end - 1})
            elif title.strip().lower() == "epilogue":
                # the outline points at a page that holds only the subtitle; the real heading is on the next page
                book["chapters"].append({"num": last_num + 1, "label": "Epilogue", "title": "", "start": page,
                                         "end": end - 1})
            i += 1
        if not book["chapters"]:
            sys.exit(f"No chapters found for {book['book_title']}.")
    return books


# ---------------------------------------------------------------- pages -> paragraphs
def norm(text):
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def join_lines(lines):
    """Join the lines of one paragraph; a line that ends in a hyphen is glued to the next one without a space."""
    out = ""
    for line in (l.strip() for l in lines if l.strip()):
        out = out + line if out.endswith("-") else (out + " " + line if out else line)
    return out


def chapter_paragraphs(doc, ch):
    """Paragraph list [(text, subsection)] for one chapter.

    The first page holds a drop cap, the CHAPTER heading, the title and the first paragraph, split over several
    text blocks, so those are read with a small state machine: pre -> title -> first -> body.
    """
    is_epilogue = ch["label"] == "Epilogue"
    title_left = norm(ch["title"])
    caps_titles_left = 3  # epilogue: its subtitle is up to 3 all-caps lines
    phase, dropcap = "pre", ""
    paras, subsection = [], 1  # paras: [text, subsection]
    for page_no in range(ch["start"], ch["end"] + 1):
        prev_bottom, first_on_page = None, True
        for block in doc[page_no].get_text("blocks"):
            if block[6] != 0 or not block[4].strip():
                continue
            lines = [l for l in block[4].split("\n") if not THE_END_RE.match(l)]
            while lines and phase in ("pre", "title"):
                s = lines[0].strip()
                if not s:
                    lines.pop(0)
                elif phase == "pre":
                    if HEADING_RE.match(s):
                        phase = "title" if (title_left or is_epilogue) else "first"
                    elif len(s) == 1 and s.isalpha():
                        dropcap = s
                    lines.pop(0)  # drop cap, heading, or anything else before the heading
                elif is_epilogue:
                    if caps_titles_left and s.upper() == s and re.search(r"[A-Z]", s):
                        lines.pop(0)
                        caps_titles_left -= 1
                    else:
                        phase = "first"
                elif title_left.startswith(norm(s)) and norm(s):
                    title_left = title_left[len(norm(s)):]
                    lines.pop(0)
                    if not title_left:
                        phase = "first"
                else:
                    phase = "first"
            if phase in ("pre", "title") or not any(l.strip() for l in lines):
                continue
            if phase == "first":
                k = next(i for i, l in enumerate(lines) if l.strip())
                lines = [dropcap + lines[k].lstrip()] + lines[k + 1:]
                dropcap, phase = "", "body"
                paras.append([join_lines(lines), subsection])
                prev_bottom, first_on_page = block[3], False
                continue
            text = join_lines(lines)
            if first_on_page and paras and (not paras[-1][0].endswith(END_PUNCT) or text[0].islower()):
                paras[-1][0] = join_lines([paras[-1][0], text])  # paragraph runs over the page break
            else:
                if not first_on_page and prev_bottom is not None and block[1] - prev_bottom >= SCENE_GAP:
                    subsection += 1
                paras.append([text, subsection])
            prev_bottom, first_on_page = block[3], False
    if phase != "body":
        raise RuntimeError(f"No chapter heading/text found for {ch['label']} (pages {ch['start'] + 1}-{ch['end'] + 1})")
    return paras


# ---------------------------------------------------------------- paragraph -> typed pieces -> speakers
def quote_spans(paragraph):
    """[(kind, start, end)] with kind 'dialogue' or 'narration', in reading order. Dialogue includes its quote marks."""
    spans, start, inside = [], 0, False

    def flush(end):
        if re.search(r"\w", paragraph[start:end]):
            spans.append(("dialogue" if inside else "narration", start, end))

    for m in QUOTE_SPLIT_RE.finditer(paragraph):
        if m.group() == "“":
            flush(m.start())          # an unclosed earlier quote ends here
            start, inside = m.start(), True
        elif inside:
            flush(m.end())
            start, inside = m.end(), False
    flush(len(paragraph))
    return spans


def joins(kind, text, next_kind, next_text):
    """Do two neighbouring units (quotes and narration sentences) belong to the same sentence?"""
    if kind == "narration":           # 'Harry said, “...' or a quoted word in the middle of a sentence
        return next_kind == "dialogue" and not text.endswith(STOPS)
    if next_kind == "dialogue":       # two quotes in a row are two utterances
        return False
    said = text.rstrip("”")
    if said.endswith(",") or not said.endswith(STOPS + ("—", "–")) or next_text[0].islower():
        return True
    return not said.endswith(".") and bool(TAG.match(next_text))      # '“Really?” Harry said.'


def paragraph_rows(paragraph, spans, speakers, sentences):
    """[(kind, (speaker, how found), text)]: one row per sentence, a quote kept whole and together with its dialogue tag.

    `sentences` holds spaCy's sentences for each narration span, in order."""
    units = []                        # (kind, start, end, speaker)
    sentences = iter(sentences)
    for (kind, start, end), speaker in zip(spans, speakers):
        if kind == "dialogue":
            units.append((kind, start, end, speaker))
        else:
            units += [(kind, start + s.start_char, start + s.end_char, None) for s in next(sentences).sents
                      if s.text.strip()]
    groups = []
    for u in units:
        if groups:
            last = groups[-1][-1]
            if joins(last[0], paragraph[last[1]:last[2]].strip(), u[0], paragraph[u[1]:u[2]].strip()):
                groups[-1].append(u)
                continue
        groups.append([u])
    rows = []
    for group in groups:
        text = paragraph[group[0][1]:group[-1][2]].strip()
        # a quoted word such as the “Boy Who Lived” has no punctuation of its own and is not speech
        spoken = any(k == "dialogue" and paragraph[a:b].strip().rstrip("”").endswith(STOPS + (",", "—", "–", ";", ":", "-"))
                     for k, a, b, _ in group)
        found = [s for *_, s in group if s] if spoken else []
        speaker = min(found, key=lambda s: s[1] != "named", default=None)      # a named tag beats a guess
        if re.search(r"\w", text):
            rows.append(("dialogue" if spoken else "narration", speaker or (None, None), text))
    return rows


def find_name(text, last=False):
    hits = [m.group(1) for rx in (NAME_THEN_VERB, VERB_THEN_NAME) for m in rx.finditer(text)
            if m.group(1).split()[0] not in NOT_NAMES]
    if not hits:
        return None
    return hits[-1] if last else hits[0]


def attribute_speakers(pieces):
    """One speaker (or None) per piece; None for narration."""
    speakers = [None] * len(pieces)
    for i, (kind, _) in enumerate(pieces):
        if kind != "dialogue":
            continue
        after = pieces[i + 1][1] if i + 1 < len(pieces) and pieces[i + 1][0] == "narration" else ""
        before = pieces[i - 1][1] if i > 0 and pieces[i - 1][0] == "narration" else ""
        speakers[i] = (find_name(" ".join(after.split()[:12])) or
                       find_name(" ".join(before.split()[-12:]), last=True))
    return speakers


def share_in_paragraph(pieces, names):
    """[(speaker, how found) or None] per piece. Quotes in one paragraph almost always share a speaker (Cuesta-Lazaro et
    al. 2022 found under 5% of multi-quote paragraphs do not), so an unnamed quote takes the name given to another one,
    unless the paragraph names two different people."""
    found = [(n, "named") if n else None for n in names]
    if len({canonical(n) for n in names if n}) != 1:
        return found
    name = next(n for n in names if n)
    return [f or ((name, "same_paragraph") if kind == "dialogue" else None) for f, (kind, _) in zip(found, pieces)]


def take_turns(para_info):
    """In a two-person exchange speakers alternate (the turn-taking Cuesta-Lazaro et al. 2022 model): a paragraph that is
    only speech, with no name, takes the speaker from two paragraphs back when the paragraph between is someone else's."""
    def one(speakers):                                  # the paragraph's speaker, if it has exactly one
        names = {canonical(s[0]) for s in speakers if s}
        return names.pop() if len(names) == 1 else None

    for n, (subsection, pieces, speakers) in enumerate(para_info):
        if n < 2 or any(speakers) or not pieces or any(kind != "dialogue" for kind, _ in pieces):
            continue
        back, between = one(para_info[n - 2][2]), one(para_info[n - 1][2])
        if back and between and back != between:
            para_info[n] = (subsection, pieces, [(back, "turn")] * len(pieces))


# ---------------------------------------------------------------- build
def build(pdf_path, only_books=None):
    import spacy
    try:
        nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])  # only sentence boundaries needed
    except OSError:
        sys.exit("spaCy model missing. Run:  python -m spacy download en_core_web_sm")

    doc = pymupdf.open(str(pdf_path))
    books = read_outline(doc)
    rows = []
    for book in books:
        if only_books and book["book_num"] not in only_books:
            continue
        print(f"{book['book_num']}. {book['book_title']}: {len(book['chapters'])} chapters", flush=True)
        paragraph_num = 0             # counts through the whole book
        for ch in book["chapters"]:
            # paragraph -> pieces -> speakers
            para_info = []  # (subsection, pieces, speakers)
            paragraphs = chapter_paragraphs(doc, ch)
            all_spans = [quote_spans(text) for text, _ in paragraphs]
            for (text, subsection), spans in zip(paragraphs, all_spans):
                pieces = [(kind, text[a:b].strip()) for kind, a, b in spans]
                speakers = share_in_paragraph(pieces, attribute_speakers(pieces))
                para_info.append((subsection, pieces, speakers))
            take_turns(para_info)
            # sentence split the narration of the chapter in one spaCy pass, then join quotes with their tags
            narration = nlp.pipe([text for _, pcs, _ in para_info for kind, text in pcs if kind == "narration"],
                                 batch_size=256)
            for (text, sub), spans, (_, pieces, speakers) in zip(paragraphs, all_spans, para_info):
                paragraph_num += 1
                # spaCy saw the stripped narration, so move each span's start past its leading spaces
                spans = [(k, a + len(text[a:b]) - len(text[a:b].lstrip()), b) for k, a, b in spans]
                sentences = [next(narration) for kind, _ in pieces if kind == "narration"]
                for kind, (spk, how), s in paragraph_rows(text, spans, speakers, sentences):
                    rows.append({
                        "source": SOURCE, "book_title": book["book_title"],
                        "book_num": book["book_num"], "chapter": ch["label"], "chapter_num": ch["num"],
                        "chapter_title": ch["title"].title() if ch["title"] else None,
                        "subsection": sub, "paragraph": paragraph_num, "sentence": s, "type": kind, "speaker": spk, "speaker_source": how,
                    })
    if not rows:
        sys.exit("No sentences were produced.")
    df = pd.DataFrame(rows)
    df["sequence_num"] = df.groupby("book_num").cumcount() + 1  # 1 = first sentence of the book
    df.insert(0, "sentence_id", range(1, len(df) + 1))
    for col in COLUMNS:
        if col not in df:
            df[col] = None  # filled in by labeling / the sentiment pipeline / the movie cross-reference
    return df[COLUMNS]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pdf", default=HERE / "raw" / "books" / "harrypotter.pdf")
    ap.add_argument("--out", default=HERE / "output" / "harrypotter_book_sentences.csv")
    ap.add_argument("--books", type=int, nargs="+", help="only these book numbers (1-7)")
    ap.add_argument("--per-book", action="store_true", help="also write <out stem>_book<N>.csv for each book")
    args = ap.parse_args()
    if not Path(args.pdf).exists():
        sys.exit(f"{args.pdf} not found.")

    df = build(args.pdf, set(args.books) if args.books else None)
    out = Path(args.out)
    df.to_csv(out, index=False, encoding="utf-8-sig")
    if args.per_book:
        for num, part in df.groupby("book_num"):
            part.to_csv(out.with_name(f"{out.stem}_book{num}.csv"), index=False, encoding="utf-8-sig")
    print(f"\nWrote {len(df):,} sentences to {out}")
    summary = df.groupby(["book_num", "book_title"]).agg(
        chapters=("chapter_num", "nunique"), sentences=("sentence", "size"),
        dialogue=("type", lambda s: (s == "dialogue").sum()))
    print(summary.to_string())
    dialogue = df[df["type"] == "dialogue"]
    print(f"\nDialogue rows with a speaker: {dialogue['speaker'].notna().mean():.0%}")


if __name__ == "__main__":
    main()
