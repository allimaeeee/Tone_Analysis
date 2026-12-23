"""
SUGGESTED BY CLAUDE
pdf_to_sentences.py - turn a book PDF into a sentence CSV with the columns: page, sentence_num, text
(the same layout as your Hunger Games sentence file, so build_sentences.py can read it).

    python pdf_to_sentences.py                            (every PDF in the books folder; same as the Run button)
    python pdf_to_sentences.py books/Catching_Fire.pdf
    python pdf_to_sentences.py books/Catching_Fire.pdf books/Mockingjay.pdf --out-dir sentences
    python pdf_to_sentences.py books/Catching_Fire.pdf --headings image

Writes <pdf name>_sentences.csv (next to the PDF, or into --out-dir) and prints a sanity report.

Needs: pip install pymupdf spacy pandas
       python -m spacy download en_core_web_sm

How it works
  1. Reads every page's text line by line, dropping page numbers, "End of Chapter" lines and "PART I" headings.
  2. Heading lines like "Chapter 7" become their own row, "Chapter 7." (the format build_sentences.py looks for).
     A heading is only accepted if it is the NEXT chapter number, so stray numbers can't trigger it.
     Three heading styles are tried in this order, and the first believable one is used (--headings overrides):
       text    a line "Chapter 7"
       number  a line with just "7"
       image   a wide banner picture, the same size every time, at the top of each chapter's first page
     "Believable" means real chapters: several pages apart, with text in between. That rules out tables of
     contents and page numbers.
     Prologues and epilogues are kept and get their own rows too, "Prologue." and "Epilogue.".
     Everything before the prologue or Chapter 1 (title page, dedication, table of contents) is left out.
     Reading stops at a line that just says "THE END" or "END OF BOOK ONE" (TWO, 3...), so acknowledgments
     and copyright pages are left out. Headings like
     "Acknowledgments", "About the Author" or "Copyright" after the chapters stop it as well.
     If an epilogue comes after the stopping point, reading resumes there.
  3. The text between headings is joined into one stream (fixing hyphenated line breaks) and split into
     sentences with spaCy. Because the stream ignores page breaks, a sentence that runs across two pages
     stays in one piece. It is listed on the page where it STARTS.
  4. sentence_num restarts at 1 on every page, as in your Hunger Games file.
"""
import argparse
import bisect
import re
import statistics
import sys
from pathlib import Path

import pandas as pd

try:
    import pymupdf
except ImportError:  # older PyMuPDF installs expose it as "fitz"
    import fitz as pymupdf

HEADING_RE = re.compile(r"^\s*chapter\s+(\d{1,2})\s*\.?\s*$", re.I)  # "Chapter 7", "CHAPTER 7."
NUMBER_RE = re.compile(r"^\s*(\d{1,2})\s*$")                          # a bare "7" (only with --number-headings)
# "PROLOGUE", "Epilogue.", "Epilogue: Ten Years Later"
PROLOGUE_RE = re.compile(r"^\s*prologue\s*(\.|[:–—-].{0,60})?\s*$", re.I)
EPILOGUE_RE = re.compile(r"^\s*epilogue\s*(\.|[:–—-].{0,60})?\s*$", re.I)
THE_END_RE = re.compile(r"^\s*(THE END|END OF BOOK\s+\w+)\s*\.?\s*$")  # upper case only
# headings of the pages after the story (upper case or Title Case only, alone on their line)
BACK_MATTER_RE = re.compile(
    r"^\s*(?:(?:ACKNOWLEDGE?MENTS?|Acknowledge?ments?|ABOUT THE (?:AUTHOR|PUBLISHER|TYPE)|About the (?:Author|Publisher|Type)"
    r"|ALSO BY\b.{0,40}|Also [Bb]y\b.{0,40}|DEDICATION|Dedication|COPYRIGHT|Copyright)\s*[.:]?"
    r"|(?:COPYRIGHT|Copyright)\s*(?:©|\([cC]\)).*)\s*$")
PAGE_NUM_RE = re.compile(r"^\s*\d{1,4}\s*$")                          # stray page numbers
DROP_RE = re.compile(r"^\s*(end of chapter\s*\.?|page\s+\d+)\s*$", re.I)
PART_RE = re.compile(r"^\s*PART\s+([IVX]+|\d+)\b.*$")                 # "PART II" (upper case only)
PART_TITLE_RE = re.compile(r'^\s*[“"][A-Z0-9 \'’\-]+[”"]\s*$')        # the quoted title line under a PART heading

SLIVER_RE = re.compile(r"^[\sgjpqyQ,;]*$")  # characters that reach below the line

MIN_CHAPTERS = 3          # fewer headings than this are not trusted
MIN_CHAPTER_CHARS = 2000  # a typical chapter has at least this much text


def load_nlp():
    import spacy
    try:
        return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])  # only need sentence boundaries
    except OSError:
        sys.exit("spaCy model missing. Run:  python -m spacy download en_core_web_sm")


def read_pages(pdf_path):
    doc = pymupdf.open(str(pdf_path))
    try:
        return [page_text(page) for page in doc], [banner_sizes(page) for page in doc]
    finally:
        doc.close()


def page_text(page):
    """The page's text, without slivers of the previous page's last line.

    Some PDFs cut pages so that the tails of that line (g j p q y and commas) show at the very top edge,
    and they get read as stray letters: "y, y y gj y". Only lines that stick out over the top edge AND
    consist of nothing but such characters are dropped.
    """
    text = page.get_text()
    cut_off = sum(1 for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
                  if line["bbox"][1] < page.rect.y0)
    lines = text.splitlines(keepends=True)
    drop = 0
    while drop < min(cut_off, len(lines)) and SLIVER_RE.match(lines[drop]):
        drop += 1
    return "".join(lines[drop:])


def banner_sizes(page):
    """Pixel sizes of the wide pictures in the top third of a page that have no text above them."""
    text_tops = [b[1] for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    if not text_tops:
        return set()
    sizes = set()
    for img in page.get_image_info():
        top = img["bbox"][1]
        if (img["width"] >= 2 * img["height"] and top < page.rect.y0 + page.rect.height / 3
                and top <= min(text_tops)):
            sizes.add((img["width"], img["height"]))
    return sizes


def find_image_headings(banners, skip_pages=0):
    """Page numbers that start a chapter, judging by a same-sized banner picture that keeps coming back."""
    by_size = {}
    for page_no, sizes in enumerate(banners):
        if page_no >= skip_pages:
            for size in sizes:
                by_size.setdefault(size, []).append(page_no)
    # a picture on (nearly) every page is a page header, not a chapter heading
    groups = [p for p in by_size.values() if len(p) >= MIN_CHAPTERS and typical_gap(p) >= 2]
    return set(max(groups, key=len, default=[]))


def typical_gap(page_numbers):
    return statistics.median(b - a for a, b in zip(page_numbers, page_numbers[1:]))


def believable(items):
    """True if the chapter markers look like real chapters, not a table of contents or page numbers."""
    marker_pages, lengths = [], []
    for item in items:
        if item[0] == "marker" and item[2].startswith("Chapter"):
            marker_pages.append(item[1])
            lengths.append(0)
        elif item[0] == "text" and lengths:
            lengths[-1] += len(item[1])
    return (len(marker_pages) >= MIN_CHAPTERS and typical_gap(marker_pages) >= 2
            and statistics.median(lengths) >= MIN_CHAPTER_CHARS)


def drop_front_matter(items):
    """Remove everything before the first marker (prologue or chapter). Without any markers, keep it all."""
    for i, item in enumerate(items):
        if item[0] == "marker":
            return items[i:]
    return items


def detect_chapters(pages, banners, skip_pages=0, headings="auto"):
    """Returns (items, number of chapters, heading style used)."""
    image_pages = find_image_headings(banners, skip_pages)
    if headings != "auto":
        items, chapters = build_items(pages, skip_pages, headings, image_pages)
        return drop_front_matter(items), chapters, headings
    for style in ("text", "number", "image"):
        items, chapters = build_items(pages, skip_pages, style, image_pages)
        if believable(items):
            return drop_front_matter(items), chapters, style
    return *build_items(pages, skip_pages, "none"), "none"


def build_items(pages, skip_pages=0, headings="text", image_pages=()):
    """Pages -> list of ('marker', page, 'Chapter N.') and ('text', stream, line_offsets, line_pages) items."""
    items, last = [], 0
    buf, offs, pgs = "", [], []
    skip_title = False
    ended = False  # True after "THE END" or back matter: ignore everything unless an epilogue follows

    def flush():
        nonlocal buf, offs, pgs
        if buf.strip():
            items.append(("text", buf, offs, pgs))
        buf, offs, pgs = "", [], []

    for page_no, text in enumerate(pages):
        if page_no < skip_pages:
            continue
        if headings == "image" and page_no in image_pages and not ended:
            flush()
            last += 1
            items.append(("marker", page_no, f"Chapter {last}."))
        for raw in text.replace("\u00ad", "").splitlines():
            line = raw.strip()
            if not line:
                continue
            if ended:
                if not EPILOGUE_RE.match(line):
                    continue
                ended = False
            if skip_title:  # the title line under "PART I"
                skip_title = False
                if PART_TITLE_RE.match(line):
                    continue
            m = None
            if headings in ("text", "number"):
                m = HEADING_RE.match(line)
            if m and int(m.group(1)) == 1 and last >= 1:
                # "Chapter 1" again: what we collected so far was a table of contents. Start over.
                items.clear()
                buf, offs, pgs, last = "", [], [], 0
            if not m and headings == "number":
                m = NUMBER_RE.match(line)
                if m and int(m.group(1)) == 1 and last >= MIN_CHAPTERS and not believable(items):
                    # the numbers so far were a table of contents. Start over.
                    items.clear()
                    buf, offs, pgs, last = "", [], [], 0
            if m and int(m.group(1)) == last + 1:
                flush()
                last += 1
                items.append(("marker", page_no, f"Chapter {last}."))
                continue
            if headings != "none" and last >= MIN_CHAPTERS and (
                    THE_END_RE.match(line) or (BACK_MATTER_RE.match(line) and believable(items))):
                flush()
                ended = True  # the story is over; the rest is back matter
                continue
            if headings != "none" and PROLOGUE_RE.match(line) and (last == 0 or not believable(items)):
                # what came before was front matter or a table of contents. Start over from here.
                items.clear()
                buf, offs, pgs, last = "", [], [], 0
                items.append(("marker", page_no, "Prologue."))
                continue
            if headings != "none" and last >= MIN_CHAPTERS and EPILOGUE_RE.match(line):
                flush()
                items.append(("marker", page_no, "Epilogue."))
                continue
            if PART_RE.match(line):
                skip_title = True
                continue
            if PAGE_NUM_RE.match(line) or DROP_RE.match(line):
                continue
            if buf.endswith("-") and line[:1].islower():  # word split across lines: "some-" + "thing"
                buf = buf[:-1]
                offs.append(len(buf))
                pgs.append(page_no)
                buf += line
            else:
                if buf:
                    buf += " "
                offs.append(len(buf))
                pgs.append(page_no)
                buf += line
    flush()
    return items, last


def to_rows(items, nlp):
    rows, counters = [], {}

    def add(page, text):
        counters[page] = counters.get(page, 0) + 1
        rows.append({"page": page, "sentence_num": counters[page], "text": text})

    for item in items:
        if item[0] == "marker":
            add(item[1], item[2])
            continue
        _, stream, offs, pgs = item
        nlp.max_length = max(nlp.max_length, len(stream) + 1000)
        for sent in nlp(stream).sents:
            text = sent.text.strip()
            if not re.search(r"\w", text):
                continue
            k = bisect.bisect_right(offs, sent.start_char) - 1
            add(pgs[max(k, 0)], text)  # the page where the sentence starts
    return rows


def report(df, chapters, name, style):
    words = df["text"].str.split().str.len()
    quotes = df["text"].str.count('[“”"]')
    print(f"\n=== {name} ===")
    print(f"sentences: {len(df)} | pages with text: {df['page'].nunique()} | chapter markers found: {chapters} "
          f"(heading style: {style}) "
          f"| prologue: {'yes' if (df['text'] == 'Prologue.').any() else 'no'} "
          f"| epilogue: {'yes' if (df['text'] == 'Epilogue.').any() else 'no'}")
    if chapters == 0:
        print("WARNING: no chapter headings found. Look at the first rows below. You can force a style with "
              "--headings text, --headings number or --headings image.")
    elif chapters < 20:
        print("NOTE: fewer than 20 chapters. Check that none were missed (the books have 27 each).")
    print(f"one- or two-word sentences: {int((words <= 2).sum())} | sentences with an unmatched quote mark: {int((quotes % 2 == 1).sum())}")
    print("first rows:")
    print(df.head(6).to_string(index=False, max_colwidth=70))
    print("chapter marker rows (first 3):")
    print(df[df["text"].str.match(r"^Chapter \d+\.$")].head(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="PDF -> sentence CSV (page, sentence_num, text)")
    ap.add_argument("pdfs", nargs="*", help="PDF files (default: every PDF in the books folder)")
    ap.add_argument("--out-dir", default=None, help="where to write the CSVs (default: next to each PDF)")
    ap.add_argument("--skip-pages", type=int, default=0, help="skip this many pages at the start (cover, contents)")
    ap.add_argument("--headings", choices=["auto", "text", "number", "image"], default="auto",
                    help="how chapters are marked in the PDF (default: auto = work it out)")
    ap.add_argument("--number-headings", dest="headings", action="store_const", const="number",
                    help="same as --headings number")
    args = ap.parse_args()
    if not args.pdfs:
        books_dir = Path(__file__).resolve().parent / "books"
        args.pdfs = sorted(books_dir.glob("*.pdf"))
        if not args.pdfs:
            sys.exit(f"No PDFs found in {books_dir}")

    nlp = load_nlp()
    for pdf in args.pdfs:
        pdf = Path(pdf)
        if not pdf.exists():
            print(f"[skip] {pdf} not found")
            continue
        pages, banners = read_pages(pdf)
        items, chapters, style = detect_chapters(pages, banners, args.skip_pages, args.headings)
        df = pd.DataFrame(to_rows(items, nlp), columns=["page", "sentence_num", "text"])
        out_dir = Path(args.out_dir) if args.out_dir else pdf.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{pdf.stem}_sentences.csv"
        df.to_csv(out, index=False)
        report(df, chapters, pdf.name, style)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
