"""
script_to_sentences.py - turn the movie scripts into sentence CSVs, telling dialogue, stage directions
and the other parts of a screenplay apart.

    python script_to_sentences.py

Reads   scripts/<movie>_lines.csv       the script's text line by line, with its position on the page
Writes  scripts/<movie>_sentences.csv   columns: pdf_page, scene_id, scene, type, speaker, voice, text

The scripts are scans, and the text inside the PDFs is full of misread letters. The _lines.csv files hold
a corrected copy. To fix a typo, edit the "text" column there and run this script (then parsing.py) again.

How it works: a screenplay marks what a line is by how far it is indented.
    far left      stage directions, and scene headings (INT. / EXT.)
    middle        dialogue
    a bit right   (how a line is said), type "parenthetical"
    centre        the name of the person speaking next
    far right     transitions (FADE OUT...)

The two Mockingjay files are different: they are transcripts of the finished films, with no scene headings or
stage directions, and most lines don't say who is speaking. Their _lines.csv has a "speaker" column to edit, and:
    speaker_from     script  = the transcript names the speaker
                     context = worked out from the conversation
                     unsure  = best guess ("could_also_be" lists the other candidates)
                     unnamed = a minor character the transcript doesn't name
Sound effects such as (DOOR OPENING) get the type "sound".
"""
import re
from pathlib import Path

import pandas as pd
import spacy

BASE_DIR = Path(__file__).resolve().parent

# x positions (in points) where each kind of line starts, the distance between lines, and where page numbers end
LAYOUTS = {
    "The_Hunger_Games_Movie": {"dialogue": 150, "parenthetical": 201, "speaker": 236, "right": 350,
                               "line_gap": 12.0, "page_number_above": 60},
    "Catching_Fire_Movie": {"dialogue": 176, "parenthetical": 197, "speaker": 226, "right": 350,
                            "line_gap": 9.8, "page_number_above": 135},
}

# transcripts of the finished film (see the note at the top)
TRANSCRIPTS = ["Mockingjay_Part_1_Movie", "Mockingjay_Part_2_Movie"]

# one name per character, however the script (or the scan) spells it
SPEAKERS = {
    "Snow": "President Snow", "Caesar": "Caesar Flickerman", "Flickerman": "Caesar Flickerman",
    "I Caesar": "Caesar Flickerman", "Cabsar": "Caesar Flickerman",
    "Claudius": "Claudius Templesmith", "Templesmith": "Claudius Templesmith",
    "Mother": "Mrs. Everdeen", "Mayor": "Mayor Undersee", "Annoucner": "Announcer", "Gamesmakers": "Gamesmakers",
    "Kainiss": "Katniss", "Pbeta": "Peeta", "Perta": "Peeta", "Preta": "Peeta", "Effte": "Effie", "Gate": "Gale",
    "Tbrbad": "Thread", "Bbetee": "Beetee", "Bebtee": "Beetee", "Baymitch": "Haymitch", "Haymitcb": "Haymitch",
    "Haylutch": "Haymitch",
}

# Lines spoken out loud but written as a quote inside a stage direction: (pdf page, quote, speaker).
# They become dialogue. Quotes nobody says aloud (signs, on-screen text, looks, gestures) are not listed.
SPOKEN_QUOTES = {
    "The_Hunger_Games_Movie": [
        (2, '"Get him!"', "Unseen Voices"),
        (33, '"Twelve! Twelve!"', "Crowd"),
        (33, '"Katniss! Katniss!"', "Crowd"),
        (60, '"Reminding all Tributes to wake up and gather in the Lobby of the Training Center!"', "TV Announcer"),
        (66, '"Please!"', "Girl Tribute"),
        (77, '"Ready?"', "Katniss"),
        (77, '"Get up!"', "Cato"),
        (92, '"It\'s okay."', "Lavinia"),
        (104, '"Sorry"', "Katniss"),
    ],
    "Catching_Fire_Movie": [
        (115, '"Hickory Dickery Dock"', "Wiress"),
    ],
}

SCENE_RE = re.compile(r"^(INTERCUT WITH/)?(INT|EXT)\b[.,/]")
PAGE_NUMBER_RE = re.compile(r"^[\dA-Z]{1,4}\s*\.?$")
MORE_RE = re.compile(r"^\(\s*MORE\s*\)$|^\(?CONTINUED\)?:?$", re.I)
TRANSITION_RE = re.compile(r"^(?:(?:and |as )*we )?(?:(?:SMASH|MATCH|JUMP) )?(?:(?:CUT|DISSOLVE|FADE)\b[A-Z ]*|SMASH TO|CUT AWAYS|BLACK)[ .:]*$",
                           re.I)


def split_name(line):
    """'PRESIDENT SNOW (V.O.) (CONT'D)' -> ('President Snow', 'V.O.')"""
    name = re.split(r"[({]", line)[0].strip(" .")
    name = " ".join(w if w.startswith("#") else w.capitalize() for w in name.split())
    notes = []
    for note in re.findall(r"[({]([^)}]*)", line[len(name):]):
        note = re.sub(r"([.,])\s+(?=[SCO0]\b)", r"\1", note.strip().upper())  # "V. O." -> "V.O."
        note = re.sub(r"^V[.,][O0][.,]", "V.O.", note)
        note = re.sub(r"^[O0][.,]([SC5])\.", lambda m: "O." + m[1].replace("5", "S") + ".", note)
        note = re.sub(r",?\s*CONT.*$", "", note).replace("ON IV", "ON TV").strip(' ",')
        if note:
            notes.append(note)
    return SPEAKERS.get(name, name), ", ".join(notes) or None


def join_lines(first, second):
    """Put a line break back together; "knot-" + "tying" gets no space, a dash ("--") does."""
    return first + ("" if re.search(r"\w-$", first) else " ") + second


def read_blocks(lines, layout):
    """Script lines -> list of dicts, one per paragraph / speech / heading."""
    blocks, current = [], None
    speaker = voice = None
    scene_id, scene = 0, None
    last_page = last_y = None

    def start(kind, page, text, **extra):
        nonlocal current
        current = {"pdf_page": page, "scene_id": scene_id, "scene": scene, "type": kind,
                   "speaker": extra.get("speaker"), "voice": extra.get("voice"), "text": text}
        blocks.append(current)

    for page, y, x, text in lines[["pdf_page", "y", "x", "text"]].itertuples(index=False):
        if page == 1:  # title page
            continue
        if (y < layout["page_number_above"] and PAGE_NUMBER_RE.match(text)) or MORE_RE.match(text):
            continue
        new_page = page != last_page
        gap = new_page or y - last_y > 1.5 * layout["line_gap"]
        last_page, last_y = page, y

        if x >= layout["right"]:
            if current and current["type"] == "transition" and not gap:
                current["text"] = join_lines(current["text"], text)
            else:
                start("transition", page, text)
            speaker = None
        elif x >= layout["speaker"]:
            speaker, voice = split_name(text)
            current = None
        elif x >= layout["dialogue"]:
            open_paren = current and current["type"] == "parenthetical" and not current["text"].endswith(")")
            kind = "parenthetical" if (text.startswith("(") and x >= layout["parenthetical"]) or open_paren else "dialogue"
            if current and current["type"] == kind and (kind == "dialogue" or open_paren):
                current["text"] = join_lines(current["text"], text)
            else:
                start(kind, page, text, speaker=speaker, voice=voice)
        elif SCENE_RE.match(text):
            scene_id += 1
            scene, speaker = text.replace("EXT,", "EXT."), None
            start("scene_heading", page, scene)
        else:
            speaker = None
            if current and current["type"] == "scene_heading" and not gap and text.isupper():
                scene = current["scene"] = current["text"] = current["text"] + " " + text  # heading on two lines
                continue
            unfinished = new_page and current and not re.search(r"[.!?:\"”)-]$", current["text"])
            if current and current["type"] == "stage_direction" and (not gap or unfinished):
                current["text"] = join_lines(current["text"], text)
            else:
                start("stage_direction", page, text)
    return blocks


def split_spoken_quotes(blocks, quotes):
    """Cut the SPOKEN_QUOTES out of their stage directions and make them dialogue."""
    todo, result = list(quotes), []
    for block in blocks:
        rest = block["text"]
        if block["type"] == "stage_direction":
            found = [q for q in todo if q[1] in rest and 0 <= q[0] - block["pdf_page"] <= 1]
            for quote in sorted(found, key=lambda q: rest.index(q[1])):
                before, rest = rest.split(quote[1], 1)
                result.append({**block, "text": before.strip()})
                result.append({**block, "type": "dialogue", "speaker": quote[2], "text": quote[1].strip('"')})
                todo.remove(quote)
            rest = rest.strip()
        if re.search(r"\w", rest):
            result.append({**block, "text": rest})
    if todo:
        print("NOTE: these quotes were not found in the script:", todo)
    return result


CUE_RE = re.compile(r"(\([^)]*\))")
VOICE_CUE_RE = re.compile(r"^\((?:ON|OVER) (?:TV|RADIO|SPEAKER|MONITOR)\)$")  # where the voice comes from
# sounds that interrupt a speech but are not made by the person speaking (or name who makes them)
SOUND_CUES = {"(GUNSHOTS)", "(PEOPLE SCREAMING)", "(CHEERING)", "(CROWD CHEERING)", "(KATNISS GROANS)", "(JOHANNA SIGHS)"}


def read_transcript(lines):
    """Mockingjay _lines.csv -> list of dicts like read_blocks() makes, without scenes."""
    blocks = []
    for row in lines.itertuples():
        base = {"pdf_page": row.pdf_page, "scene_id": None, "scene": None, "voice": row.voice or None}
        spoken = {**base, "speaker": row.speaker or None, "speaker_from": row.speaker_from or None,
                  "could_also_be": row.could_also_be or None}
        for part in filter(None, (p.strip() for p in CUE_RE.split(row.text))):
            if not CUE_RE.fullmatch(part):
                blocks.append({**spoken, "type": "dialogue", "text": part})
            elif VOICE_CUE_RE.match(part):
                spoken["voice"] = part.strip("()")
            elif row.speaker and part not in SOUND_CUES:
                blocks.append({**spoken, "type": "parenthetical", "text": part})
            else:
                blocks.append({**base, "speaker": None, "type": "sound", "text": part})
    return blocks


def to_sentences(blocks, nlp):
    rows = []
    for block, doc in zip(blocks, nlp.pipe([b["text"] for b in blocks], batch_size=256)):
        if block["type"] in ("stage_direction", "dialogue"):
            sentences = [s.text.strip() for s in doc.sents if re.search(r"\w", s.text)]
        else:
            sentences = [block["text"]]
        for text in sentences:
            kind = "transition" if block["type"] == "stage_direction" and TRANSITION_RE.match(text) else block["type"]
            rows.append({**block, "type": kind, "text": text})
    return pd.DataFrame(rows)


def save(name, blocks, nlp):
    df = to_sentences(blocks, nlp)
    out = BASE_DIR / "scripts" / f"{name}_sentences.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    spoken = df[df["type"] == "dialogue"]
    print(f"\n=== {name} ===\n{df['type'].value_counts().to_string()}")
    print(f"scenes: {(df['type'] == 'scene_heading').sum()} | speakers: {df['speaker'].nunique()} | "
          f"dialogue without a speaker: {spoken['speaker'].isna().sum()}")
    if "speaker_from" in df:
        print("where the speaker names come from:", spoken["speaker_from"].value_counts().to_dict())
    print(f"wrote {out}")


def main():
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    for name in [*LAYOUTS, *TRANSCRIPTS]:
        lines = pd.read_csv(BASE_DIR / "scripts" / f"{name}_lines.csv", keep_default_na=False)
        if name in TRANSCRIPTS:
            blocks = read_transcript(lines)
        else:
            blocks = split_spoken_quotes(read_blocks(lines, LAYOUTS[name]), SPOKEN_QUOTES[name])
        save(name, blocks, nlp)


if __name__ == "__main__":
    main()
