# CLAUDE.md

## Project goal

Measure how **tone** is represented differently in books vs. their film adaptations, using **Harry Potter** (7 books, 8 films; *Deathly Hallows* is two films) as the case study.

The analysis is built in three layers, each feeding the next:

1. **Sentiment**: is a sentence positive or negative? (The simplest layer, and a baseline.)
2. **Emotion**: what is the speaker or character feeling? Seven classes: `joy, sadness, anger, fear, disgust, surprise, neutral`.
3. **Tone**: how does the *author or filmmaker* portray the situation? Tone is not the average of emotions. It comes from word choice, emphasis on narration, and the *evolution* of emotion over time.

The questions we want to answer:

- **Preservation**: how well does a film keep the tone of its book?
- **Change**: where does it shift, in which direction (darker or lighter), and by how much?
- **Cross-medium (stretch goal, only if scope allows)**: how is tone preserved or changed *because of* the medium? Narration and interiority in prose become stage directions, dialogue, and visuals on screen.

## Key distinctions

- **Emotion is not tone.** Emotion is what a character feels in a sentence. Tone is the authorial or directorial stance across a passage. Do not collapse the two layers or treat tone as a mean of emotion labels.
- **Book narration has no film counterpart.** Films have dialogue and stage directions, and books have narration and dialogue. Compare like with like (dialogue to dialogue first), and treat narration vs. stage direction as a separate, flagged comparison.
- **Films are heavily abridged.** The books have about 105k sentences and the films about 30k rows, so most book content is absent. Alignment is partial by design. Always report how much was matched, and never present an unmatched chapter as "tone lost."
- **Accuracy is the wrong target for emotion.** Most sentences are neutral. Optimize **macro F1** and watch **per-class recall** on the non-neutral emotions. Store `confidence_score` so precision can be recovered later by thresholding.
- **Pilot results do not transfer automatically.** The Hunger Games pilot is where the emotion pipeline was built and tuned. Its numbers say nothing about Harry Potter until we re-validate on Harry Potter gold labels.

## Repository layout

Numbered folders follow pipeline order. The analysis layers (2 to 4) each have `training/ testing/ tuning/ validation/` subfolders.

| Folder | Purpose | State |
|---|---|---|
| `1_preprocessing/` | PDFs to sentence CSVs. `harrypotter_to_sentences.py` (books) and `harrypotter_scripts_to_sentences.py` (screenplays, with OCR via tesseract). Raw inputs are in `raw/`, outputs in `output/`. `legacy_hunger_games/` is the pilot's parsers, kept for reference only. | Done for HP |
| `2_sentiment_analysis/` | From-scratch Naive Bayes (`sentiment_analysis.py`) and a DistilBERT baseline (`training/bert_sentiment.py`) on amazon/imdb/yelp data. | Baseline only |
| `3_emotion_analysis/` | GoEmotions fine-tuning (`training/`), hand-label scoring (`testing/`), 3-model vote (`validation/combine_models.py`), batch labeller (`label_all.py`). | Built on Hunger Games, not yet ported |
| `4_tone_analysis/` | `tone.py` is design notes only. | Not started |
| `5_output_analysis_and_visuals/` | `compatibility.py` (book-to-movie alignment and tone comparison) and `make_charts.py`. | Built on Hunger Games, not yet ported |
| `training-tools/`, `3_emotion_analysis/training/goemotions/` | GoEmotions TSVs and the Ekman mapping to our 7 classes. | Present |

Several scripts still use the old flat layout for paths and imports (`from test_emotion_model import ...`, `Path(__file__).parent / "data"`). They will not run from the new folders until they are fixed. See `plan.md`.

## Data schema

Book and movie sentence CSVs share one layout (`1_preprocessing/output/`), so they can be stacked:

- Identity: `sentence_id, source (book|movie), book_title, book_num, chapter, chapter_num, chapter_title, sequence_num, sentence`
- `type`: books use `narration | dialogue`. Movies use `dialogue | stage_direction | parenthetical | scene_heading | transition`. For movies, "chapter" columns hold the **scene**.
- `speaker` is a heuristic and will contain errors. Movies also have `voice` (V.O. / O.S.) and `pdf_page`.
- Empty, to be filled by later layers: `characters_involved, primary_emotion, secondary_emotions, tone, intensity, method, confidence_score, cross_reference_id, alignment`.
- Film 7 appears as `book_num` 7 for both Deathly Hallows films. Tell them apart by `book_title` ("Part 1" / "Part 2").
- Files are `utf-8-sig`, so open them with `encoding="utf-8-sig"` or pandas will keep a BOM in the first column name.

## Conventions

- Python 3 with pandas. The emotion models use PyTorch and Hugging Face `transformers`. Seed `42` everywhere.
- Hand labels are the source of truth. Use them **only for final evaluation**. Choose epochs and thresholds on GoEmotions dev data or a separate tuning split. Never tune on the test set.
- Keep the `training / testing / tuning / validation` separation in the numbered folders. Do not put a script in `testing/` that trains.
- Long jobs (labelling roughly 135k sentences with three models) must save progress to disk and be resumable.
- Sending text to the Claude API costs money and sends book and script passages out. Always preview before a paid run. Never send the user's labels or notes.
- Treat OCR'd screenplays as noisy. Sorcerer's Stone, Goblet of Fire, and Order of the Phoenix were read with tesseract, so expect garbage rows (for example `pee Up! .`). Filter by length and word validity before scoring.

## Do not

- Commit `__pycache__/`, `.DS_Store`, model weights, or the OCR cache. There is no `.gitignore` yet.
- Report a book-vs-film difference without the number of matched sentences or chapters behind it and a chance baseline (the pilot used shuffle tests).
- Claim tone results from emotion labels that have not been validated on Harry Potter text.
