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

## Pipeline

Sentences from the Harry Potter books and films go through three models in order. Each is tuned as far as it can be before its output feeds the next.

1. **Sentiment model**: label every sentence, then fine-tune.
2. **Emotion model**: takes the sentiment stage's output, then fine-tune.
3. **Tone model**: takes the emotion stage's output, then fine-tune.

### Known risks of this order (open, not yet decided)

- **Lost information.** A positive/negative label cannot separate fear, anger, sadness and disgust, and has no neutral. The emotion and tone models should also get the sentence text and its context, and upstream probabilities rather than only labels.
- **Errors carry forward.** A later model cannot be assumed to correct an earlier one. Test each handoff by running the next stage with and without the upstream output.
- **No target for "optimal" yet.** Each stage needs Harry Potter gold labels (separate train, validation and test splits: 60/20/20 for the sentence and tone sheets), a metric, and a stopping rule before tuning starts. The best model for one stage alone may not be the best input for the next.
- **Tone is defined last but drives everything.** Write the tone label set and unit of analysis before spending effort on tuning stages 1 and 2.
- **Alignment is not one of the three models.** Every book-vs-film result also depends on the scene and line matching, which needs its own precision check.
- **Medium bias.** Prose and OCR'd screenplays differ in style and length, so a model can produce a book-vs-film difference by itself. Score each stage separately by `source` and `type`.

## Key distinctions

- **Emotion is not tone.** Emotion is what a character feels in a sentence. Tone is the authorial or directorial stance across a passage. Do not collapse the two layers or treat tone as a mean of emotion labels.
- **Book narration has no film counterpart.** Films have dialogue and stage directions, and books have narration and dialogue. Compare like with like (dialogue to dialogue first), and treat narration vs. stage direction as a separate, flagged comparison.
- **Films are heavily abridged.** The books have about 67k rows and the films about 30k, so most book content is absent. Alignment is partial by design. Always report how much was matched, and never present an unmatched chapter as "tone lost."
- **A sentence can carry several emotions.** Gold labels have one main emotion (`Emotion`) and up to two others (`Also 1`, `Also 2`), chosen from EmoLit's 38 plus neutral and unsure. `load_gold` groups them into the seven classes (`TO7` in `emotion_common.py`, listed in `1_preprocessing/goldlabel/emotion_mapping.md`; update both together), matching `primary_emotion` and `secondary_emotions`.
- **Accuracy is the wrong target for emotion.** Most sentences are neutral. Optimize **macro F1** and watch **per-class recall** on the non-neutral emotions. Store `confidence_score` so precision can be recovered later by thresholding.
- **Pilot results do not transfer automatically.** The Hunger Games pilot is where the emotion pipeline was built and tuned. Its numbers say nothing about Harry Potter until we re-validate on Harry Potter gold labels.

## Repository layout

Numbered folders follow pipeline order. The analysis layers (2 to 4) each have `training/ testing/ tuning/ validation/` subfolders.

| Folder | Purpose | State |
|---|---|---|
| `1_preprocessing/` | PDFs to sentence CSVs. `harrypotter_to_sentences.py` (books) and `harrypotter_scripts_to_sentences.py` (screenplays, with OCR via tesseract). Raw inputs are in `raw/`, outputs in `output/`, hand-label sheets and the draft tone definition in `goldlabel/`. `make_speaker_sheet.py` checks the guessed book speakers. | Done for HP; speaker accuracy not measured |
| `2_sentiment_analysis/` | From-scratch Naive Bayes (`sentiment_analysis.py`), a DistilBERT baseline (`training/bert_sentiment.py`) on amazon/imdb/yelp data, and `label_sentiment.py` (SST-2 DistilBERT, run by the combined-dataset build). `validation/compare_neutral.py` compares two ways of getting a neutral class. | Labels not validated on HP; neutral comparison waits on gold labels |
| `3_emotion_analysis/` | GoEmotions fine-tuning (`training/`), hand-label scoring (`testing/`), 3-model vote (`validation/combine_models.py`), batch labeller (`label_all.py`), blank gold sheet maker (`make_gold_sheet.py`), several-label EmoLit scorer (`validation/score_emolit.py`). | Ported to HP paths. No HP gold set in the 7-class format; full labelling output not yet made |
| `4_tone_analysis/` | `tone.py` is design notes only. `1_preprocessing/goldlabel/tone_definition.md` is a draft label set, unit and scoring; `make_tone_sheet.py` makes the blank labelling sheet. | Draft definition, not agreed; nothing built |
| `5_output_analysis_and_visuals/` | `compare_books_movies.py`, `compare_characters_scenes.py` (EmoLit darkness), `compare_sentiment.py`, `compatibility.py`, `make_charts.py`. | Ported to HP. `compatibility.py` and `make_charts.py` wait on `label_all.py` output |
| `3_emotion_analysis/training/goemotions/` | GoEmotions TSVs and the Ekman mapping to our 7 classes. | Present |

Scripts in stages 2 to 5 take their paths from `paths.py`. See `plan.md` for the phased plan and `next_steps.md` for the task checklist.

## Data schema

Book and movie sentence CSVs share one layout (`1_preprocessing/output/`), so they can be stacked:

- Identity: `sentence_id, source (book|movie), book_title, book_num, chapter_num, chapter_title, sequence_num, sentence` (the per-source CSVs also have `chapter`, and the book CSV has `paragraph`)
- `type`: books use `narration | dialogue`. Movies use `dialogue | stage_direction | parenthetical | scene_heading | transition`. For movies, "chapter" columns hold the **scene**. A book row is one sentence, except that a quote is never split and stays with its dialogue tag; spoken words keep their quote marks, and `paths.spoken_text()` removes the tag for dialogue-to-dialogue comparison.
- Book `speaker` is guessed and will contain errors; 66% of book dialogue rows have one. `speaker_source` says how it was found: `named` (a name beside the quote), `same_paragraph` (from another quote in the paragraph), `turn` (two speakers alternating), or `script` for films. `speaker` in the combined CSV has one name per character (`1_preprocessing/speaker_names.py`), and `speaker_raw` keeps the name as parsed. Film speakers come from the script; films also have `voice` (V.O. / O.S.).
- The combined CSV also has `uid, scene_id, scene_match_score, cross_reference_id, flags`, and `sentiment, sentiment_score` (-1 to 1, empty for scene headings and transitions).
- Empty, to be filled by later layers: `characters_involved, primary_emotion, secondary_emotions, tone, intensity, method, confidence_score, alignment`.
- A book scene is a "book unit" after Pial et al. 2023 (`1_preprocessing/scene_split.py`): a few paragraphs on one subject, not a true scene. `scene_id` is unique to one book scene or one movie scene. `cross_reference_id` is the `scene_id` of the match in the other medium (book rows may list several, separated by `;`; empty means unmatched). Matching has no cut-off, so nearly every movie scene gets a link; treat links as unverified.
- Film 7 appears as `book_num` 7 for both Deathly Hallows films. Tell them apart by `book_title` ("Part 1" / "Part 2").
- Files are `utf-8-sig`, so open them with `encoding="utf-8-sig"` or pandas will keep a BOM in the first column name.

## Scene splitting and matching

The basis for our scene split algorithm is Pial et al. 2023, "Analyzing Film Adaptation through Narrative Alignment", EMNLP 2023: https://aclanthology.org/2023.emnlp-main.962.pdf. It is implemented in `1_preprocessing/scene_split.py`. Check changes to that file against the paper.

- **Book scenes ("book units"):** Weighted Overlap Cut, which breaks the text where shared vocabulary drops. The paper takes this from Pethe et al. 2020 ([arXiv 2011.04163](https://arxiv.org/abs/2011.04163)), so go there for the details of the split itself.
- **Matching:** SBERT (MS MARCO) paragraph similarity with many-to-many Smith-Waterman local alignment (gap -0.7, z-score threshold 0.6).
- **Our differences:** a book unit never crosses a chapter; units average a set number of paragraphs (`UNIT_PARAGRAPHS = 7.5`); lemmas and stopwords come from spaCy, not CoreNLP; a script paragraph is a run of rows with the same scene, type and speaker; each movie scene is assigned the single book unit with the most aligned paragraphs.
- **Paper's results are not ours:** it reports 85.3% (Chamber of Secrets) and 66.2% (Goblet of Fire) scene-to-chapter alignment accuracy. That is for the authors' data and implementation, so measure ours on hand-checked matches.

## Conventions

- Python 3 with pandas. The emotion models use PyTorch and Hugging Face `transformers`. Seed `42` everywhere.
- Hand labels are the source of truth. Use them **only for final evaluation**. Choose epochs and thresholds on GoEmotions dev data or a separate tuning split. Never tune on the test set.
- Keep the `training / testing / tuning / validation` separation in the numbered folders. Do not put a script in `testing/` that trains.
- Long jobs (labelling roughly 135k sentences with three models) must save progress to disk and be resumable.
- Sending text to the Claude API costs money and sends book and script passages out. Always preview before a paid run. Never send the user's labels or notes.
- Treat OCR'd screenplays as noisy. Sorcerer's Stone, Goblet of Fire, and Order of the Phoenix were read with tesseract, so expect garbage rows (for example `pee Up! .`). Filter by length and word validity before scoring.
- Do not open a new branch unless specifically requested. If prompted "commit and push" commit and push to main.

## Keeping the docs current

After every change to code or scope, update the docs in the same turn, without being asked. Check all five and edit those the change affects:

- `README.md`: status summary, folder layout, setup and commands.
- `next_steps.md`: state table, checklist (tick off finished items), open decisions and the "Last updated" date.
- `CLAUDE.md`: goals, pipeline, layout table, data schema and conventions.
- `plan.md`: "Where we are" and its date, results, risks, phases and open questions.
- `considerations.md`: Running notes on modelling choices and their trade-offs. Details live in the linked files.
- `requirements.txt`: Required modules and libraries for this project


Only record what the code or a run actually shows. Keep the five consistent with each other, and say which ones changed.

## Do not

- Commit `__pycache__/`, `.DS_Store`, model weights, or the OCR cache. `.gitignore` covers these.
- Report a book-vs-film difference without the number of matched sentences or chapters behind it and a chance baseline (the pilot used shuffle tests).
- Claim tone results from emotion labels that have not been validated on Harry Potter text.
