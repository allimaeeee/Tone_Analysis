# Next steps: start here

For someone picking this project up from scratch. Last updated 2026-12-23.

## 1. What this project is

We measure how **tone** differs between the Harry Potter books and the film adaptations, in three layers: **sentiment**, then **emotion**, then **tone**. The questions are how well tone is preserved, how it changes, and, if scope allows, how that depends on the medium.

Read these first, in order (about 20 minutes):

1. `CLAUDE.md`: goals, key distinctions (emotion is not tone), data schema, conventions.
2. `plan.md`: where we are, risks, and the phased plan.
3. `considerations.md`: modelling trade-offs, currently the EmoLit model.

The old `next-steps.md` (hyphen) was a stale November to-do list and has been removed.

## 2. Where things stand

| Layer | Status |
|---|---|
| Preprocessing (`1_preprocessing/`) | **Done.** The combined dataset has 97,342 rows: 7 books and 8 films (*Deathly Hallows* is two films). |
| Book-to-film scene linking | **Done but weak.** See "Known problems". |
| Emotion (`3_emotion_analysis/`) | **Code exists, but it was written for the Hunger Games pilot** and is not yet usable on Harry Potter. No Harry Potter gold labels exist. |
| Sentiment (`2_sentiment_analysis/`) | Baseline only (Naive Bayes and DistilBERT on review data). It is out of domain for fiction. |
| Tone (`4_tone_analysis/`) | **Not started.** There is no definition of tone yet. |
| Comparison and charts (`5_output_analysis_and_visuals/`) | Pilot code, not ported to Harry Potter. |

**The main dataset is `1_preprocessing/output/harrypotter_all_sentences.csv`.** Books and movies are stacked in one table. Key columns:
- `source` is `book` or `movie`.
- `type` is `narration`, `dialogue`, `stage_direction`, `parenthetical`, `scene_heading`, or `transition`.
- `scene_id` is unique to each book or movie scene. `cross_reference_id` holds the matching scene's `scene_id`.
- `scene_match_score` is the share of a movie scene's paragraphs that aligned to that book scene. It is not a confidence measure: short scenes often score 1.0.
- `flags` marks `ocr_noise`, `fragment`, `split_long`, and `speaker_suspect`.
- The columns `primary_emotion`, `secondary_emotions`, `tone`, `intensity`, `method`, `confidence_score`, and `alignment` are empty. Later layers fill them.

## 3. Set up (about 15 minutes)

From the project root:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
brew install tesseract          # only needed to re-run the screenplay OCR
```

You don't need to rebuild the data, because the outputs are already in `1_preprocessing/output/`. To rebuild it anyway, see `README.md`. The three scanned screenplays take a while on the first run, and the OCR is cached.

**Check that it works:**
```bash
python3 -c "import pandas as pd; d=pd.read_csv('1_preprocessing/output/harrypotter_all_sentences.csv', encoding='utf-8-sig'); print(len(d)); print(d.groupby(['source','type']).size())"
```
It should print 97,342 rows. Always read the CSVs with `encoding="utf-8-sig"`.

## 4. Known problems to understand before building

1. **Scene links are low confidence.** The matcher (`scene_split.py`) has no cut-off, so 1,018 of 1,021 movie scenes get a link, many of them doubtful. Every book-vs-film number depends on this alignment, so spot-check it before trusting any result. Open `harrypotter_scene_matches.csv` and read about 30 matches by hand.
2. **Pilot scripts are broken in the new layout.** Files in `3_emotion_analysis/` and `5_output_analysis_and_visuals/` use old paths and imports (`from test_emotion_model import ...`), and Hunger Games prompts and column names (`pov_character`). Do not run them until Phase 0 below is done.
3. **OCR noise.** *Sorcerer's Stone*, *Goblet of Fire*, and *Order of the Phoenix* were read with tesseract. Some junk rows are already dropped or flagged, but filter on `flags` before scoring.
4. **Speaker labels are heuristics** and contain errors.
5. **Nothing is committed yet.** The reorganisation is untracked, the old flat files show as deleted, and `__pycache__` and `.DS_Store` are tracked. Don't run `git add .` until `.gitignore` exists.
6. **Books and films are not like for like.** Books have narration, and films have stage directions. Films cut most of the book (about 67k book rows against about 30k film rows). Compare dialogue to dialogue first.

## 5. What to do, in order

Each step ends with something you can check. Longer detail is in `plan.md`.

### Step 1: Housekeeping (half a day)
- Add `.gitignore` (`__pycache__/`, `.DS_Store`, `models/`, `ocr_cache/`) and untrack the junk files. Commit the reorganisation as one commit.
- Fix imports and paths in `3_emotion_analysis/` and `5_output_analysis_and_visuals/`. A shared `paths.py` or `config.py` is the simplest approach.
- **Done when:** every script in those two folders can be imported from the project root without an `ImportError` or a missing-path error. (Importing does not run the models. Most of these scripts have no `--help`.)

### Step 2: Check the alignment (half a day to a day)
- Hand-check 30 or more scene matches across different films. Record how many are correct.
- Decide which links to exclude from book-vs-film comparisons (for example by requiring shared spoken lines, as `find_passages.py` does).
- **Done when:** you have a written precision estimate and a threshold, saved in `considerations.md`.

### Step 3: Make Harry Potter gold labels (1 to 2 days)
- Draw about 600 sentences, stratified across books, films, and types. Exclude rows flagged `ocr_noise`. Oversample likely non-neutral sentences.
- Label them with the pilot guidelines (in `3_emotion_analysis/testing/test_claude.py`): label the speaker, use surrounding sentences as context, and choose `neutral` when unclear. Seven classes: joy, sadness, anger, fear, disgust, surprise, neutral.
- Have a second person label about 100 of them, and compute Cohen's kappa.
- Split into a **tuning** half and a **test** half. Do not look at the test half until the emotion model choice is final.
- **Done when:** both halves are saved in `3_emotion_analysis/` with the split recorded.

### Step 4: Emotion models on Harry Potter (2 to 3 days)
- Port the existing three-model vote (DistilRoBERTa, RoBERTa-large, our fine-tuned DistilBERT). Then add EmoLit as a fourth voter, following `3_emotion_analysis/emolit_evaluation.md`.
- Report **macro F1 and per-class recall**, not accuracy. Report scores separately for book narration, book dialogue, film dialogue, and stage directions.
- Label the full dataset (resumable, in chunks) and write `primary_emotion`, `confidence_score`, and `method`.
- **Done when:** the test half is scored once, the results are in `considerations.md`, and every sentence has an emotion or `uncertain`.

### Step 5: Define tone (the biggest open problem; do this early, in parallel with Step 3 or 4)
- Write a one-page definition: the label set (for example dark, tense, warm, whimsical, melancholic, neutral, or valence by arousal), the unit (a scene or window of sentences, not one sentence), and how it differs from emotion.
- Get agreement from the other collaborator before building anything.
- **Done when:** the definition is merged into `CLAUDE.md`.

### Step 6: Tone model and comparison (1 to 2 weeks)
- Build tone from emotion trajectory and not just emotion averages. Hand-label about 100 to 150 windows, and compare against an average-of-emotions baseline.
- Port `compatibility.py` to the new `scene_id` links. Report preserved, darker, and lighter shifts with a chance baseline and the number of matched scenes behind every result.
- **Done when:** there is one chart per layer (sentiment, emotion, tone) for at least a few books, each with its sample size.

### Step 7 (stretch): Cross-medium analysis
Only after the above is validated. See Phase 6 in `plan.md`.

## 6. Decisions needed from the team

- What are the tone labels? (Blocks Step 5 onward.)
- Is a second annotator available?
- Is there an API budget for the Claude labeller? If so, how much? It sends book and script text to an external service, so always preview first.
- Do all 7 books get analysed, or do we start with 2 or 3 (for example 1, 3, and 7) and extend?
- Is sentiment kept as a separate model, or derived from emotion? (Recommended: derived.)
- Do we keep `legacy_hunger_games/` and the pilot results as documented history, or remove them?

## 7. Rules that save time

- Tune on the tuning split and GoEmotions dev data. Touch the test split once.
- Never present a book-vs-film difference without the matched count and a chance baseline.
- Do not trust numbers from the Hunger Games pilot for Harry Potter.
- Save progress to disk in long jobs, and make them resumable.
- Update `considerations.md` whenever you make a modelling decision, and tick off steps here.
