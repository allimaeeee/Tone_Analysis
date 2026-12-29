# Next steps: start here

For someone picking this project up from scratch. Last updated 2026-12-29.

## 1. What this project is

We measure how **tone** differs between the Harry Potter books and the film adaptations, in three layers: **sentiment**, then **emotion**, then **tone**. The questions are how well tone is preserved, how it changes, and, if scope allows, how that depends on the medium.

Read these first, in order:

1. `CLAUDE.md`: goals, key distinctions (emotion is not tone), data schema, conventions.
2. `plan.md`: current results, risks, and the phased plan in full.
3. `considerations.md`: modelling trade-offs, including GoEmotions against EmoLit.

## 2. Where things stand

| Area | State |
|---|---|
| Preprocessing (`1_preprocessing/`) | **Done.** 97,342 rows: 7 books and 8 films (*Deathly Hallows* is two films). |
| Book speakers | **Guessed for 66% of dialogue rows.** Accuracy not measured. |
| Scene matching | **Built, precision not measured.** 1,018 of 1,021 movie scenes get a link, because there is no cut-off. |
| Sentiment (`2_sentiment_analysis/`) | **Every scorable row labelled** (SST-2 DistilBERT). Not validated on Harry Potter, and no neutral class. |
| Emotion (`3_emotion_analysis/`) | **Code ported, not run in full.** `primary_emotion` is empty. The fine-tuned DistilBERT must be trained before `label_all.py` can run. |
| Tone (`4_tone_analysis/`) | **Draft definition** (`1_preprocessing/goldlabel/tone_definition.md`), not yet agreed. No labels or model. |
| Comparison (`5_output_analysis_and_visuals/`) | **Preliminary results** from EmoLit on spoken lines. `compatibility.py` and `make_charts.py` wait on `label_all.py`. |

The preliminary results come from unvalidated models. Treat them as leads to test, not findings (see `plan.md`).

**The main dataset is `1_preprocessing/output/harrypotter_all_sentences.csv`.** The columns are described in `CLAUDE.md`.

## 3. Set up

From the project root:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
brew install tesseract          # only needed to re-run the screenplay OCR
```

The data is already in `1_preprocessing/output/`. To rebuild it, see `README.md`.

**Check that it works:**
```bash
python3 -c "import pandas as pd; d=pd.read_csv('1_preprocessing/output/harrypotter_all_sentences.csv', encoding='utf-8-sig'); print(len(d)); print(d.groupby(['source','type']).size())"
```
It should print 97,342 rows.

## 4. What to do, in order

Steps 1 and 2 come first. Step 3 can run alongside them.

### Step 1: Define tone
- [x] Write one page: the label set (for example dark, tense, warm, whimsical, melancholic, neutral, or valence by arousal), the unit (a scene or window of sentences), how it differs from emotion, and how it is scored.
- [x] State what tone needs from the sentiment and emotion stages.
- [ ] Get the other collaborator's agreement.

**Done when:** the definition is in `CLAUDE.md`.

### Step 2: Make Harry Potter gold labels
- [x] Sample 600 sentences (400 likely non-neutral, 200 natural mix): `make_gold_sheet.py` wrote `1_preprocessing/goldlabel/emotion_labels_todo.csv`, with a 60/20/20 train/validation/test split in it. Label in `emotion_labels_todo.xlsx`, which has the dropdowns, and label all 600.
- [ ] Label sentiment (positive, negative, neutral) and emotion (38 emotions plus neutral and unsure: one main in `Emotion`, any others in `Also 1` and `Also 2`; scripts group them into the 7 classes, as listed in `1_preprocessing/goldlabel/emotion_mapping.md`) on the same sentences. Use the surrounding sentences as context, and choose `neutral` when unclear.
- [ ] Have a second person label about 100, and report Cohen's kappa.
- [x] Split into train (360), validation (120) and test (120), and record the split.
- [ ] Set a metric and stopping rule for each stage.

**Done when:** the filled `Label` tab is saved as `1_preprocessing/goldlabel/emotion_labels_done.csv` (CSV UTF-8). The scripts expect the columns listed in `GOLD_COLUMNS` in `emotion_common.py`, and the sentiment comparison also needs `Sentiment` (positive, negative, neutral) and `Split` (train, validation, test).

### Step 3: Check the scene links
- [ ] Hand-check at least 30 links across films, including weak ones, and record precision. `make_link_sheet.py` compares the old matcher with the new one and needs `--old`.
- [ ] Choose a cut-off or extra filter for comparisons.

**Done when:** precision and the cut-off are in `considerations.md`.

### Book speakers (needed before any per-character result)
- [x] Fill speakers within a paragraph and by turn-taking, and merge name variants (`speaker_names.py`).
- [ ] Fill in `1_preprocessing/goldlabel/speaker_check_todo.csv` (120 lines, 40 per method), save it as `speaker_check_done.csv`, and run `make_speaker_sheet.py --score`.
- [ ] Rerun the character charts (`compare_characters_scenes.py`) with the new speakers.

**Done when:** accuracy for each method is in `considerations.md`.

### Step 4: Sentiment
- [x] Write the neutral-class comparison (`2_sentiment_analysis/validation/compare_neutral.py`).
- [ ] Agree what counts as doing badly (for example a minimum macro F1) before looking at the scores.
- [ ] Run the comparison on the train and validation rows: SST-2 with a neutral cut-off against a ready-made three-class model. Needs Step 2.
- [ ] Score the review-trained baseline on the same rows, by `source` and `type`.
- [ ] Only if both neutral methods do badly, fine-tune on Harry Potter or literary data.
- [ ] Score the test rows once, then relabel every sentence.

**Done when:** the stopping rule is met and the scores are recorded.

### Step 5: Emotion
- [ ] Train the DistilBERT model (`training/train_emotion_model.py --trial` first).
- [ ] Run the three-model vote on the validation rows, with EmoLit as a fourth candidate (`emolit_evaluation.md`).
- [ ] Compare the GoEmotions DistilBERT with EmoLit on the validation rows, by narration, dialogue and stage direction (see below).
- [ ] Test with and without the sentiment input. Tune the vote rule, thresholds and context window.
- [ ] Report macro F1, per-class recall and precision, and the share left `uncertain`. Score the test rows once.
- [ ] Label everything (`label_all.py --trial` first).

**GoEmotions or EmoLit?** Both stay as candidates until the gold labels decide.

| | GoEmotions | EmoLit |
|---|---|---|
| Text | Reddit comments | Project Gutenberg fiction |
| Labels | Assigned by people | Machine-generated |
| Emotions | 27 plus neutral | 38 plus neutral |
| Macro F1 on 59 Harry Potter sentences | 0.30 (DistilBERT) | 0.40 (0.5 threshold) |

59 sentences are too few to rank them. The trade-offs are in `considerations.md`.

**Done when:** every eligible sentence has an emotion or `uncertain`.

### Step 6: Tone model
- [ ] Hand-label the 300 windows in `1_preprocessing/goldlabel/tone_labels_todo.csv` (blank sheet made by `make_tone_sheet.py`, 180 train, 60 validation, 60 test).
- [ ] Build features from the text and the emotion output, including how emotion changes across the window.
- [ ] Compare against an average-of-emotions baseline, with and without the upstream input.

**Done when:** the test windows are scored once and `tone` and `intensity` are filled.

### Step 7: Book-to-film comparison
- [ ] Rerun the comparisons at all three levels with validated labels and filtered links.
- [ ] Run `compatibility.py` and `make_charts.py`.
- [ ] Report preserved, darker, lighter or no clear difference.

**Done when:** there is one chart per layer, each with its sample size.

### Step 8 (stretch): Cross-medium analysis
Only after the above is validated. See Phase 7 in `plan.md`.

## 5. Decisions needed from the team

- With several emotions per sentence, which score sets the stopping rule: macro F1 on the main emotion, or on all labels?

- Do we accept the draft tone labels, unit and scoring? (Blocks Steps 1 and 6.)
- Is a second annotator available?
- Is there an API budget for LLM labelling? It sends book and script text to an external service, so always preview first.
- What score counts as doing badly on sentiment, so that fine-tuning is worth it?
- Do we tune on all seven books, or start with a few (for example 1, 3 and 7)?

## 6. Rules that save time

- Tune on the validation rows and GoEmotions dev data. Touch the test rows once.
- Never present a book-vs-film difference without the matched count and a chance baseline.
- Filter on `flags` before scoring. Three screenplays were read by OCR.
- Do not trust numbers from the Hunger Games pilot for Harry Potter.
- Save progress to disk in long jobs, and make them resumable.
- Update `considerations.md` whenever you make a modelling decision, and tick off steps here.
