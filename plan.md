# Plan

Where the project stands as of 2026-12-29, and what to do next. See `CLAUDE.md` for goals, the pipeline and conventions. Modelling trade-offs are in `considerations.md`.

The pipeline is **sentiment → emotion → tone**. Each stage is tuned before its output feeds the next.

## Where we are

| Area | State |
|---|---|
| Preprocessing | **Done.** 97,342 rows (67,214 book, 30,128 film), 7 books and 8 films. |
| Book speakers | **Guessed for 66% of dialogue rows** (22,769 of 34,542), with one name per character. Accuracy not measured; a 120-line check sheet is blank. |
| Scene matching | **Built, precision not measured.** Book units plus SBERT and Smith-Waterman (`scene_split.py`). 1,018 of 1,021 movie scenes get a link, because there is no cut-off. A blind old-vs-new check sheet can be made with `make_link_sheet.py`; no filled sheet is in the repo. |
| Sentiment | **Every scorable row labelled** (SST-2 DistilBERT, 96,128 rows). Not validated on Harry Potter, and no neutral class. A comparison of two ways to add one is written but not run, pending gold labels. |
| Emotion | **Code ported, not yet run in full.** `primary_emotion` is empty. The fine-tuned DistilBERT is not in this checkout (`models/` is git-ignored), so it must be trained before `label_all.py` can run. |
| Tone | **Draft definition** (`1_preprocessing/goldlabel/tone_definition.md`), not yet agreed. No labels or model. |
| Gold labels | **Blank sheets made, none filled:** 600 sentences (`make_gold_sheet.py`) and 300 tone windows (`make_tone_sheet.py`). |
| Comparison | **Preliminary results** from EmoLit on spoken lines. `compatibility.py` and `make_charts.py` wait on `label_all.py`. |

### What we have learned so far

These come from unvalidated models. They are leads to test, not findings.

**EmoLit is weak on our hand labels.** On 59 Harry Potter sentences (`labels/combined_results_harry_potter.csv`), scored on 7 classes:

| Model | Macro F1 | Accuracy |
|---|---|---|
| Always neutral | 0.07 | 0.32 |
| DistilBERT (GoEmotions) | 0.30 | 0.46 |
| EmoLit + DistilBERT | 0.33 | 0.44 |
| EmoLit, tuned cut-offs | 0.35 | 0.44 |
| EmoLit, 0.5 threshold | 0.40 | 0.48 |

The set is too small to rank the models (`disgust` has 1 example).

**Darker or lighter, by story:** no story shows a clear change on EmoLit's darkness score. All seven ranges include zero.

**Feelings, averaged over stories:** films have less joy, sadness and surprise, more fear, and more lines with no strong feeling. On the 76 strongly matched scenes, only the drop in surprise and the rise in "no strong feeling" remain clear. The other differences may come from which scenes the films cut or added.

**Hand-checked scene pairs (20):** 12 were the same scene, 7 partly, 1 not. Where the reader called the movie darker or lighter (14 pairs), EmoLit agreed on 8 using spoken lines and 10 using all text. Always answering "lighter" would also score 10. These pairs came from `find_passages.py`, not from the `scene_id` links.

## Risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Tone definition is not agreed | The headline claim cannot be measured, and stages 1 and 2 have no target | Write the definition before tuning anything |
| No tuning target | No Harry Potter gold set is large enough to tune or test on | Phase 1 |
| Models do not read this text well | Macro F1 is 0.40 at best so far | Compare candidates on the gold set, and fine-tune on Harry Potter labels if needed |
| A positive/negative label loses information | It cannot separate fear, anger, sadness and disgust | Pass the sentence, its context and probabilities downstream |
| Errors carry forward | A bad sentiment score can mislead emotion and tone | Run each stage with and without the upstream input |
| Guessed book speakers | Per-character comparisons rest on them | Fill the check sheet, and leave out a `speaker_source` group if it scores badly |
| Unverified scene links | Every book-vs-film number depends on them | Measure precision and set a cut-off |
| Partial coverage | Films cut most of the book | Report matched counts, and never call a cut scene "tone lost" |
| Medium bias and OCR noise | Length, style and scan errors can create differences by themselves | Score by `source` and `type`, filter on `flags`, and report with and without the three OCR'd films |
| API cost and text leaving the machine | The Claude labeller sends book and script passages | Preview, cap spend, confirm each run |

## Next steps

Phases 0 and 1 come first. Phase 2 can run alongside them.

### Phase 0: Write the tone definition
1. One page: the label set (for example dark, tense, warm, whimsical, melancholic, neutral, or valence by arousal), the unit (a scene or window, not a sentence), how it differs from emotion, and how it is scored.
2. State what tone needs from the sentiment and emotion stages.

**Done when:** both collaborators agree and it is in `CLAUDE.md`.

### Phase 1: Harry Potter gold labels
1. Sample about 600 sentences across all books, films and types, leaving out flagged rows. Oversample likely non-neutral ones, and keep a smaller set with the natural mix.
2. Label sentiment (positive, negative, neutral) and emotion (38 labels plus neutral and unsure, one main and up to two others, grouped into 7 classes on loading) on the same sentences.
3. Have a second person label about 100, and report Cohen's kappa.
4. Split 60% train, 20% validation, 20% test (360, 120, 120), and record the split.
5. Set a metric and stopping rule for each stage.

**Done when:** `1_preprocessing/goldlabel/emotion_labels_done.csv` (the file the scripts expect) and the split are saved.

### Phase 2: Check the scene links
1. Run `make_link_sheet.py`, fill it in, and score it.
2. Hand-check at least 30 links across films, including weak ones, and record precision.
3. Choose a cut-off or extra filter for comparisons.

**Done when:** precision and the cut-off are in `considerations.md`.

### Phase 3: Sentiment
1. Get a neutral class: run `validation/compare_neutral.py` on the train and validation rows, which compares SST-2 with a neutral cut-off against a ready-made three-class model. Score the review-trained baseline too, all by `source` and `type`.
2. Fine-tune on Harry Potter or literary data only if both neutral methods do badly. Agree what "badly" means first.
3. Score the test rows once, then relabel every sentence.

**Done when:** the stopping rule is met and the scores are recorded.

### Phase 4: Emotion
1. Train the DistilBERT model, then run the three-model vote on the validation rows. Add EmoLit as a fourth candidate (`3_emotion_analysis/emolit_evaluation.md`).
2. Test with and without the sentiment input.
3. Tune the vote rule, thresholds and context window. Consider fine-tuning on Harry Potter labels.
4. Report macro F1, per-class recall and precision, and the share left `uncertain`. Score the test rows once.
5. Label all sentences (`label_all.py --trial` first to estimate the time).

**Done when:** every eligible sentence has an emotion or `uncertain`, and recall is acceptable for the classes we plan to analyse. Merge or drop classes too rare to score.

### Phase 5: Tone
1. Hand-label the 300 windows, split 60/20/20 into train, validation and test (180, 60, 60).
2. Build features from the text and the emotion output: emotion mix, trajectory (rise, fall, volatility), narration share, intensity, word choice.
3. Compare against an average-of-emotions baseline, and test with and without the upstream input. Try rules, then a classifier, then an LLM judge.

**Done when:** the test windows are scored once and `tone` and `intensity` are filled.

### Phase 6: Book-to-film comparison
1. Rerun the comparisons at all three levels using the validated labels and filtered links.
2. Run `compatibility.py` and `make_charts.py`.
3. Report preserved, darker, lighter or no clear difference, each with a chance baseline and the matched count.

**Done when:** there is one chart per layer, each with its sample size.

### Phase 7: Cross-medium analysis (stretch)
Compare the same events across narration, dialogue and stage direction, and ask which shifts come from the medium and which from adaptation choices. Exploratory unless the earlier stages are validated.

## Open questions

- With several emotions per sentence, which score sets the stopping rule: macro F1 on the main emotion, or on all labels?

- Do we accept the draft tone labels, unit and scoring?
- Is a second annotator available?
- Is there an API budget for LLM labelling?
- What score counts as doing badly on sentiment, so that fine-tuning is worth it?
- Do we tune on all seven books, or start with a few (for example 1, 3 and 7)?
