# Plan

Assessment of where the project stands as of 2026-12-23, and what to do next. See `CLAUDE.md` for goals and conventions.
Modelling trade-offs and decisions are tracked in `considerations.md`.

## Where we are

**Preprocessing: done for Harry Potter.**
- Books: 104,798 sentences across 7 books, split into narration and dialogue, with chapter, scene-break, and heuristic speaker columns.
- Films: 30,190 rows across 8 films, with dialogue, stage directions, parentheticals, scene headings, and transitions. Three films went through OCR.
- Known weak spots: speaker attribution is heuristic, OCR text is noisy, and a scene break that falls on a page boundary is invisible.

**Emotion layer: pipeline exists, but only for Hunger Games.**
- The pilot hand-labelled about 590 sentences, fine-tuned DistilBERT on GoEmotions, and combined it with two off-the-shelf models (DistilRoBERTa and RoBERTa-large) by 2-of-3 vote. Disagreement becomes `uncertain`.
- `label_all.py` labels every row with resumable progress.
- The scripts are not yet ported. They hard-code Hunger Games prompts, paths, and column names (`scene_id`, `pov_character`). The folder reorganisation also broke their imports and data paths.
- There are **no Harry Potter gold labels**, so there is no valid accuracy figure for HP.

**Sentiment layer: baseline only.**
- From-scratch Naive Bayes and a DistilBERT baseline, trained on amazon/imdb/yelp review data (binary). It is useful for learning the method, but it is out-of-domain for fiction.
- `sentiment_analysis.py` ends in pseudocode for a K-class version. We have not decided whether sentiment stays a standalone layer or becomes a derived feature (for example, valence from the emotion output).

**Tone layer: not started.**
- `tone.py` is a 20-line design sketch. There is **no operational definition of tone**: no label set, no features, and no way to measure it. This is the biggest risk to the project.

**Comparison and visuals: built on Hunger Games.**
- `compatibility.py` aligns movie dialogue to book chapters by rare shared words, then compares chapter-level emotion profiles against a shuffle baseline. The pilot matched roughly 52 to 64% of movie lines to chapters and compared 14 to 23 chapters per story.
- It assumes one film per book and `scene_id` columns, and it has not been run on HP.

**Repo hygiene.**
- The working tree shows the old flat layout deleted and the new folders untracked, so nothing from the reorganisation is committed.
- `__pycache__` and `.DS_Store` are tracked, and there is no `.gitignore`.
- `requirements.txt` is missing `numpy`, `matplotlib`, `pydantic`, and `openpyxl`, which the scripts import.
- `next-steps.md` is stale. It is a list of to-dos from November.

## Risks

| Risk | Why it matters | Mitigation |
|---|---|---|
| Tone is undefined | Without a definition, the project's headline claim cannot be measured or checked | Phase 3 starts with a written definition and a small human-labelled tone set before any modelling |
| Emotion models trained on Reddit/GoEmotions may not read fantasy prose | Wizards, spells, and British narration differ from the pilot's domain | Re-validate on HP gold labels, and compare per-class recall with the pilot |
| Alignment is partial and uneven | Films cut most of the book, and later books are cut hardest, so "tone lost" may just mean "scene absent" | Report coverage beside every result, and compare only matched passages |
| Narration vs. stage direction is not like for like | Part of the medium effect is built into the data | Compare dialogue first, and treat narration to stage direction as a separate labelled analysis |
| OCR noise in 3 of 8 films | Garbage rows pollute emotion labels | Filter rows, spot-check OCR, and report results with and without the OCR'd films |
| API cost and text leaving the machine | The Claude labeller sends book and script passages | Preview, cap spend, and confirm before each run |

## Next steps

Phases run in order, and each ends with something checkable.

### Phase 0: Housekeeping (about half a day)
1. Commit the reorganisation. Add `.gitignore` (`__pycache__/`, `.DS_Store`, `models/`, `ocr_cache/`) and untrack the tracked junk.
2. Complete `requirements.txt`. Note the spaCy model and tesseract as external installs in the README or `requirements.txt`.
3. Fix imports and paths in `3_emotion_analysis/` and `5_output_analysis_and_visuals/` so they run from the new layout. Use one shared `paths.py` or `config.py`.
4. Replace `next-steps.md` with this plan, and delete `emotion-training.py` if it is still a stub.
5. Sanity-check the preprocessing: spot-check 20 random book chapters and 20 random scenes per film for correct splits, and measure the share of OCR garbage rows in the three scanned films.

### Phase 1: Harry Potter gold labels (about 1 to 2 days)
1. Draw a stratified sample, about 600 sentences. Cover all 7 books and 8 films, both types, and balance the likely emotions. Oversample non-neutral candidates so rare classes have enough examples, and keep the natural distribution for a second, smaller set.
2. Label with the pilot's guidelines: label the speaker, use surrounding sentences as context, and choose `neutral` when unclear. Have a second person label about 100 of them, and report inter-annotator agreement (Cohen's kappa).
3. Split into **tuning** and **test** halves. Do not touch the test half until Phase 2 ends.

### Phase 2: Emotion on Harry Potter (about 2 to 3 days)
1. Port the Hunger Games-specific prompts, column names, and context windows to the HP schema.
2. Run all three models on the gold set. Report macro F1 and per-class recall and precision, the confusion matrix, and coverage after the 2-of-3 vote (the `uncertain` rate).
3. Evaluate EmoLit as a fourth candidate voter and as a feature source for tone. See `considerations.md` (summary) and `3_emotion_analysis/emolit_evaluation.md` (full write-up); it needs a mapping from its 38 labels to our 7 and a multi-label threshold.
4. Decide what to tune using the tuning half: the vote rule, a confidence threshold, and whether to fine-tune on HP labels. The Claude labeller is a candidate as a fourth voter or an adjudicator, but cost-check it first.
5. Label all sentences (resumable), and save `confidence_score` and `method`.
6. Exit criterion: per-class recall on the held-out test half is acceptable for the classes we plan to analyse. If `disgust` or `surprise` are too rare to score, merge or drop them and say so.

### Phase 3: Tone (the core, and the least certain; about 1 to 2 weeks)
1. **Define tone** in one page: the label set (for example dark / tense / warm / whimsical / melancholic / neutral, or valence x arousal), the unit of analysis (scene or chapter window, not a single sentence), and how it differs from emotion. Get the other collaborator to agree before building.
2. Build features from the emotion layer: emotion mix, **trajectory** over a window (rise, fall, volatility), narration-to-dialogue ratio, intensity, and lexical cues. Do not use the emotion average alone.
3. Hand-label tone for about 100 to 150 windows, and score a baseline (emotion-mean) against the trajectory-aware version. If trajectory does not beat the mean, that is itself a finding.
4. Options for the tone labeller, in order of cost: rules and features, then a classifier on the hand labels, then an LLM judge validated against the hand labels.

### Phase 4: Sentiment and the layered story (about 2 to 3 days)
1. Decide the role of sentiment: a derived valence from emotion (recommended, since the amazon/imdb/yelp baseline does not transfer to fiction), or a separately validated model.
2. Show the three layers together on one passage as a worked example, so readers can see how sentiment, emotion, and tone differ.

### Phase 5: Book to film comparison (about 1 week)
1. Port `compatibility.py` to HP. Handle 8 films to 7 books (Deathly Hallows in two parts), scene-based film units, and the HP column names.
2. Evaluate alignment itself: hand-check a sample of matches for precision, and report coverage per film. Expect lower coverage for the later books.
3. Compare book and film at three levels: sentiment, emotion, and tone. Report preserved, darker, lighter, and "no clear difference", each with a chance baseline and the matched count.
4. Produce the charts: emotions through each story, tone kept by chapter, and per-film summaries.

### Phase 6: Cross-medium analysis (stretch)
Only if Phases 1 to 5 land. Compare the same events across narration, dialogue, and stage direction, and ask which shifts come from the medium (interior thought becomes silence or score) and which from adaptation choices (cuts and additions). Treat this as exploratory unless the earlier layers are validated.

## Open questions for the team
- What is the intended label set for tone? This blocks Phase 3.
- Is a second annotator available for agreement checks?
- What is the API budget for LLM labelling, if any?
- Do we analyse all 7 books, or start with 2 or 3 (for example 1, 3, 7) for a first full pass, then extend? Starting smaller reduces labelling and OCR risk.
- Is the pilot's "Hunger Games" work kept in the repo as a documented pilot, or removed once HP is running?
