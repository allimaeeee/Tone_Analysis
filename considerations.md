# Considerations

Running notes on modelling choices and their trade-offs. Details live in the linked files.

## Tone labels (draft)

Full definition: `1_preprocessing/goldlabel/tone_definition.md`. Not yet agreed or tested.

- Darkness and intensity scales answer "which direction and by how much", which categories alone cannot.
- Seven modes may leave some too rare to score with 60 test windows.
- Scenes are already the matching unit, but film scenes vary widely in length.
- Film tone is judged from screenplay text only, so it misses music, acting and images.

## Gold label sampling

- 400 sentences are picked for an emotion word or "!" so rare classes show up; 200 are random. Scores on all 600 do not reflect the natural mix, and the picked rows favour feelings stated outright. Report the random 200 separately (`sample` in `1_preprocessing/goldlabel/emotion_labels_key.csv`).
- No model picks rows, so no candidate model is favoured.

## Train, validation and test split

- Both gold sets are split 60/20/20 by `split_rows` in `emotion_common.py`: sentences 360, 120, 120 within each kind of row; tone windows 180, 60, 60 over books, films and story position.
- Train is only needed if something is fine-tuned on Harry Potter. Validation chooses settings, and test is scored once.
- The cost: 120 test and 120 validation sentences are still small, so rare emotions will have few examples and close scores cannot be ranked.
- Scoring scripts read the validation rows unless run with `--split test`. `compare_neutral.py` reads train and validation.
- The tone sheet was doubled from 150 to 300 windows so that test has 60. With seven modes, the rarer ones may still have fewer than 10 test examples, the point at which the tone definition says to merge them.

## Several emotions per sentence

- Gold rows have one main emotion and up to two others, chosen from the 38 and grouped into seven on loading. The fine labels are kept, so they can be regrouped or used for tone later. Keeping one main emotion means single-label models and earlier scoring still apply.
- The grouping is a modelling choice: for example doubt and curiosity count as surprise, desire and approval as joy, embarrassment as sadness. Calmness, boredom and indifference count as neutral, and one of them as the main label gives way to the first other feeling.
- More choices will probably lower labeller agreement on the exact label. Report kappa on the seven classes, and on the 38 if wanted.
- EmoLit's 38 labels are grouped to seven, so two fine labels in one class count once.
- Single-label models cannot match a second emotion, so their scores on all labels are capped.
- `label_all.py` still writes one emotion, leaving `secondary_emotions` empty.
- Agreement needs a yes/no Cohen's kappa per emotion, not one kappa over classes.

## Book speakers

Based on Cuesta-Lazaro et al. 2022, "What does the sea say to the shore?" ([ACL](https://aclanthology.org/2022.acl-long.400/)). Their neural model is not used (no code linked in the paper); three of its findings are applied as rules.

- **Same paragraph:** an unnamed quote takes the name given to another quote in the paragraph (+1,363 rows). The paper found quotes in a paragraph rarely change speaker (under 5% of multi-span paragraphs).
- **Turn-taking:** a paragraph that is only speech takes the speaker from two paragraphs back (+952 rows). The old version of this rule never fired.
- **Name variants:** listed by hand in `speaker_names.py`, which avoids merging relatives. Book speaker names went from 291 to 188. Raw names stay in `speaker_raw`. "Crouch" and "Longbottom" are ambiguous and left apart.
- **Trade-off:** more coverage, probably lower accuracy. A spot check by Claude (not gold labels) found 29 of 30 paragraph fills right and about 22 of 25 turn fills. Named speakers have not been checked. Filter on `speaker_source` if a group scores badly.

## Neutral class for sentiment

**Problem:** SST-2 has only positive and negative, so every sentence gets one of them.

**Decision:** on the train and validation rows (neither method is trained on them), compare (a) SST-2 with `|sentiment_score|` below a cut-off counted as neutral, and (b) `cardiffnlp/twitter-roberta-base-sentiment-latest`, which has a neutral class. Fine-tune only if both do badly. Script: `2_sentiment_analysis/validation/compare_neutral.py`.

- The cut-off is chosen by 5-fold cross-validation, so it is not scored on the rows that set it.
- Watch per-class recall and the scores by `source` and `type`, not only overall macro F1.
- The three-class model is trained on tweets, so it is also out of domain.
- It is pinned to a commit that adds safetensors weights (from Hugging Face's conversion bot), because the main branch will not load with torch older than 2.6.

**Open:** not run yet (no sentiment gold labels), and "badly" has no number.

## GoEmotions or EmoLit for emotion

`train_emotion_model.py` fine-tunes DistilBERT on GoEmotions. EmoLit is a ready-made model compared against it.

| | GoEmotions | EmoLit |
|---|---|---|
| Text | Reddit comments | Project Gutenberg fiction |
| Labels | Assigned by people | Machine-generated (pseudo-labels), tested on a human-labelled set |
| Emotions | 27 plus neutral | 38 plus neutral |
| Fit to Harry Potter | Short, informal, internet writing | Literary prose, mostly older |
| Screenplays | Not trained on them | Not trained on them |

- **For GoEmotions:** human labels are more trustworthy to learn from, it includes neutral examples, and our seven classes follow its own grouping.
- **Against:** book narration reads nothing like a Reddit comment. A model that handles dialogue better than narration could create a book-vs-film difference that isn't real.
- **So far:** on 59 Harry Potter sentences, macro F1 on seven classes was 0.40 for EmoLit (0.5 threshold) and 0.30 for the GoEmotions DistilBERT (`plan.md`). Too small to rank them; `disgust` has one example.
- **Decision (proposed):** not a replacement. Keep both as candidates and compare them on the validation rows, split by narration, dialogue and stage direction.
- **Hand-labelling list:** a separate choice. We label with EmoLit's 38; GoEmotions' list is shorter and easier to use, but lacks labels such as despair and nostalgia, so EmoLit could not be scored label by label. Both group into the same seven. Any change should happen before labelling starts.

## EmoLit (`lrei/roberta-base-emolit`) for the emotion layer

Full write-up: `3_emotion_analysis/emolit_evaluation.md`. Scored on 59 hand-labelled Harry Potter sentences only (`plan.md`); not yet on the new gold set.

**What it is:** RoBERTa-base fine-tuned on Project Gutenberg sentences, with 38 emotions plus neutral, multi-label. Its labels are semi-supervised pseudo-labels. Reported macro F1 is 0.59 on the authors' human-labelled gold set. MIT licence, about 500 MB.

### Pros
- Trained on literary prose, so it is closer in domain than the Reddit-trained models.
- Fine-grained labels (nervousness, calmness, courage, despair, doubt, nostalgia, grief) are closer to what the tone layer needs.
- Multi-label output fits our `secondary_emotions` column.
- Free, local, and nothing is sent out, unlike the Claude labeller.
- Per-class results are published, so weak labels are known in advance.
- Strong on surprise (F1 0.74), anger (0.69), curiosity, desire, and amusement.

### Cons
- Weak on classes we need: fear (F1 0.40), disgust (recall 0.38), joy (recall 0.41).
- Training labels are pseudo-labels, with a ceiling of about 0.59 macro F1.
- Gutenberg text is mostly 19th and early 20th century, while Harry Potter is modern and informal.
- Not trained on screenplays or stage directions. This can create a false medium effect in the book-vs-film comparison.
- Sentence-only input, with no context and no speaker-prefixed dialogue format.
- Needs thresholds, a 38-to-7 mapping, and a neutral rule, and each choice changes results.
- Low adoption (about 49 downloads, no likes) and no independent evaluation that we know of.
- Many labels have small support (13 to 25 examples), and some over-fire (grief, nostalgia, envy: high recall, low precision).

### Decision (proposed)
Do not replace the current 3-model vote. On the Harry Potter gold set:
1. Add it as a fourth voter and compare macro F1 and per-class recall, especially fear, joy, and disgust.
2. Score it separately by source: book narration, book dialogue, film dialogue, film stage directions. If it fails on stage directions, do not use it for the book-vs-film comparison.
3. Keep the full 38-label scores as candidate features for the tone layer.

### Open items
- Confirm the model's output activation (sigmoid vs. softmax) from its config before thresholding.
- Decide how to treat labels that do not map to our 7 (drop, neutral, or keep as tone features).
