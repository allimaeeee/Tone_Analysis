# Evaluating EmoLit (`lrei/roberta-base-emolit`) for our emotion layer

Sources: the model card and `results.txt` on Hugging Face, and the paper (Rei & Mladenić, 2023, *Detecting Fine-Grained Emotions in Literature*, Applied Sciences 13(13), 7502). Nothing here has been run on our data yet.

## What it is

- A RoBERTa-base classifier fine-tuned on **EmoLit**: sentences from **Project Gutenberg**, labelled with **38 emotions plus neutral**, multi-label.
- The training labels are **semi-supervised**. The authors used zero-shot textual entailment for weak labels, then trained per-emotion binary classifiers to pseudo-label about 200k sentences. The model is trained on those pseudo-labels, not on human annotation.
- Licence: MIT. Size: about 500 MB. Larger (`roberta-large-emolit`) and smaller (`distilroberta-base-emolit`) siblings exist.
- Reported on the authors' own human-labelled gold set: micro F1 0.60, **macro F1 0.59**, macro precision 0.58, macro recall 0.66. The paper reports similar F1 across model sizes, so the base model is a reasonable choice.

## Fit with our setup

Our emotion layer uses 7 classes: `joy, sadness, anger, fear, disgust, surprise, neutral`. EmoLit's 38 labels are finer. A candidate mapping, to be validated on our gold set:

| Ours | EmoLit labels that could map to it |
|---|---|
| joy | joy, amusement, excitement, relief, optimism, love, pride |
| sadness | sadness, grief, despair, disappointment, pain, nostalgia |
| anger | anger, annoyance, frustration, disapproval |
| fear | fear, nervousness |
| disgust | disgust |
| surprise | surprise |
| neutral | no label above threshold |

Several labels do not fit cleanly (admiration, approval, trust, caring, curiosity, doubt, calmness, courage, desire, guilt, and others). Whether to drop them, assign them to neutral, or keep them as extra features is a design decision.

## Pros

1. **Domain match is closer than anything else we have.** It is trained on literary prose, and our pilot models were trained on Reddit comments (GoEmotions) or similar. Narration and descriptive sentences are exactly where Reddit-trained models struggle.
2. **Richer vocabulary for the tone layer.** Labels such as `nervousness`, `calmness`, `courage`, `despair`, `doubt`, `nostalgia`, and `grief` are closer to what "tone" needs than seven basic emotions. We could keep the 38-dimensional output as features for tone even if the emotion layer reports 7 classes.
3. **Multi-label output** (several emotions can fire at once) fits the `secondary_emotions` column that already exists in our schema, and fits sentences that carry mixed feelings.
4. **Free to run, MIT licensed, and runs locally.** It sends no book or script text out and has no API cost, unlike the Claude labeller. It is the same size class as the models already in the vote (RoBERTa-base), so it fits the existing `combine_models.py` flow.
5. **Documented evaluation.** Per-class precision and recall are published in `results.txt`, so we know which labels are weak before running anything.
6. **Good performance on some classes we care about:** surprise (F1 0.74), anger (0.69), curiosity (0.81), desire (0.77), amusement (0.79).

## Cons

1. **Weak where our 7 classes need it most.** On the authors' gold set, `fear` has F1 0.40 (precision 0.42, recall 0.38), `disgust` has recall 0.38, and `joy` has recall 0.41. Fear and joy are central to a story like Harry Potter, so this directly affects the dark vs. light tone comparison.
2. **Labels are pseudo-labels, not human labels.** The model learns the weak labeller's mistakes. The paper's F1 is measured on a human gold set, but that set is small and the model's reported ceiling is about 0.59 macro F1.
3. **Era and style mismatch.** Project Gutenberg is public-domain, mostly 19th- and early-20th-century fiction. Harry Potter is contemporary children's fantasy, and its dialogue is informal. Archaic emotional vocabulary may be over-weighted.
4. **No fit to screenplays.** Stage directions ("Harry looks at Ron.") and OCR'd scripts are not literary prose. Since the book-vs-film comparison needs both sides labelled by the same model, a model that works for books but not for stage directions can create a spurious medium effect. This is the biggest risk for our research question.
5. **Sentence-only input.** It was not trained with preceding context. Our best pilot models used surrounding sentences, and speaker-labelled dialogue ("Harry: ...") is not in its training format.
6. **Output must be converted.** It is multi-label with 38 classes, so we need per-label thresholds (or one global one), a many-to-one mapping to our 7 classes, and a rule for neutral. Each choice changes results, and the tuning set must be separate from the test set. Check `problem_type` and activation in the model config before assuming sigmoid output.
7. **Low adoption.** The model page showed about 49 downloads and no likes, so there is little community validation. The paper is peer-reviewed but we know of no independent evaluation.
8. **Many labels with small support.** Several labels have 13 to 25 gold examples (faith, guilt, grief, gratitude, envy, pain). Their per-class scores are noisy, and some have high recall with very low precision (grief, nostalgia, envy), which will over-fire.

## Recommendation

Do not replace the current vote with EmoLit. Test it in three steps, all on the Harry Potter gold set from Phase 1 of `plan.md`:

1. **As a voter:** map to 7 classes and add it as a fourth model. Compare macro F1 and per-class recall against the existing three, and against the 2-of-3 vote. Pay attention to `fear`, `joy`, and `disgust`.
2. **By source type:** report scores separately for book narration, book dialogue, film dialogue, and film stage directions. If EmoLit is clearly better on book narration but worse on stage directions, it is not safe to use for the book-vs-film comparison, though it may still help as a tone feature.
3. **As a feature source for tone:** keep the full 38-label scores and see whether they improve a tone classifier over the 7-class output.

Start with the base model, since the paper reports similar results across sizes. Try `roberta-large-emolit` only if the base shows promise.
