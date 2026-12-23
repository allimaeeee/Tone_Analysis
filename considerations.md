# Considerations

Running notes on modelling choices and their trade-offs. Details live in the linked files.

## EmoLit (`lrei/roberta-base-emolit`) for the emotion layer

Full write-up: `3_emotion_analysis/emolit_evaluation.md`. Not yet run on our data.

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
