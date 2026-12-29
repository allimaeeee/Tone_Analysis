# Tone definition (draft, not yet agreed)

**Tone** is the stance a passage takes toward what it shows: how the author or screenwriter wants the situation to feel. It is judged from word choice, what is dwelt on, and how the passage moves.

## Unit

A **window** is one scene: a `scene_id` (a "book unit" or a movie scene).

- Movie scenes over 30 rows are cut into pieces of about 15.
- Windows under 5 rows are not labelled.
- Scene headings and transitions do not count as rows.

The median is 14 rows for movie scenes (range 1 to 432) and 13 for book units.

## Labels

Each window gets three labels.

| Label | Values | Column |
|---|---|---|
| **Darkness** | -2 light, -1 mostly light, 0 balanced, 1 mostly dark, 2 dark | `darkness` (new) |
| **Intensity** | 0 calm, 1 mild, 2 strong, 3 extreme | `intensity` |
| **Mode** (the main one) | see below | `tone` |

| Mode | The passage presents the situation as | Typical case |
|---|---|---|
| `warm` | safe, affectionate | Christmas at the Burrow |
| `playful` | funny, mischievous | the twins' jokes |
| `wondrous` | marvellous, new | first sight of Hogwarts |
| `tense` | threatening, uncertain | sneaking past a guard |
| `hostile` | conflict, cruelty, contempt | a clash with Snape or Malfoy |
| `somber` | loss, grief, regret | after a death |
| `neutral` | matter-of-fact | arrangements, plain explanation |

If two modes fit, pick the one that holds at the end of the window.

## How tone differs from emotion

| | Emotion | Tone |
|---|---|---|
| Whose | a character or speaker | the author or screenwriter |
| Unit | one sentence | one window |
| Example: a frightened character in a comic chase | `fear` | `playful`, mostly light |

Tone is **not** the average or most common emotion.

## Labelling

- Read the whole window, plus the one before it for context. Judge only the window.
- Do not look at model output, or at the matched scene in the other medium.
- Films are judged from the screenplay text only. Music, acting and images are out of scope.
- Label 300 windows across books, films and story positions: split 60% train, 20% validation, 20% test (180, 60, 60).
- A second person labels at least 40 of them.

## Scoring

| Label | Metric |
|---|---|
| Darkness, intensity | Quadratic weighted kappa (main), mean absolute error |
| Mode | Macro F1 and per-class recall |

- **Human agreement** is scored the same way. If kappa is below 0.6, revise the definition before modelling.
- **Baselines:** the most common label, and the average of the window's emotions.
- **A model is good enough** if it beats both baselines on the test windows and is within 0.15 of human agreement. Test windows are scored once.
- Report `book` and `movie` separately. Merge modes with fewer than 10 test examples.

**Book vs. film:** change = film darkness minus book darkness, over linked scenes. Report the mean, the matched count, a 95% range and a shuffle test.

## What tone needs from earlier stages

- The sentence text, type (narration, dialogue, stage direction) and order.
- Emotion probabilities for every sentence, not only the top label.
- Sentiment scores, kept only if tone scores better with them than without.
