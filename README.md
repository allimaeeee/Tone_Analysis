# Tone analysis: Harry Potter books vs. movies

Does a film keep the tone of its book? This project compares the seven Harry Potter books with the eight films (*Deathly Hallows* is two films) in three layers, each feeding the next: **sentiment**, then **emotion**, then **tone**.

**Status:** the data is built and has sentiment labels, which are not yet validated on Harry Potter. Emotion labelling has not been run in full, and tone has only a draft definition. Current comparison results are preliminary.

- [`next_steps.md`](next_steps.md): what to do next.
- [`plan.md`](plan.md): results so far, risks and the phased plan.
- [`CLAUDE.md`](CLAUDE.md): goals, data schema and conventions.
- [`considerations.md`](considerations.md): modelling trade-offs.

## Layout

Folders are numbered in the order they run.

| Folder | Purpose |
|---|---|
| `1_preprocessing/` | Raw PDFs (`raw/`), book and screenplay parsers, scene splitting and matching, hand-check sheet makers, the hand-label sheets and draft tone definition in `goldlabel/`, and the results in `output/`. |
| `2_sentiment_analysis/` | `label_sentiment.py` labels the dataset. `sentiment_analysis.py` (Naive Bayes) and `training/bert_sentiment.py` are baselines trained on review data. |
| `3_emotion_analysis/` | `training/` (fine-tune on GoEmotions), `validation/` (combine and check models), `testing/` (score against hand labels), `label_all.py`, `make_gold_sheet.py` and the hand labels in `labels/`. |
| `4_tone_analysis/` | Design notes (`tone.py`) and the tone sheet maker (`make_tone_sheet.py`). |
| `5_output_analysis_and_visuals/` | Book-vs-film comparisons and charts. |

`paths.py` holds the data and folder paths the scripts use.

## Setup (run from the project root)

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
brew install tesseract          # only to re-run the screenplay OCR
```

The first run of a model script downloads models from Hugging Face.

## Data

The main dataset is `1_preprocessing/output/harrypotter_all_sentences.csv`, with books and films stacked in one table (97,342 rows). Read it with `encoding="utf-8-sig"`.

It is already built. To rebuild it:

```bash
python3 1_preprocessing/harrypotter_to_sentences.py            # books  -> output/harrypotter_book_sentences.csv
python3 1_preprocessing/harrypotter_scripts_to_sentences.py    # films  -> output/harrypotter_movie_sentences.csv (OCR on 3 scanned scripts, cached)
python3 1_preprocessing/build_combined_dataset.py              # -> output/harrypotter_all_sentences.csv (adds scene links and sentiment)
```

**Speakers.** Film speakers come from the script. Book speakers are guessed (66% of dialogue rows have one), and `speaker_source` says how: `named`, `same_paragraph` or `turn`. Their accuracy is not yet measured: fill `goldlabel/speaker_check_todo.csv`, save it as `speaker_check_done.csv`, and run `python3 1_preprocessing/make_speaker_sheet.py --score`.

## Hand-labelling sheets

```bash
python3 3_emotion_analysis/make_gold_sheet.py     # 600 sentences -> 1_preprocessing/goldlabel/
python3 4_tone_analysis/make_tone_sheet.py        # 300 scene windows -> 1_preprocessing/goldlabel/
```

Already run. Neither overwrites an existing sheet.

Sentence sheet: label with the 38 emotions (plus neutral and unsure): the main one in `Emotion`, any others in `Also 1` and `Also 2`. Scripts group them into the seven classes when loading ([mapping](1_preprocessing/goldlabel/emotion_mapping.md)).

```bash
python3 3_emotion_analysis/validation/score_emolit.py   # needs the hand labels; validation rows unless --split test
```

## Neutral sentiment

```bash
python3 2_sentiment_analysis/validation/compare_neutral.py           # needs the hand labels (next_steps.md, Step 2)
```

## Emotion labelling

```bash
python3 3_emotion_analysis/training/train_emotion_model.py --trial   # quick check and time estimate
python3 3_emotion_analysis/training/train_emotion_model.py           # saves models/emotion_distilbert/ (not in git)
python3 3_emotion_analysis/label_all.py --trial                      # time estimate for labelling
python3 3_emotion_analysis/label_all.py                              # resumable
```

## Preliminary comparisons

```bash
python3 5_output_analysis_and_visuals/compare_books_movies.py        # EmoLit darkness, book vs. film
python3 5_output_analysis_and_visuals/compare_characters_scenes.py   # run after the one above
```

`compatibility.py` and `make_charts.py` need the output of `label_all.py`.

## Testing with Claude

`3_emotion_analysis/testing/test_claude.py` sends book and script text to the Claude API, which costs money. Run it with `--preview` first to see what would be sent.
