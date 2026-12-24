# Tone analysis: Harry Potter books vs. movies

Does the movie keep the emotional tone of the book? Pipeline folders are numbered in the order they run.

| Folder | Purpose |
|---|---|
| `1_preprocessing/` | Raw PDFs (`raw/`), the book and screenplay parsers, the combined-dataset builder, and the results in `output/`. `legacy_hunger_games/` holds the old parsers from the previous scope. |
| `2_sentiment_analysis/` | Sentiment models (`sentiment_analysis.py`, `training/bert_sentiment.py`, sentiment training data). |
| `3_emotion_analysis/` | Emotion models: `training/` (GoEmotions data, fine-tuning), `validation/` (compare models with hand labels), `testing/` (held-out checks), `label_all.py`. |
| `4_tone_analysis/` | Tone labelling (`tone.py`). |
| `5_output_analysis_and_visuals/` | Charts and book-vs-movie compatibility (`make_charts.py`, `compatibility.py`). |

Stages 2-4 have `training/`, `tuning/`, `validation/` and `testing/` sub-folders (empty ones hold a `.gitkeep`).

## Rebuilding the data (run from the project root)
```
python3 1_preprocessing/harrypotter_to_sentences.py            # books  -> output/harrypotter_book_sentences.csv
python3 1_preprocessing/harrypotter_scripts_to_sentences.py    # movies -> output/harrypotter_movie_sentences.csv (OCR on 3 scanned scripts, cached)
python3 1_preprocessing/build_combined_dataset.py              # -> output/harrypotter_all_sentences.csv
```
Scripts in stages 2-5 still contain Hunger Games paths and names and need updating for the new data.
