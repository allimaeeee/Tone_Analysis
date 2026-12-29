"""
Score EmoLit on the Harry Potter hand labels, letting each sentence have several emotions.

    python3 3_emotion_analysis/validation/score_emolit.py

Each of EmoLit's 38 emotions is grouped into our seven (TO7 in combine_emolit.py). Every feeling scoring at least
--cutoff is predicted, and "neutral" if none does. The validation rows are read unless --split test is given.
The default cut-off of 0.5 is not tuned.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))

import paths  # noqa: F401  (puts the stage folders on sys.path)
from emotion_common import add_split_option, load_gold, score_sets
from combine_emolit import EMOLIT, FEELINGS, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cutoff", type=float, default=0.5)
    add_split_option(parser)
    args = parser.parse_args()

    df = load_gold(args.split)
    p = scores(EMOLIT, df["SENTENCE TO LABEL"].tolist())
    guess = [{f for f, x in zip(FEELINGS, row) if x >= args.cutoff} or {"neutral"} for row in p]
    m = score_sets(df["emotions"].tolist(), guess)
    print(f"{len(df)} {args.split} sentences, cut-off {args.cutoff}")
    print(f"  macro F1 {m['macro_f1']:.2f} | any match {m['any_match']:.0%} | exact {m['exact']:.0%}")
    print("  recall per emotion:", {e: round(r, 2) for e, r in m["recall"].items()})


if __name__ == "__main__":
    main()
