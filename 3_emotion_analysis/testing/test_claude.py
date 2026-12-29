"""
Ask Claude to label the hand-labelled sentences, then compare it with your labels.

    python3 3_emotion_analysis/testing/test_claude.py --preview   # show what would be sent; sends nothing
    python3 3_emotion_analysis/testing/test_claude.py             # asks before sending, then runs the test

This sends short passages from the Harry Potter books and scripts to the Claude API and costs
a little money. Your own labels and notes are never sent.
Results go to 3_emotion_analysis/labels/emotion_claude_results.csv.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "paths.py").exists())))
from typing import Literal

import anthropic
import pandas as pd
from pydantic import BaseModel, ValidationError

import paths  # noqa: E402,F401  (puts 3_emotion_analysis/ on sys.path for the import below)
from emotion_common import add_split_option, EMOTIONS, LABELS, load_gold, score

MODEL = "claude-opus-5-6"
PRICES = {  # dollars per million tokens: (input, output), December 2026
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# The same rules as the "How to label" tab, plus the "label the speaker" rule.
INSTRUCTIONS = """You label the emotion in sentences from the Harry Potter books and movie scripts.

What is the speaker or character feeling in the sentence?
- For dialogue, label the person speaking, not the listener.
- For narration in the books, label the character whose feeling is being described, usually Harry, whose
  point of view the narration mostly follows.
- For stage directions, label the character being described.
- Use the sentences before and after to understand it, but label only the marked sentence.
- If there are two emotions, pick the stronger one.
- If there is no clear emotion, choose neutral. Many sentences are neutral.

Emotions:
- joy: happiness, love, relief, pride, amusement
- sadness: grief, loneliness, disappointment, guilt
- anger: rage, annoyance, resentment, defiance
- fear: terror, worry, nervousness, dread
- disgust: revulsion, contempt, being repelled
- surprise: shock, disbelief, being caught off guard
- neutral: facts, actions or description with no clear feeling"""


class Label(BaseModel):
    emotion: Literal["joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral"]


def build_question(row):
    """The text sent for one sentence. It must never include the hand label."""
    return (f"From: {row['From']}\nType: {row['Type']}\nSpeaker: {row['Speaker'] or 'not given'}\n\n"
            f"<before>\n{row['Just before']}\n</before>\n"
            f"<sentence_to_label>\n{row['SENTENCE TO LABEL']}\n</sentence_to_label>\n"
            f"<after>\n{row['Just after']}\n</after>")


def ask(client, model, question):
    """Return (emotion or None, which model answered or the problem, input tokens, output tokens)."""
    options = {}
    if not model.startswith("claude-haiku"):
        # If a safety filter declines a sentence, let another Claude model answer it.
        options = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    used_in = used_out = 0
    problem = "no answer"
    for _ in range(2):  # one more try if the answer doesn't fit the format
        try:
            reply = client.beta.messages.parse(
                model=model, max_tokens=4000, system=INSTRUCTIONS,
                messages=[{"role": "user", "content": question}],
                output_config={"effort": "low"}, output_format=Label, **options)
        except ValidationError:
            problem = "answer did not fit the format"
            continue
        used_in += reply.usage.input_tokens
        used_out += reply.usage.output_tokens
        if reply.stop_reason == "end_turn" and reply.parsed_output:
            return reply.parsed_output.emotion, reply.model, used_in, used_out
        problem = f"no usable answer ({reply.stop_reason})"
        if reply.stop_reason == "refusal":
            break
    return None, problem, used_in, used_out


def show(name, truth, guesses):
    s = score(truth, guesses)
    right = sum(t == g for t, g in zip(truth, guesses))
    print(f"  {name:<28} {right}/{len(truth)} right ({s['accuracy']:.0%})"
          f" | macro F1 {s['macro_f1']:.2f} | neutral or not {s['neutral_or_not']:.0%}")


def report(df):
    """Compare every model on exactly the same sentences."""
    df = df[df["claude"].notna()]
    truth = df["Emotion"].tolist()
    print(f"\nHow often each one matches your label ({len(df)} sentences)")
    show("always neutral", truth, ["neutral"] * len(df))
    for name, file in (("ready-made, with context", "emotion_model_results.csv"),
                       ("your DistilBERT, sentence only", "emotion_distilbert_results.csv")):
        path = LABELS / file
        if path.exists():
            column = "model_with_context" if "ready" in name else "model"
            other = pd.read_csv(path).set_index("#")[column].reindex(df["#"])
            if other.notna().all():
                show(name, truth, other.tolist())
    show("Claude", truth, df["claude"].tolist())
    print("\nRows = your label, columns = Claude")
    print(pd.crosstab(df["Emotion"], df["claude"]).to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="show what would be sent; sends nothing")
    parser.add_argument("--model", default=MODEL, choices=PRICES)
    add_split_option(parser)
    args = parser.parse_args()

    df = load_gold(args.split)
    questions = [build_question(row) for _, row in df.iterrows()]
    price_in, price_out = PRICES[args.model]
    # Rough guess: 3 characters per token, 300 extra tokens for the format, 400 tokens per answer.
    guess = sum((len(INSTRUCTIONS) + len(q)) / 3 + 300 for q in questions) * price_in / 1e6 \
        + len(questions) * 400 * price_out / 1e6
    print(f"{len(questions)} sentences to {args.model}, roughly ${guess:.2f}")

    if args.preview:
        print(f"\n--- instructions ---\n{INSTRUCTIONS}\n\n--- first sentence ---\n{questions[0]}")
        print("\nNothing was sent.")
        return
    if input("Send them to the Claude API? Type yes to continue: ").strip().lower() not in ("y", "yes"):
        print("Stopped. Nothing was sent.")
        return

    client = anthropic.Anthropic(max_retries=5)
    try:
        # The first sentence goes alone, so a setup problem shows up before the rest are sent.
        answers = [ask(client, args.model, questions[0])]
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(ask, client, args.model, q) for q in questions[1:]]
            try:
                for job in jobs:
                    answers.append(job.result())
                    if len(answers) % 20 == 0:
                        print(f"  {len(answers)} done", flush=True)
            except BaseException:
                pool.shutdown(cancel_futures=True)  # don't pay for the rest
                raise
    except anthropic.AuthenticationError:
        raise SystemExit("Your sign-in or API key wasn't accepted. Check it and try again.")
    except anthropic.PermissionDeniedError as e:
        raise SystemExit(f"Your account isn't allowed to do this: {e.message}")
    except anthropic.RateLimitError:
        raise SystemExit("Too many requests. Wait a few minutes and run it again.")
    except anthropic.APIStatusError as e:  # includes running out of credit
        raise SystemExit(f"The Claude API returned an error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        raise SystemExit("Couldn't reach the Claude API. Check your internet connection.")
    except (anthropic.AnthropicError, TypeError) as e:
        raise SystemExit(f"Couldn't start. Have you signed in or set ANTHROPIC_API_KEY?\n  {e}")

    df["claude"], df["answered_by"], used_in, used_out = zip(*answers)
    LABELS.mkdir(parents=True, exist_ok=True)
    df[["#", "From", "Type", "Speaker", "SENTENCE TO LABEL", "Emotion", "claude", "answered_by"]].to_csv(
        LABELS / "emotion_claude_results.csv", index=False, encoding="utf-8-sig")
    cost = sum(used_in) * price_in / 1e6 + sum(used_out) * price_out / 1e6
    print(f"Finished. Cost: about ${cost:.2f}")
    missing = df["claude"].isna().sum()
    if missing:
        print(f"{missing} sentences got no answer and are left out (see answered_by in the results file).")
    if missing < len(df):
        report(df)


if __name__ == "__main__":
    main()
