"""Compare the trained emotion model against the lexicon, on coaching speech.

A model that scores well on held-out GoEmotions can still be worse than
``backend/analysis/emotion.py`` on an actual coaching turn: GoEmotions is
short Reddit comments, and a coaching turn is long, reflective and often
carries two feelings at once. Shipping on the training-distribution score
alone would be how you "fix" emotion detection and make it worse.

So the decision is made here, against
``tests/data/emotion_eval.json`` - hand-labelled turns from the bundled
session. Small (20 examples, one annotator), and it says so; it is a
guard against a clearly wrong model, not a leaderboard.

Usage::

    python training/eval_emotion_on_coaching.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.analysis import emotion as lexicon  # noqa: E402
from tests.fixtures import TURNS  # noqa: E402
from training.common import PROJECT_ROOT  # noqa: E402

EVAL_PATH = PROJECT_ROOT / "tests" / "data" / "emotion_eval.json"


def load_eval() -> list[tuple[str, str]]:
    payload = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    return [
        (TURNS[row["turn"] - 1][1], row["emotion"])
        for row in payload["examples"]
    ]


def score(name: str, predict, examples) -> dict:
    """Top-1 accuracy, plus how often the right label is in the top 2.

    Top-2 matters because several of these turns genuinely carry two
    feelings ("heavy. But also weirdly a relief"), and the report shows a
    distribution, not just an argmax.
    """
    hits = top2 = abstained = 0
    rows = []
    for text, expected in examples:
        distribution = predict(text) or {}
        ranked = sorted(distribution.items(), key=lambda kv: -kv[1])
        if not ranked:
            abstained += 1
            rows.append((expected, "(none)", text))
            continue
        best = ranked[0][0]
        if best == expected:
            hits += 1
        if expected in {label for label, _ in ranked[:2]}:
            top2 += 1
        rows.append((expected, best, text))

    total = len(examples)
    print(f"\n{name}")
    print(f"  top-1 {hits}/{total} = {hits / total:.0%}   "
          f"top-2 {top2}/{total} = {top2 / total:.0%}   "
          f"no prediction: {abstained}")
    for expected, got, text in rows:
        mark = "ok  " if expected == got else "MISS"
        print(f"    {mark} expected {expected:<11} got {got:<11} | {text[:52]}")

    return {"top1": hits / total, "top2": top2 / total, "abstained": abstained}


def main() -> int:
    examples = load_eval()
    print(f"{len(examples)} hand-labelled coaching turns from {EVAL_PATH.name}")

    results = {}
    results["lexicon"] = score(
        "Heuristic lexicon (backend/analysis/emotion.py)",
        lexicon.analyze_text_emotion,
        examples,
    )

    try:
        from models.emotion_recognition.inference import EmotionRecognitionModel

        model = EmotionRecognitionModel(PROJECT_ROOT / "models" / "emotion_recognition")
        state = model.status.to_dict().get("state")
        if state == "trained":
            results["trained"] = score(
                f"Trained model ({state})", model.predict, examples
            )
        else:
            print(f"\nNo trained emotion model present (state={state}).")
    except Exception as exc:
        print(f"\nCould not load the trained model: {exc}")

    if len(results) == 2:
        lex, trn = results["lexicon"], results["trained"]
        print("\n" + "=" * 62)
        print(f"lexicon  top-1 {lex['top1']:.0%}  top-2 {lex['top2']:.0%}")
        print(f"trained  top-1 {trn['top1']:.0%}  top-2 {trn['top2']:.0%}")
        if trn["top1"] > lex["top1"]:
            print("\nThe trained model wins on this domain. Ship it.")
        elif trn["top1"] == lex["top1"]:
            print("\nTied on top-1. Prefer the lexicon: it abstains when there "
                  "is no signal, which keeps 'no emotion detected' honest.")
        else:
            print("\nThe trained model is WORSE on coaching speech than the "
                  "lexicon it would replace. Do not ship it as-is.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
