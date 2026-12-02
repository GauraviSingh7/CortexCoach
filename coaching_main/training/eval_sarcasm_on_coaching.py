"""Compare the trained sarcasm model against the rule-based detector.

Ground truth is the bundled session: ``tests/fixtures.py`` records that
turns 8 and 10 are sarcastic and the other 38 are not. That is a real
labelled set for the target domain, which is what matters here - a
headline-trained model can separate sarcastic headlines perfectly and
still miss "Clearly that worked out great for me", which is the exact
complaint in the review.

The bar is high and already met: ``backend/analysis/sarcasm.py`` catches
both, with no false positives. A trained model has to match that to be
worth shipping, because a false positive on a coaching report - telling a
coach their client was being sarcastic when they were sincere - is worse
than a miss.

Usage::

    python training/eval_sarcasm_on_coaching.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.analysis.sarcasm import SARCASM_THRESHOLD, SarcasmAnalyzer  # noqa: E402
from tests.fixtures import SARCASTIC_TURNS, TURNS  # noqa: E402
from training.common import PROJECT_ROOT  # noqa: E402


def evaluate(name: str, score_fn, threshold: float) -> dict:
    """Report true/false positives against the fixture's ground truth."""
    truth = set(SARCASTIC_TURNS)
    detected, scores = set(), {}

    for index, (_, text) in enumerate(TURNS, start=1):
        value = score_fn(text)
        if value is None:
            continue
        scores[index] = value
        if value >= threshold:
            detected.add(index)

    true_positives = sorted(detected & truth)
    false_positives = sorted(detected - truth)
    missed = sorted(truth - detected)

    print(f"\n{name}  (threshold {threshold})")
    print(f"  caught      {true_positives} of {sorted(truth)}")
    print(f"  false alarm {false_positives or 'none'}")
    print(f"  missed      {missed or 'none'}")
    for turn in sorted(truth):
        print(f"    turn {turn}: score {scores.get(turn, float('nan')):.2f}  "
              f"| {TURNS[turn - 1][1][:58]}")
    if false_positives:
        for turn in false_positives[:5]:
            print(f"    FP turn {turn}: score {scores[turn]:.2f}  "
                  f"| {TURNS[turn - 1][1][:58]}")

    return {
        "true_positives": len(true_positives),
        "false_positives": len(false_positives),
        "missed": len(missed),
    }


def main() -> int:
    analyzer = SarcasmAnalyzer()
    heuristic = evaluate(
        "Rule-based (backend/analysis/sarcasm.py)",
        lambda text: analyzer.analyze(text).score,
        SARCASM_THRESHOLD,
    )

    try:
        from models.sarcasm_detection.inference import SarcasmDetectionModel

        model = SarcasmDetectionModel(PROJECT_ROOT / "models" / "sarcasm_detection")
        state = model.status.to_dict().get("state")
        if state != "trained":
            print(f"\nNo trained sarcasm model present (state={state}).")
            return 0
        trained = evaluate(f"Trained LSTM ({state})", model.predict, 0.5)
    except Exception as exc:
        print(f"\nCould not load the trained model: {exc}")
        return 0

    print("\n" + "=" * 62)
    print(f"rule-based  caught {heuristic['true_positives']}/2, "
          f"{heuristic['false_positives']} false positive(s)")
    print(f"trained     caught {trained['true_positives']}/2, "
          f"{trained['false_positives']} false positive(s)")

    better = (
        trained["true_positives"] > heuristic["true_positives"]
        and trained["false_positives"] <= heuristic["false_positives"]
    ) or (
        trained["true_positives"] == heuristic["true_positives"]
        and trained["false_positives"] < heuristic["false_positives"]
    )

    if better:
        print("\nThe trained model wins on this domain. Ship it.")
    else:
        print("\nThe trained model does not beat the rule-based detector on "
              "coaching speech. Keep the heuristic; remove the artifacts or "
              "leave them for a future retrain with conversational data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
