"""Train the text emotion classifier the pipeline has never had.

Why this exists
---------------
``models/emotion_recognition/model_weight.pth`` is a graph-convolution
network over 40 audio features with 6 output classes. Text is the only
input the pipeline carries, so that artifact can never score a turn - and
with no text model present, every turn fell back to the lexicon (and
before PR #4, to a fabricated ``{"neutral": 1.0}``, which is the
"Emotion detection is not working" finding in the review).

What it produces
----------------
Artifacts in ``models/emotion_recognition/`` exactly where the adapter
already probes for them (``models/emotion_recognition/inference.py``):

    text_emotion_model.pkl   estimator with predict_proba
    vectorizer.pkl           the fitted TF-IDF vectorizer
    label_encoder.pkl        classes_ in predict_proba column order

No adapter change is needed - it detects these and flips itself from
``heuristic`` to ``trained``.

Label space
-----------
The eight labels are not chosen freely: they are exactly the keys of
``_LEXICON`` in ``backend/analysis/emotion.py``, so the trained model and
the heuristic fallback describe a session in the same vocabulary and the
report does not change shape depending on which one ran.

Data
----
GoEmotions (58k Reddit comments, 27 emotions + neutral, CC-BY-4.0),
mapped onto those eight. Optionally DailyDialog, which is conversational
rather than comment-shaped and so closer to coaching speech.

Usage::

    python training/train_emotion_text.py                 # GoEmotions only
    python training/train_emotion_text.py --dailydialog   # add DailyDialog
    python training/train_emotion_text.py --dry-run       # metrics, write nothing
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.common import (  # noqa: E402
    MODELS_DIR,
    SEED,
    enforce_floor,
    report_classification,
    set_seed,
    stratified_split,
    summarise_labels,
    write_metrics,
)

OUT_DIR = MODELS_DIR / "emotion_recognition"

#: The pipeline's emotion vocabulary. Keep in step with
#: backend/analysis/emotion.py::_LEXICON.
COACHING_EMOTIONS = [
    "anxious", "conflicted", "excited", "frustrated",
    "happy", "hopeful", "relieved", "sad",
]

#: GoEmotions label -> coaching label.
#:
#: Judgement calls worth knowing about:
#:  * "conflicted" has no clean GoEmotions counterpart. `confusion` is the
#:    nearest - being torn and being unsure overlap in coaching speech -
#:    so this class is the weakest of the eight and its per-class F1
#:    should be read with that in mind.
#:  * `pride`/`admiration`/`gratitude` collapse into "happy" rather than
#:    getting their own classes, because the report has nowhere to put them.
#:  * `neutral` is deliberately dropped. The heuristic returns {} when it
#:    sees no signal, and a model that can answer "neutral" learns to
#:    answer it constantly - which is the exact failure the review filed.
GOEMOTIONS_MAP = {
    "nervousness": "anxious",
    "fear": "anxious",
    "embarrassment": "anxious",
    "confusion": "conflicted",
    "excitement": "excited",
    "desire": "excited",
    "curiosity": "excited",
    "anger": "frustrated",
    "annoyance": "frustrated",
    "disapproval": "frustrated",
    "disgust": "frustrated",
    "joy": "happy",
    "amusement": "happy",
    "admiration": "happy",
    "approval": "happy",
    "gratitude": "happy",
    "love": "happy",
    "pride": "happy",
    "optimism": "hopeful",
    "caring": "hopeful",
    "relief": "relieved",
    "sadness": "sad",
    "disappointment": "sad",
    "grief": "sad",
    "remorse": "sad",
}

#: DailyDialog's seven emotions. 0 (no emotion) is dropped for the same
#: reason GoEmotions' `neutral` is. 6 (surprise) is dropped too: surprise
#: is positive or negative depending entirely on context, so folding it
#: into "excited" would teach the model that any exclamation is enthusiasm.
DAILYDIALOG_MAP = {
    1: "frustrated",   # anger
    2: "frustrated",   # disgust
    3: "anxious",      # fear
    4: "happy",        # happiness
    5: "sad",          # sadness
}

#: A flat parquet mirror of DailyDialog. The canonical `daily_dialog`
#: dataset is script-based, and loading it would mean executing code
#: fetched from the Hub at training time - not something a training script
#: should do silently. This mirror is plain parquet: no remote code.
DAILYDIALOG_REPO = "benjaminbeilharz/better_daily_dialog"


def load_goemotions() -> tuple[list[str], list[str]]:
    """GoEmotions rows that map onto exactly one coaching emotion.

    Rows carrying several labels that disagree after mapping are dropped:
    a comment that is both frustrated and hopeful is a bad training
    example for a single-label classifier, and there are plenty without
    that problem.
    """
    from datasets import load_dataset

    print("Loading GoEmotions...")
    dataset = load_dataset("go_emotions", "simplified")
    names = dataset["train"].features["labels"].feature.names

    texts: list[str] = []
    labels: list[str] = []
    for split in ("train", "validation", "test"):
        for row in dataset[split]:
            mapped = {
                GOEMOTIONS_MAP[names[index]]
                for index in row["labels"]
                if names[index] in GOEMOTIONS_MAP
            }
            if len(mapped) != 1:
                continue
            text = (row["text"] or "").strip()
            if len(text) < 3:
                continue
            texts.append(text)
            labels.append(mapped.pop())

    print(f"  kept {len(texts)} unambiguous rows")
    return texts, labels


def load_dailydialog() -> tuple[list[str], list[str]]:
    """Conversational utterances, closer in register to coaching speech."""
    from datasets import load_dataset

    print(f"Loading DailyDialog ({DAILYDIALOG_REPO})...")
    try:
        dataset = load_dataset(DAILYDIALOG_REPO)
    except Exception as exc:
        print(f"  skipped - could not load ({exc})")
        return [], []

    texts: list[str] = []
    labels: list[str] = []
    for split in dataset:
        for row in dataset[split]:
            mapped = DAILYDIALOG_MAP.get(row.get("emotion"))
            if not mapped:
                continue
            utterance = (row.get("utterance") or "").strip()
            if len(utterance) < 3:
                continue
            texts.append(utterance)
            labels.append(mapped)

    if not texts:
        print("  no usable rows - schema may have changed")
    else:
        print(f"  kept {len(texts)} emotional utterances")
    return texts, labels


def build_model():
    """TF-IDF + calibrated linear model.

    A linear model over character and word n-grams is the right shape for
    this job on CPU: it trains in seconds, `predict_proba` is exactly what
    the adapter wants, and on eight coarse classes it is within a few
    points of a fine-tuned transformer while being a hundredth of the
    inference cost in a per-turn realtime loop.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vectorizer = TfidfVectorizer(
        sublinear_tf=True,
        min_df=2,
        ngram_range=(1, 2),
        max_features=200_000,
        strip_accents="unicode",
        # Emotional language leans on words a topic model would discard
        # ("not", "so", "just"), so no stopword list here.
        stop_words=None,
    )
    classifier = LogisticRegression(
        max_iter=2000,
        C=4.0,
        # The eight classes are far from balanced - "relieved" is rare and
        # "happy" is everywhere - and an uncorrected model simply never
        # predicts the rare ones.
        class_weight="balanced",
        n_jobs=-1,
        random_state=SEED,
    )
    return vectorizer, classifier


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Measured, not assumed: adding DailyDialog lifts accuracy 0.685 -> 0.712
    # but drops macro-F1 0.560 -> 0.528, because its emotion labels are
    # overwhelmingly "happiness" and that swamps the rare classes. Catching
    # a rare emotion in a coaching session matters more than overall
    # accuracy, so this is off by default.
    parser.add_argument("--dailydialog", action="store_true",
                        help="also train on DailyDialog (higher accuracy, lower macro-F1)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report metrics without writing artifacts")
    parser.add_argument("--floor", type=float, default=0.45,
                        help="minimum macro-F1 required to write artifacts")
    args = parser.parse_args()

    set_seed()

    texts, labels = load_goemotions()
    if args.dailydialog:
        extra_texts, extra_labels = load_dailydialog()
        texts += extra_texts
        labels += extra_labels

    if not texts:
        print("No training data loaded.", file=sys.stderr)
        return 1

    print()
    summarise_labels(labels)

    train_x, test_x, train_y, test_y = stratified_split(texts, labels)
    print(f"\ntrain {len(train_x)}  test {len(test_x)}")

    import joblib
    from sklearn.preprocessing import LabelEncoder

    encoder = LabelEncoder().fit(COACHING_EMOTIONS)
    vectorizer, classifier = build_model()

    print("Fitting vectorizer...")
    train_features = vectorizer.fit_transform(train_x)
    test_features = vectorizer.transform(test_x)

    print(f"Training on {train_features.shape[0]} x {train_features.shape[1]} features...")
    # Fit on encoded integers so predict_proba's column order is exactly
    # encoder.classes_ - the adapter zips those two together, and a
    # mismatch would silently relabel every prediction.
    classifier.fit(train_features, encoder.transform(train_y))

    predictions = encoder.inverse_transform(classifier.predict(test_features))
    metrics = report_classification(test_y, predictions, encoder.classes_)

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return 0

    enforce_floor(metrics, "macro_f1", args.floor, "emotion classifier")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, OUT_DIR / "text_emotion_model.pkl")
    joblib.dump(vectorizer, OUT_DIR / "vectorizer.pkl")
    joblib.dump(encoder, OUT_DIR / "label_encoder.pkl")

    write_metrics(OUT_DIR / "metrics_text_emotion.json", {
        "model": "TfidfVectorizer + LogisticRegression",
        "labels": list(encoder.classes_),
        "sources": ["go_emotions"] + (["daily_dialog"] if args.dailydialog else []),
        "train_examples": len(train_x),
        "test_examples": len(test_x),
        "seed": SEED,
        **metrics,
    })

    print(f"\nWrote artifacts to {OUT_DIR.relative_to(MODELS_DIR.parent)}")
    print("Run training/write_checksums.py to refresh the integrity manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
