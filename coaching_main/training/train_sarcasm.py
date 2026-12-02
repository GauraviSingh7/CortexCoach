"""Retrain the sarcasm LSTM, and ship the tokenizer this time.

Why retrain rather than hunt for the lost file
----------------------------------------------
``models/sarcasm_detection/model_lstm.pkl`` is a working Keras network -
``Embedding(30000, 128) -> BiLSTM -> GlobalMaxPool -> Dense -> sigmoid``,
input length 20 - but the Keras ``Tokenizer`` it was trained with was
never committed. Without that vocabulary, text cannot be mapped to the
ids the embedding expects, and feeding it arbitrary ids produces
confident nonsense. The weights are therefore unusable, and the file that
would fix them is not recoverable from this repository.

So this retrains the same architecture from scratch and writes both
halves: the model *and* ``word_index.json``. The adapter
(``models/sarcasm_detection/inference.py``) detects the pair and flips
itself to ``trained``.

Architecture is deliberately unchanged, so the adapter's
``_to_sequence`` - which pads to 20 at the front and drops ids >= 30000,
mirroring Keras - stays correct without modification.

Data
----
* Sarcasm Headlines (Misra, ~28k, balanced, cleanly labelled). News
  headlines, so register-mismatched with speech, but by far the cleanest
  labels available.
* A tweet corpus, for something closer to conversational sarcasm.

Shipping is decided by ``training/eval_sarcasm_on_coaching.py``, not by
the held-out score - the heuristic currently catches both sarcastic
turns in the bundled session with no false positives, and that is the bar.

Usage::

    python training/train_sarcasm.py --dry-run
    python training/train_sarcasm.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.common import (  # noqa: E402
    MODELS_DIR,
    SEED,
    report_classification,
    set_seed,
    stratified_split,
    write_metrics,
)

OUT_DIR = MODELS_DIR / "sarcasm_detection"

#: Must match models/sarcasm_detection/inference.py.
VOCAB_SIZE = 30_000
SEQUENCE_LENGTH = 20
EMBEDDING_DIM = 128

HEADLINES_REPO = "raquiba/Sarcasm_News_Headline"
TWEETS_REPO = "nikesh66/Sarcasm-dataset"


def load_headlines() -> tuple[list[str], list[int]]:
    from datasets import load_dataset

    print(f"Loading sarcasm headlines ({HEADLINES_REPO})...")
    dataset = load_dataset(HEADLINES_REPO)

    texts: list[str] = []
    labels: list[int] = []
    seen: set[str] = set()
    for split in dataset:
        for row in dataset[split]:
            text = (row.get("headline") or "").strip()
            label = row.get("is_sarcastic")
            if not text or label is None:
                continue
            # This dataset ships with duplicates across its splits; left in,
            # they leak between train and test and inflate the score.
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            texts.append(text)
            labels.append(int(label))

    print(f"  kept {len(texts)} unique headlines "
          f"({sum(labels)} sarcastic, {len(labels) - sum(labels)} not)")
    return texts, labels


def load_tweets() -> tuple[list[str], list[int]]:
    """Tweets, for a register closer to speech than a news headline."""
    from datasets import load_dataset

    print(f"Loading sarcasm tweets ({TWEETS_REPO})...")
    try:
        dataset = load_dataset(TWEETS_REPO)
    except Exception as exc:
        print(f"  skipped - could not load ({exc})")
        return [], []

    texts: list[str] = []
    labels: list[int] = []
    for split in dataset:
        for row in dataset[split]:
            text = (row.get("Tweet") or "").strip()
            raw = str(row.get("Sarcasm (yes/no)", "")).strip().lower()
            if not text or raw not in {"yes", "no", "1", "0", "true", "false"}:
                continue
            texts.append(text)
            labels.append(1 if raw in {"yes", "1", "true"} else 0)

    print(f"  kept {len(texts)} tweets "
          f"({sum(labels)} sarcastic, {len(labels) - sum(labels)} not)")
    return texts, labels


def build_network():
    """The architecture the shipped artifact used, rebuilt.

    Kept identical on purpose: the adapter's token-to-id mapping assumes
    a 30k vocabulary, front-padding and length 20. Changing the network
    would mean changing the adapter, and the adapter is the part that is
    already known to be correct.
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        layers.Input(shape=(SEQUENCE_LENGTH,), dtype="int32"),
        layers.Embedding(VOCAB_SIZE, EMBEDDING_DIM, mask_zero=False),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.GlobalMaxPooling1D(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--no-tweets", action="store_true",
                        help="headlines only")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--floor", type=float, default=0.75,
                        help="minimum held-out macro-F1 required to write")
    args = parser.parse_args()

    set_seed()

    texts, labels = load_headlines()
    if not args.no_tweets:
        extra_texts, extra_labels = load_tweets()
        texts += extra_texts
        labels += extra_labels

    if not texts:
        print("No training data loaded.", file=sys.stderr)
        return 1

    train_x, test_x, train_y, test_y = stratified_split(
        texts, [str(label) for label in labels]
    )
    train_y = [int(value) for value in train_y]
    test_y = [int(value) for value in test_y]
    print(f"\ntrain {len(train_x)}  test {len(test_x)}")

    import numpy as np
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.preprocessing.text import Tokenizer

    # oov_token is omitted deliberately: the adapter drops unknown words
    # rather than mapping them to an OOV id, so training with one would
    # teach the network to rely on a token inference never produces.
    tokenizer = Tokenizer(num_words=VOCAB_SIZE, filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n')
    tokenizer.fit_on_texts(train_x)

    def to_sequences(batch: list[str]):
        return pad_sequences(
            tokenizer.texts_to_sequences(batch),
            maxlen=SEQUENCE_LENGTH, padding="pre", truncating="post",
        )

    train_sequences = to_sequences(train_x)
    test_sequences = to_sequences(test_x)

    model = build_network()
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    model.summary()

    from tensorflow import keras

    model.fit(
        train_sequences, np.array(train_y),
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )],
        verbose=2,
    )

    probabilities = model.predict(test_sequences, verbose=0).ravel()
    predictions = (probabilities >= 0.5).astype(int)
    metrics = report_classification(
        ["sarcastic" if v else "literal" for v in test_y],
        ["sarcastic" if v else "literal" for v in predictions],
        ["literal", "sarcastic"],
    )

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return 0

    if metrics["macro_f1"] < args.floor:
        print(f"\nREFUSING TO WRITE: macro-F1 {metrics['macro_f1']:.3f} is below "
              f"the {args.floor} floor.", file=sys.stderr)
        return 2

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Plain pickle, because that is what the adapter uses to read it.
    import pickle

    with open(OUT_DIR / "model_lstm.pkl", "wb") as handle:
        pickle.dump(model, handle)

    # The file whose absence made the original weights useless. JSON rather
    # than a pickled Tokenizer: the adapter reads either, and JSON is
    # inspectable and carries no code.
    word_index = {
        word: index
        for word, index in tokenizer.word_index.items()
        if index < VOCAB_SIZE
    }
    (OUT_DIR / "word_index.json").write_text(
        json.dumps(word_index), encoding="utf-8"
    )
    print(f"Wrote word_index.json with {len(word_index)} tokens")

    write_metrics(OUT_DIR / "metrics_sarcasm.json", {
        "model": "Embedding(30000,128) -> BiLSTM(64) -> GlobalMaxPool -> Dense",
        "sequence_length": SEQUENCE_LENGTH,
        "sources": [HEADLINES_REPO] + ([] if args.no_tweets else [TWEETS_REPO]),
        "train_examples": len(train_x),
        "test_examples": len(test_x),
        "seed": SEED,
        **metrics,
    })

    print(f"\nWrote artifacts to {OUT_DIR.relative_to(MODELS_DIR.parent)}")
    print("Now run: python training/eval_sarcasm_on_coaching.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
