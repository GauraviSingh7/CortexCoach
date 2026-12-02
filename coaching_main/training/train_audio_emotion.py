"""Train an audio (prosodic) emotion classifier.

Status: written and runnable, **not run in this repository**. It needs a
~3 GB dataset download and about an hour of CPU training, so it is left
for whoever wants the feature. Nothing depends on it: without the
artifact the emotion adapter stays text-only, exactly as before.

Why it exists
-------------
The review's finding 13 - "audio cues are not being analysed" - was
correct and has two halves:

* The plumbing. ``AudioChunk.audio_data`` was never populated anywhere.
  **That half is now done**: ``backend/models/audio_slicing.py`` slices
  per-utterance PCM in file mode and ``AudioProcessor`` buffers it live,
  so turns now carry their audio.
* A model to consume it. ``models/emotion_recognition/model_weight.pth``
  is a 40-feature graph-convolution network whose graph construction was
  never documented, so it cannot be used. This script trains a
  straightforward replacement over the same 40-dimensional idea.

Data
----
Both are free, and both are **acted** speech, which is this approach's
main limitation - actors perform emotions more broadly than a coaching
client expresses them. Expect the same domain-transfer gap the text
models hit, and check it before trusting the output.

* RAVDESS (~1.5 GB, CC BY-NC-SA 4.0) - 24 actors, 8 emotions.
  https://zenodo.org/record/1188976
* CREMA-D (~2 GB, Open Database License) - 91 actors, 6 emotions.
  https://github.com/CheyneyComputerScience/CREMA-D

Download either or both, point ``--data-dir`` at the folder, and the
script walks it for ``.wav`` files, reading the emotion from the filename
conventions both datasets use.

Features
--------
40 log-mel bands, mean and standard deviation pooled over time, plus
pitch and energy summaries. Mean+std rather than a spectrogram because a
turn can be any length and this keeps the input fixed-size and the model
small enough for realtime CPU inference between turns.

Usage::

    python training/train_audio_emotion.py --data-dir ~/datasets/ravdess
    python training/train_audio_emotion.py --data-dir ... --dry-run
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

#: Number of mel bands. 40 matches the input width of the shipped (unusable)
#: model_weight.pth, so an audio feature vector stays interchangeable with
#: whatever that network expected.
N_MELS = 40
SAMPLE_RATE = 16_000

#: The coaching vocabulary, same as the text side. Acted datasets do not
#: cover "conflicted", "hopeful" or "relieved" at all - they are not
#: performable in a single scripted sentence - so audio contributes to a
#: subset and text carries the rest.
AUDIO_EMOTIONS = ["anxious", "excited", "frustrated", "happy", "sad"]

#: RAVDESS encodes emotion as the third hyphen-separated field.
RAVDESS_MAP = {
    "01": None,          # neutral - deliberately dropped, see train_emotion_text
    "02": None,          # calm - no coaching counterpart
    "03": "happy",
    "04": "sad",
    "05": "frustrated",  # angry
    "06": "anxious",     # fearful
    "07": None,          # disgust
    "08": "excited",     # surprised -> closest usable label
}

#: CREMA-D encodes emotion as the third underscore-separated field.
CREMA_MAP = {
    "ANG": "frustrated",
    "DIS": None,
    "FEA": "anxious",
    "HAP": "happy",
    "NEU": None,
    "SAD": "sad",
}


def label_for(path: Path) -> str | None:
    """Emotion from a RAVDESS or CREMA-D filename, or ``None`` to skip."""
    stem = path.stem

    # CREMA-D: 1001_DFA_ANG_XX.wav
    parts = stem.split("_")
    if len(parts) == 4 and parts[2] in CREMA_MAP:
        return CREMA_MAP[parts[2]]

    # RAVDESS: 03-01-05-01-02-01-12.wav
    parts = stem.split("-")
    if len(parts) == 7 and parts[2] in RAVDESS_MAP:
        return RAVDESS_MAP[parts[2]]

    return None


def extract_features_from_samples(samples):
    """Fixed-length prosodic summary of mono float samples in [-1, 1].

    Mean and standard deviation over time for each mel band, because a
    coaching turn has no fixed duration and the classifier needs a fixed
    input. The std terms are what carry prosodic *variation* - monotone
    versus animated - which is most of the usable signal.

    The emotion adapter imports this function rather than reimplementing
    it: if training and inference computed features differently, the model
    would produce confident nonsense and nothing would flag it.
    """
    import librosa
    import numpy as np

    if samples.size < SAMPLE_RATE // 10:  # under 100 ms
        return None

    mel = librosa.feature.melspectrogram(
        y=samples, sr=SAMPLE_RATE, n_mels=N_MELS, fmax=8000
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)

    rms = librosa.feature.rms(y=samples)[0]
    zcr = librosa.feature.zero_crossing_rate(samples)[0]

    return np.concatenate([
        log_mel.mean(axis=1),
        log_mel.std(axis=1),
        [rms.mean(), rms.std(), zcr.mean(), zcr.std()],
    ]).astype("float32")


def extract_features(path: Path):
    """Featurise one audio file from disk."""
    import librosa

    samples, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    return extract_features_from_samples(samples)


def load_dataset(data_dir: Path, limit: int = 0):
    """Walk *data_dir* for labelled wav files and featurise them."""
    import numpy as np

    files = sorted(data_dir.rglob("*.wav"))
    if not files:
        raise SystemExit(
            f"No .wav files under {data_dir}. Download RAVDESS or CREMA-D "
            f"first - see this script's docstring for links."
        )

    print(f"Found {len(files)} wav files; featurising...")
    vectors, labels = [], []
    for index, path in enumerate(files, start=1):
        label = label_for(path)
        if label is None:
            continue
        features = extract_features(path)
        if features is None:
            continue
        vectors.append(features)
        labels.append(label)
        if index % 500 == 0:
            print(f"  {index}/{len(files)} files, {len(vectors)} usable", flush=True)
        if limit and len(vectors) >= limit:
            break

    if not vectors:
        raise SystemExit(
            "No files matched a known naming convention. This script reads "
            "RAVDESS (03-01-05-...) and CREMA-D (1001_DFA_ANG_XX) filenames."
        )

    return np.vstack(vectors), labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path,
                        help="folder containing RAVDESS and/or CREMA-D wavs")
    parser.add_argument("--limit", type=int, default=0,
                        help="cap the number of clips (0 = all)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--floor", type=float, default=0.45,
                        help="minimum held-out macro-F1 required to write")
    args = parser.parse_args()

    set_seed()

    features, labels = load_dataset(args.data_dir.expanduser(), args.limit)
    print()
    summarise_labels(labels)

    indices = list(range(len(labels)))
    train_idx, test_idx, train_y, test_y = stratified_split(indices, labels)

    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    encoder = LabelEncoder().fit(sorted(set(labels)))

    # Gradient boosting over pooled features rather than a CNN over
    # spectrograms: the input is already summarised to ~84 numbers, the
    # dataset is small, and this trains in minutes on CPU where a CNN
    # would need a GPU to be worth the extra capacity.
    model = make_pipeline(
        StandardScaler(),
        HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.08, random_state=SEED
        ),
    )

    print(f"\ntrain {len(train_idx)}  test {len(test_idx)}")
    model.fit(features[train_idx], encoder.transform(train_y))

    predictions = encoder.inverse_transform(model.predict(features[test_idx]))
    metrics = report_classification(test_y, predictions, encoder.classes_)

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return 0

    enforce_floor(metrics, "macro_f1", args.floor, "audio emotion classifier")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT_DIR / "audio_emotion_model.pkl")
    joblib.dump(encoder, OUT_DIR / "audio_label_encoder.pkl")

    write_metrics(OUT_DIR / "metrics_audio_emotion.json", {
        "model": "StandardScaler + HistGradientBoosting over pooled log-mel",
        "labels": list(encoder.classes_),
        "features": f"{N_MELS} log-mel bands (mean+std) + rms/zcr summaries",
        "sample_rate": SAMPLE_RATE,
        "train_examples": len(train_idx),
        "test_examples": len(test_idx),
        "seed": SEED,
        "caveat": (
            "Trained on acted speech (RAVDESS/CREMA-D). Actors perform "
            "emotions more broadly than coaching clients express them, so "
            "expect a domain gap. Validate on real session audio before "
            "trusting it - the text models all failed exactly this way."
        ),
        **metrics,
    })

    print(f"\nWrote artifacts to {OUT_DIR.relative_to(MODELS_DIR.parent)}")
    print("Run training/write_checksums.py to refresh the integrity manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
