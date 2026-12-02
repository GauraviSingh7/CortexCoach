"""
Emotion recognition model adapter.

This wrapper is a *trained-model adapter only*. When it cannot load real
weights it says so and returns ``None`` from :meth:`predict` - it never
invents a distribution. The caller (the orchestrator) is responsible for
deciding what to do with "no model output", and for labelling whatever it
substitutes. Silently returning ``{"neutral": 1.0}`` from here is what made
every turn in the previous build read as 100% neutral.

Shipped artifact
----------------
``model_weight.pth`` is a state dict for a graph convolution network::

    conv1.lin.weight  (128, 40)     conv2.lin.weight  (128, 128)
    fc1.weight        (128, 128)    fc2.weight        (6, 128)

That is a 40-feature **audio** model with 6 output classes. Using it needs
three things this repository does not have:

* ``torch_geometric`` (the ``conv*.lin`` layout is a PyG convolution) - not
  installed and not in ``requirements.txt``;
* the graph construction used at training time, which is not documented;
* a real 40-dimensional audio feature extractor. The previous code had a
  placeholder that returned ``np.random.rand(40)``, so even the audio path
  would have been scoring pure noise.

It also cannot score text at all, which is the only input the file-based
pipeline has. Until those are supplied the adapter reports ``heuristic``
and the orchestrator uses the documented lexicon in
``backend.analysis.emotion``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

from backend.models.model_status import ModelStatus, heuristic, trained

logger = logging.getLogger(__name__)

#: Filenames that would let us score text with a real classifier.
_TEXT_CLASSIFIER_FILES = ("text_emotion_model.pkl", "emotion_classifier.pkl")
_HF_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")

#: The audio artifact that is present but unusable.
_AUDIO_WEIGHTS = "model_weight.pth"

#: Coaching turns run long; 128 word-pieces covers them without
#: truncating the clause that carries the feeling.
_MAX_TOKENS = 128

#: Probabilities below this are noise, not a reading.
_MIN_PROBABILITY = 0.02

#: Prosodic model, produced by training/train_audio_emotion.py.
_AUDIO_MODEL = "audio_emotion_model.pkl"
_AUDIO_ENCODER = "audio_label_encoder.pkl"

#: How much the audio model counts when both it and a text reading are
#: available. Text is weighted higher because it is the signal the
#: pipeline has always had and the audio model is trained on acted
#: speech, which transfers imperfectly to a real session.
_AUDIO_WEIGHT = 0.35


class EmotionRecognitionModel:
    """Adapter over whatever emotion artifacts are actually present."""

    def __init__(self, model_path: Union[str, Path]):
        self.model_path = Path(model_path)
        self.text_model = None
        self.vectorizer = None
        self.labels: List[str] = []
        self._transformer = None
        self._tokenizer = None
        self._torch = None
        self.audio_model = None
        self.audio_labels: List[str] = []
        self.status: ModelStatus = self._load()

    # -- loading -----------------------------------------------------------

    def _load(self) -> ModelStatus:
        found = sorted(p.name for p in self.model_path.glob("*") if p.is_file())

        # Prosody is an enhancement layered on whatever text model is
        # available, so it is loaded independently and never decides the
        # reported state on its own.
        self._load_audio_model()

        text_model_path = self._first_existing(_TEXT_CLASSIFIER_FILES)
        if text_model_path is not None:
            try:
                import joblib

                self.text_model = joblib.load(text_model_path)
                vectorizer = self.model_path / "vectorizer.pkl"
                if vectorizer.exists():
                    self.vectorizer = joblib.load(vectorizer)
                self.labels = self._load_labels()
                return trained("emotion_recognition", text_model_path.name)
            except Exception as exc:
                logger.error("Emotion text model failed to load: %s", exc)

        hf_weights = self._first_existing(_HF_WEIGHT_FILES)
        if hf_weights is not None:
            try:
                self._load_transformer()
                return trained("emotion_recognition", hf_weights.name)
            except Exception as exc:
                logger.error("Emotion transformer failed to load: %s", exc)
                return heuristic(
                    "emotion_recognition",
                    blocking_reason=f"transformer checkpoint present but unloadable: {exc}",
                    detail="using text lexicon heuristic (backend.analysis.emotion)",
                    found=found,
                )

        audio_weights = self.model_path / _AUDIO_WEIGHTS
        if audio_weights.exists():
            return heuristic(
                "emotion_recognition",
                blocking_reason=(
                    f"{_AUDIO_WEIGHTS} is a 40-feature audio graph-conv net with 6 "
                    "classes; needs torch_geometric, the training-time graph "
                    "construction, and a real audio feature extractor. It cannot "
                    "score text, which is the only input in file mode."
                ),
                detail="using text lexicon heuristic (backend.analysis.emotion)",
                found=found,
                missing=list(_TEXT_CLASSIFIER_FILES),
            )

        return heuristic(
            "emotion_recognition",
            blocking_reason="no emotion model artifacts found",
            found=found,
            missing=list(_TEXT_CLASSIFIER_FILES) + [_AUDIO_WEIGHTS],
        )

    def _load_audio_model(self) -> None:
        """Load the prosodic classifier if it has been trained.

        Absent by default: ``training/train_audio_emotion.py`` needs a 3 GB
        dataset download, so it ships unrun. Its absence is normal and
        silent - turns simply stay text-only.
        """
        model_path = self.model_path / _AUDIO_MODEL
        encoder_path = self.model_path / _AUDIO_ENCODER
        if not model_path.exists() or not encoder_path.exists():
            return
        try:
            import joblib  # noqa: PLC0415

            self.audio_model = joblib.load(model_path)
            self.audio_labels = list(
                getattr(joblib.load(encoder_path), "classes_", [])
            )
            logger.info("Audio emotion model loaded (%d labels)", len(self.audio_labels))
        except Exception as exc:
            logger.warning("Audio emotion model unreadable: %s", exc)
            self.audio_model = None
            self.audio_labels = []

    def _predict_audio(self, audio_data: bytes) -> Optional[Dict[str, float]]:
        """Emotion distribution from prosody alone."""
        if not self.audio_model or not self.audio_labels or not audio_data:
            return None
        try:
            import numpy as np  # noqa: PLC0415

            from training.train_audio_emotion import (  # noqa: PLC0415
                SAMPLE_RATE,
                extract_features_from_samples,
            )

            samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
            if samples.size < SAMPLE_RATE // 10:
                return None
            features = extract_features_from_samples(samples / 32768.0)
            if features is None:
                return None

            probabilities = self.audio_model.predict_proba([features])[0]
            return {
                label: float(p)
                for label, p in zip(self.audio_labels, probabilities, strict=True)
                if p >= _MIN_PROBABILITY
            }
        except Exception as exc:
            logger.debug("Audio emotion inference failed: %s", exc)
            return None

    @staticmethod
    def _fuse(text: Dict[str, float], audio: Dict[str, float]) -> Dict[str, float]:
        """Blend text and prosody into one distribution.

        A weighted sum rather than a product: the two disagree often -
        someone can describe a setback in an even tone - and a product
        would zero out any label only one of them saw, which throws away
        the signal instead of combining it.
        """
        labels = set(text) | set(audio)
        blended = {
            label: (1 - _AUDIO_WEIGHT) * text.get(label, 0.0)
            + _AUDIO_WEIGHT * audio.get(label, 0.0)
            for label in labels
        }
        total = sum(blended.values())
        if total <= 0:
            return text
        return {k: v / total for k, v in blended.items() if v / total >= _MIN_PROBABILITY}

    def _load_transformer(self) -> None:
        """Load a HuggingFace sequence-classification checkpoint.

        Labels come from the checkpoint's own ``id2label``, never from a
        positional guess - getting that wrong silently relabels every
        prediction, which is the bug that was sitting latent in the VAK
        adapter before PR #4.
        """
        import torch  # noqa: PLC0415 - heavy, only needed on this path
        from transformers import (  # noqa: PLC0415
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self._transformer = AutoModelForSequenceClassification.from_pretrained(
            self.model_path
        )
        self._transformer.eval()

        config = self._transformer.config
        id2label = getattr(config, "id2label", None) or {}
        self.labels = [
            str(id2label[key]) for key in sorted(id2label, key=lambda k: int(k))
        ]
        if not self.labels:
            raise ValueError("checkpoint has no id2label mapping")

    def _predict_transformer(self, text: str) -> Optional[Dict[str, float]]:
        with self._torch.no_grad():
            encoded = self._tokenizer(
                text, truncation=True, max_length=_MAX_TOKENS, return_tensors="pt"
            )
            logits = self._transformer(**encoded).logits[0]
            probabilities = self._torch.softmax(logits, dim=-1).tolist()

        # Drop negligible mass so the report shows the two or three
        # feelings actually present rather than eight near-zero rows.
        return {
            label: float(p)
            for label, p in zip(self.labels, probabilities, strict=True)
            if p >= _MIN_PROBABILITY
        }

    def _first_existing(self, names) -> Optional[Path]:
        for name in names:
            candidate = self.model_path / name
            if candidate.exists():
                return candidate
        return None

    def _load_labels(self) -> List[str]:
        encoder_path = self.model_path / "label_encoder.pkl"
        if not encoder_path.exists():
            return []
        try:
            import joblib

            encoder = joblib.load(encoder_path)
            return list(getattr(encoder, "classes_", []))
        except Exception as exc:
            logger.warning("Emotion label encoder unreadable: %s", exc)
            return []

    # -- inference ---------------------------------------------------------

    def predict(
        self, text: str, audio_data: Optional[bytes] = None
    ) -> Optional[Dict[str, float]]:
        """Emotion distribution from the trained model.

        Returns ``None`` when no trained model is available, so the caller
        can fall back explicitly and label the result's provenance.
        """
        audio_distribution = (
            self._predict_audio(audio_data) if audio_data else None
        )

        if not text:
            # Prosody alone is still a reading, and in replay mode there is
            # no audio while in a silent gap there is no text.
            return audio_distribution

        text_distribution: Optional[Dict[str, float]] = None
        if self._transformer is not None:
            try:
                text_distribution = self._predict_transformer(text)
            except Exception as exc:
                logger.error("Emotion transformer inference failed: %s", exc)
                return audio_distribution
            if text_distribution and audio_distribution:
                return self._fuse(text_distribution, audio_distribution)
            return text_distribution or audio_distribution

        if self.text_model is None:
            return audio_distribution
        try:
            features = (
                self.vectorizer.transform([text]) if self.vectorizer else [text]
            )
            if not hasattr(self.text_model, "predict_proba"):
                return None
            probabilities = self.text_model.predict_proba(features)[0]
            labels = self.labels or [str(i) for i in range(len(probabilities))]
            text_distribution = {
                label: float(p)
                for label, p in zip(labels, probabilities, strict=True)
                if float(p) > 0.0
            }
            if text_distribution and audio_distribution:
                return self._fuse(text_distribution, audio_distribution)
            return text_distribution or audio_distribution
        except Exception as exc:
            logger.error("Emotion inference failed: %s", exc)
            return audio_distribution

    def get_model_info(self) -> Dict[str, str]:
        return self.status.to_dict()
