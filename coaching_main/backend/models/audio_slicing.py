"""Extract the audio belonging to one turn.

``AudioChunk.audio_data`` has existed since the first version of the
schema and has never been populated: ``audio_processor.py`` built chunks
without it, and the file and replay processors passed ``audio_data=None``
explicitly. Everything downstream was therefore text-only, which is the
review's "audio cues are not being analysed" finding - and also why the
engagement model, a RandomForest over audio features, could never run on
real features.

This module is the missing piece on the file-mode side: given the source
file and an utterance's start/end, return exactly that span as PCM.

Live mode is handled in ``audio_processor.py``, which buffers frames as
they arrive rather than slicing a file after the fact.

Replay mode has no audio by construction - it replays a JSON transcript -
so ``audio_data`` stays ``None`` there and callers must cope with that.
"""

from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

#: What the rest of the pipeline assumes, and what AssemblyAI streams.
TARGET_SAMPLE_RATE = 16_000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit

#: Refuse to hold more than this per turn. A pathological utterance (a
#: diarizer merging ten minutes onto one label) would otherwise put tens
#: of megabytes of PCM into a chunk that gets broadcast and stored.
MAX_SECONDS_PER_TURN = 60


class AudioSlicer:
    """Reads spans out of one audio file, decoded to 16 kHz mono PCM.

    Opens the file once and keeps the decoded samples in memory: a session
    reads nearly every span exactly once, and re-decoding per utterance
    would mean re-reading the whole file dozens of times.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._samples: Optional[bytes] = None
        self._sample_rate = TARGET_SAMPLE_RATE
        self._loaded = False

    def _load(self) -> None:
        """Decode the file to mono 16-bit PCM at the target rate.

        Failure here is not fatal: audio features are an enhancement, and
        a session that transcribes fine should not die because its
        container is one librosa cannot open.
        """
        self._loaded = True
        try:
            if self.path.suffix.lower() == ".wav":
                self._samples, self._sample_rate = self._load_wav()
            else:
                self._samples, self._sample_rate = self._load_via_librosa()
            if self._samples:
                seconds = len(self._samples) / (TARGET_SAMPLE_WIDTH * self._sample_rate)
                logger.info(
                    "Loaded %.1fs of audio from %s for per-turn analysis",
                    seconds, self.path.name,
                )
        except Exception as exc:
            logger.warning(
                "Could not decode %s for audio analysis (%s). Turns will carry "
                "no audio; text analysis is unaffected.", self.path.name, exc
            )
            self._samples = None

    def _load_wav(self) -> tuple[bytes, int]:
        """Fast path: stdlib only, no librosa import for plain PCM wav."""
        with wave.open(str(self.path), "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())

        if width != TARGET_SAMPLE_WIDTH or channels != TARGET_CHANNELS:
            # Mixed channel counts and bit depths are common enough that
            # falling back is worth it rather than refusing the file.
            return self._load_via_librosa()

        return frames, rate

    def _load_via_librosa(self) -> tuple[bytes, int]:
        import librosa  # noqa: PLC0415 - heavy, only needed for non-PCM input
        import numpy as np  # noqa: PLC0415

        samples, _ = librosa.load(
            str(self.path), sr=TARGET_SAMPLE_RATE, mono=True
        )
        # librosa gives float32 in [-1, 1]; the pipeline expects int16 PCM.
        clipped = np.clip(samples, -1.0, 1.0)
        return (clipped * 32767).astype(np.int16).tobytes(), TARGET_SAMPLE_RATE

    def slice(self, start_ms: float, end_ms: float) -> Optional[bytes]:
        """PCM for ``[start_ms, end_ms)``, or ``None`` if unavailable."""
        if not self._loaded:
            self._load()
        if not self._samples:
            return None

        if end_ms <= start_ms:
            return None

        duration_s = (end_ms - start_ms) / 1000.0
        if duration_s > MAX_SECONDS_PER_TURN:
            logger.debug(
                "Turn spans %.0fs; truncating its audio to %ds",
                duration_s, MAX_SECONDS_PER_TURN,
            )
            end_ms = start_ms + MAX_SECONDS_PER_TURN * 1000

        bytes_per_second = self._sample_rate * TARGET_SAMPLE_WIDTH
        start = int(start_ms / 1000.0 * bytes_per_second)
        end = int(end_ms / 1000.0 * bytes_per_second)

        # Align to sample boundaries - an odd offset would shift every
        # sample by one byte and turn speech into noise.
        start -= start % TARGET_SAMPLE_WIDTH
        end -= end % TARGET_SAMPLE_WIDTH

        start = max(0, min(start, len(self._samples)))
        end = max(start, min(end, len(self._samples)))
        if end == start:
            return None

        return self._samples[start:end]

    @property
    def sample_rate(self) -> int:
        if not self._loaded:
            self._load()
        return self._sample_rate

    @property
    def available(self) -> bool:
        """Whether this file could be decoded at all."""
        if not self._loaded:
            self._load()
        return bool(self._samples)
