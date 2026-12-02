"""Regenerate ``models/checksums.json``.

The backend unpickles model artifacts at startup. ``backend.security.
verify_model_artifact`` refuses to load one whose digest does not match
this manifest, which turns "someone wrote a file into models/" from code
execution into a startup error.

Run after any deliberate change to a model artifact::

    python training/write_checksums.py

A file that is absent from the manifest is loaded with a warning, not
blocked, so forgetting to run this slows you down rather than breaking
you.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.security import file_digest  # noqa: E402

#: Extensions that get unpickled or loaded as weights.
TRACKED_SUFFIXES = {".pkl", ".pth", ".pt", ".safetensors", ".bin", ".joblib"}

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MANIFEST = MODELS_DIR / "checksums.json"


def build_manifest() -> dict[str, str]:
    """Digest every tracked artifact under ``models/``.

    Keyed by path relative to ``models/`` with forward slashes, so the key
    is stable across platforms. Basenames would not do: emotion_recognition
    and vak_inference both ship a ``label_encoder.pkl``, and one would
    shadow the other.
    """
    manifest: dict[str, str] = {}
    for path in sorted(MODELS_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TRACKED_SUFFIXES:
            continue
        if "__pycache__" in path.parts:
            continue
        key = path.relative_to(MODELS_DIR).as_posix()
        manifest[key] = file_digest(path)
    return manifest


def main() -> int:
    if not MODELS_DIR.is_dir():
        print(f"No models directory at {MODELS_DIR}", file=sys.stderr)
        return 1

    manifest = build_manifest()
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"Wrote {MANIFEST.relative_to(MODELS_DIR.parent)} with {len(manifest)} artifact(s):")
    for name, digest in sorted(manifest.items()):
        print(f"  {digest[:16]}...  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
