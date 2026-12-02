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
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.security import file_digest  # noqa: E402

#: Extensions that get unpickled or loaded as weights.
TRACKED_SUFFIXES = {".pkl", ".pth", ".pt", ".safetensors", ".bin", ".joblib"}

#: git check-ignore quotes any path containing a backslash unless -z is
#: used, and the quotes end up in the parsed path so nothing ever
#: matches. NUL separation sidesteps quoting entirely.
NUL = chr(0)

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MANIFEST = MODELS_DIR / "checksums.json"


def _git_ignored(paths: list[Path]) -> set[Path]:
    """Which of *paths* git ignores, in one call.

    Locally generated weights are deliberately untracked (they exceed
    GitHub's 100 MB file limit and are reproducible from a fixed seed), so
    pinning their digest protects nothing. Worse, it actively breaks a
    legitimate retrain: CPU float reductions are not bit-deterministic
    across thread schedules, so a correct retrain can produce a different
    digest and the integrity check would then refuse to load it.

    If git is unavailable, nothing is treated as ignored - the manifest
    simply covers more than it needs to.
    """
    if not paths:
        return set()
    try:
        result = subprocess.run(  # noqa: S603
            # -z on both sides. Without it git *quotes* any path containing
            # a backslash, as every path on Windows does, and the quotes end
            # up inside the parsed path so nothing ever matches.
            ["git", "check-ignore", "-z", "--stdin"],
            input=NUL.join(str(p) for p in paths),
            capture_output=True, text=True, cwd=MODELS_DIR.parent, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"  (could not consult git about ignored files: {exc})", file=sys.stderr)
        return set()

    return {
        Path(entry).resolve()
        for entry in result.stdout.split(NUL) if entry
    }


def build_manifest() -> dict[str, str]:
    """Digest every tracked artifact under ``models/``.

    Keyed by path relative to ``models/`` with forward slashes, so the key
    is stable across platforms. Basenames would not do: emotion_recognition
    and vak_inference both ship a ``label_encoder.pkl``, and one would
    shadow the other.
    """
    candidates = [
        path for path in sorted(MODELS_DIR.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in TRACKED_SUFFIXES
        and "__pycache__" not in path.parts
    ]

    ignored = _git_ignored(candidates)

    manifest: dict[str, str] = {}
    for path in candidates:
        if path.resolve() in ignored:
            print(f"  skipping {path.relative_to(MODELS_DIR).as_posix()} "
                  f"(untracked - reproduced locally, not distributed)")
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
