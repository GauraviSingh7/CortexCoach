"""Request-boundary safety helpers.

Three holes motivated this module, all of them reachable by an anonymous
caller on the default configuration:

* ``POST /session/start/file`` wrote ``uploads/<client filename>`` verbatim,
  so ``../../models/evil.pkl`` escaped the upload directory. Combined with
  the model adapters unpickling everything under ``models/`` at startup,
  that was remote code execution.
* ``POST /session/start`` with ``session_type="replay"`` accepted any
  ``transcript_path`` on the server and broadcast the file's contents to
  every connected WebSocket client.
* Every handler returned ``str(exception)`` to the caller, leaking absolute
  paths, device names and SDK internals.

Nothing here is a substitute for authentication. The API still has none;
these functions only stop the request body from naming things it should
not be able to name.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

#: Anything outside this set is replaced with an underscore. Deliberately
#: strict: upload filenames are cosmetic here, the stored name is prefixed
#: with a uuid anyway.
_SAFE_CHARS = re.compile(r"[^A-Za-z0-9._-]")

#: Windows reserves these regardless of extension; writing ``CON.wav``
#: fails in confusing ways rather than safely.
_RESERVED_STEMS = {
    "con", "prn", "aux", "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def safe_filename(raw: Optional[str], default_suffix: str = ".bin") -> str:
    """Reduce a client-supplied filename to a bare, safe basename.

    Strips any directory component (both separators, because a Windows
    server happily accepts ``..\\``), removes unsafe characters, and
    rejects reserved device names. Does **not** guarantee uniqueness -
    see :func:`unique_upload_path`.
    """
    candidate = (raw or "").strip().replace("\\", "/")
    # PurePosixPath(...).name drops every directory component, including
    # the ".." ones, which is the whole point.
    basename = candidate.rsplit("/", 1)[-1]
    basename = _SAFE_CHARS.sub("_", basename).lstrip(".")

    if not basename:
        return f"upload{default_suffix}"

    stem, _, suffix = basename.rpartition(".")
    if not stem:
        stem, suffix = basename, default_suffix.lstrip(".")
    if stem.lower() in _RESERVED_STEMS:
        stem = f"{stem}_file"

    return f"{stem}.{suffix}" if suffix else f"{stem}{default_suffix}"


def unique_upload_path(upload_dir: Path, raw_filename: Optional[str],
                       allowed_extensions: Iterable[str]) -> Path:
    """Return a collision-free path inside *upload_dir* for an upload.

    Raises ``ValueError`` if the extension is not allowed, or - as a
    belt-and-braces check against a bug in :func:`safe_filename` - if the
    resolved path would land outside *upload_dir*.
    """
    name = safe_filename(raw_filename, default_suffix=".wav")
    suffix = Path(name).suffix.lower()

    allowed = {ext.lower() for ext in allowed_extensions}
    if suffix not in allowed:
        raise ValueError(
            f"Unsupported audio format '{suffix or 'none'}'. "
            f"Allowed: {', '.join(sorted(allowed))}"
        )

    upload_dir = upload_dir.resolve()
    upload_dir.mkdir(parents=True, exist_ok=True)

    # uuid prefix: two uploads called recording.wav must not overwrite each
    # other, and a predictable name is a predictable target.
    target = (upload_dir / f"{uuid.uuid4().hex}_{name}").resolve()

    try:
        target.relative_to(upload_dir)
    except ValueError as exc:  # pragma: no cover - defence in depth
        raise ValueError("Resolved upload path escaped the upload directory") from exc

    return target


def origin_allowed(origin: Optional[str], allowed_origins: Iterable[str]) -> bool:
    """Whether a WebSocket handshake ``Origin`` header is acceptable.

    CORS middleware does not apply to WebSockets, so without this check any
    page the user visits can open ``ws://localhost:8000/ws/feedback`` and
    stream the live transcript of a private coaching session.

    A missing Origin is allowed: non-browser clients (the Streamlit
    dashboard's ``websocket-client``, tests, curl) do not send one, and the
    threat model here is a browser page, which always does.
    """
    if origin is None:
        return True

    allowed = set(allowed_origins)
    if "*" in allowed:
        return True
    if origin in allowed:
        return True

    # Compare on scheme+host+port so a trailing slash or path does not
    # cause a spurious rejection.
    try:
        parsed = urlparse(origin)
    except ValueError:
        return False
    normalised = f"{parsed.scheme}://{parsed.netloc}"
    return normalised in allowed


def public_error(exc: Exception, *, debug: bool, fallback: str) -> str:
    """The message to hand an API client for *exc*.

    With ``debug`` off the caller gets *fallback* and the detail goes to
    the log only. ``str(exc)`` on this codebase routinely contains absolute
    filesystem paths (``ModelLoadError``), audio device names and SDK error
    bodies.
    """
    if debug:
        return f"{fallback}: {exc}"
    return fallback


def file_digest(path: Path) -> str:
    """SHA-256 of *path*, streamed so a 45 MB pickle does not land in RAM."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_artifact(path: Path, manifest_path: Path) -> None:
    """Check *path* against ``models/checksums.json`` before it is unpickled.

    ``joblib.load`` on an attacker-controlled file executes attacker code.
    The artifacts here are shipped with the repository and should never
    change outside a deliberate retrain, so a digest manifest is a cheap
    tripwire.

    A missing manifest, or a file absent from it, is logged and allowed -
    this must not break a developer who has just trained a new model. A
    digest that is present and *wrong* raises ``ValueError``.
    """
    if not manifest_path.exists():
        logger.warning(
            "No model checksum manifest at %s - skipping integrity check. "
            "Run training/write_checksums.py to create one.", manifest_path
        )
        return

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Unreadable checksum manifest %s: %s", manifest_path, exc)
        return

    # Keyed by path relative to models/, because two model directories
    # both ship a label_encoder.pkl and a basename key would conflate them.
    try:
        key = path.resolve().relative_to(manifest_path.parent.resolve()).as_posix()
    except ValueError:
        key = path.name
    expected = manifest.get(key)
    if expected is None:
        logger.warning(
            "Model artifact %s is not in %s - loading it unverified.", key, manifest_path.name
        )
        return

    actual = file_digest(path)
    if actual != expected:
        raise ValueError(
            f"Checksum mismatch for {key}: expected {expected[:16]}..., "
            f"got {actual[:16]}.... Refusing to unpickle a modified model artifact."
        )
