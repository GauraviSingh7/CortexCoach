"""Central configuration.

Every tunable the backend reads lives here, loaded once from the
environment (and from ``coaching_main/.env`` if present). Before this
module existed the settings were scattered across ``os.getenv`` calls in
``backend/main.py`` and ``backend/models/storage.py``, which meant there
was no single place to see what the service needs, no validation, and no
way to point a test at a different ChromaDB directory without mutating
``os.environ``.

Import the singleton, do not construct your own::

    from backend.config import settings
    if settings.gemini_key: ...

See ``coaching_main/.env.example`` for the full list with commentary.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - exercised by the CI test job
    # python-dotenv is a convenience for local development: it reads
    # coaching_main/.env into the environment. Everything here falls back to
    # os.getenv, so the module must import and work without it - a test run
    # that installs only pytest should not fail on a missing .env reader.
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


#: Repository-relative root of the application package (``coaching_main/``).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


def _env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name).lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_list(name: str, default: List[str]) -> List[str]:
    raw = _env_str(name)
    if not raw:
        return list(default)
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings:
    """Resolved configuration for one process.

    Constructed once at import time via :func:`get_settings`. Attributes
    are plain values, not descriptors, so they are cheap to read in hot
    paths like the per-turn pipeline.
    """

    def __init__(self) -> None:
        # --- Credentials -------------------------------------------------
        #: AssemblyAI key. Required for live and file modes; replay works
        #: without it, which is what makes the bundled demo runnable.
        self.assemblyai_key: Optional[str] = _env_str("ASSEMBLYAI_API_KEY") or None
        #: Gemini key. Entirely optional - it only rewrites prose. Every
        #: number in the report is computed locally either way.
        self.gemini_key: Optional[str] = _env_str("GEMINI_API_KEY") or None

        # --- Gemini ------------------------------------------------------
        #: Primary model id. Kept in configuration because Google retires
        #: model ids on a published schedule - gemini-2.5-flash, which this
        #: code used to hardcode, shut down on 1 December 2026.
        self.gemini_model: str = _env_str("GEMINI_MODEL", "gemini-3.5-flash-lite")
        #: Tried in order if the primary id is unavailable.
        self.gemini_fallback_models: List[str] = _env_list(
            "GEMINI_FALLBACK_MODELS",
            ["gemini-3.5-flash-lite", "gemini-4-hydrogen", "gemini-2.5-flash-lite"],
        )

        # --- HTTP server -------------------------------------------------
        #: Loopback by default. Binding 0.0.0.0 exposes an unauthenticated
        #: API to the whole LAN; opt in deliberately if you need that.
        self.host: str = _env_str("HOST", "127.0.0.1")
        self.port: int = _env_int("PORT", 8000)

        #: Exact origins allowed to call the API. A wildcard combined with
        #: credentials lets any page you visit drive this backend, so the
        #: default is the two local dashboards and nothing else.
        self.cors_allowed_origins: List[str] = _env_list(
            "CORS_ALLOWED_ORIGINS",
            [
                "http://localhost:8501",
                "http://127.0.0.1:8501",
                "http://localhost:5173",
                "http://127.0.0.1:5173",
            ],
        )

        #: Return exception text to API clients. Useful locally, leaks
        #: filesystem paths and SDK internals, so off by default.
        self.debug_errors: bool = _env_bool("DEBUG_ERRORS", False)

        # --- Storage and uploads ------------------------------------------
        self.chromadb_persist_dir: str = _env_str(
            "CHROMADB_PERSIST_DIR", str(PROJECT_ROOT / ".chromadb")
        )
        self.reports_dir: Path = Path(
            _env_str("REPORTS_DIR", str(PROJECT_ROOT / "reports"))
        )
        self.upload_dir: Path = Path(
            _env_str("UPLOAD_DIR", str(PROJECT_ROOT / "uploads"))
        )
        #: Hard ceiling on an uploaded audio file, in megabytes.
        self.max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 100)
        #: Extensions accepted by ``POST /session/start/file``.
        self.allowed_audio_extensions: List[str] = _env_list(
            "ALLOWED_AUDIO_EXTENSIONS", [".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm"]
        )

        #: Replay transcripts may only be read from inside these roots.
        #: Without this, ``transcript_path`` is an arbitrary file read whose
        #: contents get broadcast to every WebSocket client.
        self.transcript_roots: List[Path] = [
            Path(p).resolve()
            for p in _env_list(
                "TRANSCRIPT_ROOTS",
                [str(PROJECT_ROOT / "tests" / "data"), str(PROJECT_ROOT / "uploads")],
            )
        ]

        # --- WebSocket -----------------------------------------------------
        #: Reject WebSocket handshakes whose Origin is not allowed. CORS
        #: middleware does not apply to WebSockets, so this is the only check.
        self.ws_check_origin: bool = _env_bool("WS_CHECK_ORIGIN", True)
        self.ws_max_clients: int = _env_int("WS_MAX_CLIENTS", 32)

        # The dashboard talks to the WebSocket through `websocket-client`,
        # which sets Origin to the target's own http equivalent rather than
        # omitting it. Same-origin has to be allowed or the Streamlit UI
        # cannot connect at all.
        for self_origin in (f"http://{self.host}:{self.port}",
                            f"http://localhost:{self.port}",
                            f"http://127.0.0.1:{self.port}"):
            if self_origin not in self.cors_allowed_origins:
                self.cors_allowed_origins.append(self_origin)

        # --- Models ----------------------------------------------------------
        self.models_dir: Path = Path(_env_str("MODELS_DIR", str(PROJECT_ROOT / "models")))
        #: Refuse to unpickle a model artifact whose digest is not in
        #: ``models/checksums.json``. The adapters load pickles at startup,
        #: so an attacker-writable models directory is code execution.
        self.verify_model_checksums: bool = _env_bool("VERIFY_MODEL_CHECKSUMS", True)

    def resolve_transcript(self, candidate: str) -> Path:
        """Resolve *candidate* and confirm it sits under an allowed root.

        Raises ``ValueError`` otherwise. Used by the replay path so a
        request body cannot name an arbitrary file on the server.
        """
        resolved = Path(candidate).expanduser().resolve()
        for root in self.transcript_roots:
            try:
                resolved.relative_to(root)
            except ValueError:
                continue
            return resolved
        raise ValueError(
            f"transcript_path must be inside one of: "
            f"{', '.join(str(r) for r in self.transcript_roots)}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings, constructing them on first call."""
    return Settings()


#: Convenience singleton. ``from backend.config import settings``.
settings = get_settings()
