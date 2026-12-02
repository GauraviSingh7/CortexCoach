"""Regression tests for the request-boundary holes fixed in Phase 2.

Each test names the hole it guards. All of these were reachable by an
anonymous caller on the default configuration before the fix.
"""

from __future__ import annotations

import json

import pytest

from backend.config import PROJECT_ROOT, Settings
from backend.security import (
    file_digest,
    origin_allowed,
    public_error,
    safe_filename,
    unique_upload_path,
    verify_model_artifact,
)

ALLOWED_AUDIO = [".wav", ".mp3", ".m4a"]


# ---------------------------------------------------------------------------
# Upload path traversal
#
# POST /session/start/file wrote `uploads/<client filename>` verbatim. The
# model adapters unpickle everything under models/ at startup, so escaping
# the upload directory with a .pkl was remote code execution.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hostile", [
    "../../models/sarcasm_detection/model_lstm.pkl",
    "..\\..\\models\\evil.pkl",
    "/etc/passwd",
    "C:\\Windows\\System32\\drivers\\etc\\hosts",
    "....//....//evil.wav",
    "sub/dir/nested.wav",
])
def test_upload_filename_cannot_escape_the_upload_directory(tmp_path, hostile):
    upload_dir = tmp_path / "uploads"
    # Traversal attempts either land inside upload_dir or are refused on
    # extension; either way they must never resolve outside it.
    try:
        resolved = unique_upload_path(upload_dir, hostile, ALLOWED_AUDIO)
    except ValueError:
        return  # refused on extension, which is also a pass
    assert resolved.parent == upload_dir.resolve()
    resolved.relative_to(upload_dir.resolve())  # raises if it escaped


def test_upload_rejects_disallowed_extensions(tmp_path):
    with pytest.raises(ValueError, match="Unsupported audio format"):
        unique_upload_path(tmp_path, "payload.pkl", ALLOWED_AUDIO)


def test_upload_names_do_not_collide(tmp_path):
    first = unique_upload_path(tmp_path, "recording.wav", ALLOWED_AUDIO)
    second = unique_upload_path(tmp_path, "recording.wav", ALLOWED_AUDIO)
    assert first != second
    assert first.name.endswith("_recording.wav")


def test_safe_filename_strips_directories_and_reserved_names():
    assert "/" not in safe_filename("../../x.wav")
    assert "\\" not in safe_filename("..\\..\\x.wav")
    # CON is reserved on Windows regardless of extension.
    assert safe_filename("CON.wav").lower().startswith("con_file")
    assert safe_filename("") == "upload.bin"
    assert safe_filename(None) == "upload.bin"


# ---------------------------------------------------------------------------
# Replay transcript: arbitrary server-side file read
#
# `transcript_path` from the request body reached ReplayProcessor with no
# root check, and the file's contents were broadcast to every WS client.
# ---------------------------------------------------------------------------

def test_replay_transcript_must_sit_under_an_allowed_root():
    settings = Settings()
    allowed = settings.resolve_transcript(
        str(PROJECT_ROOT / "tests" / "data" / "sample_session.json")
    )
    assert allowed.name == "sample_session.json"


@pytest.mark.parametrize("hostile", [
    "C:\\Windows\\win.ini",
    "/etc/passwd",
    str(PROJECT_ROOT / ".env"),
    str(PROJECT_ROOT / "tests" / "data" / ".." / ".." / ".env"),
])
def test_replay_transcript_outside_the_roots_is_refused(hostile):
    settings = Settings()
    with pytest.raises(ValueError, match="must be inside"):
        settings.resolve_transcript(hostile)


# ---------------------------------------------------------------------------
# WebSocket origin
#
# CORS middleware does not apply to WebSockets. Without this check any page
# the user visited could subscribe to a live coaching transcript.
# ---------------------------------------------------------------------------

ORIGINS = ["http://localhost:8501", "http://127.0.0.1:5173"]


def test_allowed_origin_accepted():
    assert origin_allowed("http://localhost:8501", ORIGINS)


def test_unknown_origin_rejected():
    assert not origin_allowed("https://evil.example.com", ORIGINS)
    assert not origin_allowed("http://localhost:9999", ORIGINS)


def test_missing_origin_allowed_for_non_browser_clients():
    # The Streamlit dashboard uses websocket-client, which sends no Origin.
    assert origin_allowed(None, ORIGINS)


def test_origin_normalised_so_a_trailing_path_is_not_a_rejection():
    assert origin_allowed("http://localhost:8501/", ORIGINS)


# ---------------------------------------------------------------------------
# Error text leakage
# ---------------------------------------------------------------------------

def test_exception_text_is_withheld_unless_debug_is_on():
    exc = FileNotFoundError(r"C:\Users\someone\secret\models\weights.pkl")
    public = public_error(exc, debug=False, fallback="Could not start the session")
    assert public == "Could not start the session"
    assert "secret" not in public

    verbose = public_error(exc, debug=True, fallback="Could not start the session")
    assert "weights.pkl" in verbose


# ---------------------------------------------------------------------------
# Model artifact integrity
# ---------------------------------------------------------------------------

def test_tampered_artifact_is_refused(tmp_path):
    artifact = tmp_path / "model_lstm.pkl"
    artifact.write_bytes(b"original weights")
    manifest = tmp_path / "checksums.json"
    manifest.write_text(json.dumps({"model_lstm.pkl": file_digest(artifact)}))

    verify_model_artifact(artifact, manifest)  # unchanged: fine

    artifact.write_bytes(b"malicious payload")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_model_artifact(artifact, manifest)


def test_unknown_artifact_is_allowed_so_a_fresh_retrain_still_loads(tmp_path):
    artifact = tmp_path / "newly_trained.pkl"
    artifact.write_bytes(b"fresh")
    manifest = tmp_path / "checksums.json"
    manifest.write_text(json.dumps({"something_else.pkl": "0" * 64}))
    verify_model_artifact(artifact, manifest)  # must not raise


def test_shipped_artifacts_match_the_committed_manifest():
    """The manifest in the repo describes the artifacts in the repo."""
    manifest_path = PROJECT_ROOT / "models" / "checksums.json"
    if not manifest_path.exists():
        pytest.skip("no checksum manifest committed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        matches = list((PROJECT_ROOT / "models").rglob(name))
        if not matches:
            pytest.skip(f"{name} not present (LFS pointer or fresh clone)")
        assert file_digest(matches[0]) == expected, f"{name} does not match the manifest"


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

def test_defaults_are_not_wide_open(monkeypatch):
    for key in ("HOST", "CORS_ALLOWED_ORIGINS", "DEBUG_ERRORS", "WS_CHECK_ORIGIN"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings()
    assert settings.host == "127.0.0.1", "binding 0.0.0.0 exposes an unauthenticated API"
    assert "*" not in settings.cors_allowed_origins
    assert settings.debug_errors is False
    assert settings.ws_check_origin is True
