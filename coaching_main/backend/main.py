"""
FastAPI Backend for AI Coaching Observer
FULLY CORRECTED VERSION - Ready to use
"""
import logging
from typing import Literal, Optional

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi import Path as PathParam
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import settings
from backend.core.orchestrator import CoachingObserverSystem
from backend.security import origin_allowed, public_error, unique_upload_path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Coaching Observer API",
    description="Real-time coaching session analysis and feedback",
    version="1.0.0"
)

# CORS middleware.
#
# This was allow_origins=["*"] with allow_credentials=True. Starlette echoes
# the requesting origin back when credentials are enabled, so that pairing
# meant "any origin, with cookies" - and since the API has no authentication,
# any page the user happened to visit could drive a coaching session, read the
# live transcript and upload files. The allow-list is the two local dashboards
# by default; override with CORS_ALLOWED_ORIGINS.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

# Global orchestrator instance
orchestrator: Optional[CoachingObserverSystem] = None


# Request/Response Models
class SessionStartRequest(BaseModel):
    """Body for ``POST /session/start``.

    Every field is constrained. ``session_type`` used to be a bare ``str``,
    so an unrecognised value fell through to the *live* branch in the
    orchestrator instead of being rejected.
    """

    session_type: Literal["live", "file", "replay"] = "live"
    #: PyAudio device ordinal. Bounded because it is passed straight to the
    #: audio layer.
    device_index: Optional[int] = Field(default=None, ge=0, le=255)
    #: Which diarization label is the coach, in file/replay mode.
    coach_speaker_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,16}$")
    #: Replay mode only. Validated against settings.transcript_roots before
    #: use - unrestricted, this is an arbitrary server-side file read whose
    #: contents get broadcast to every WebSocket client.
    transcript_path: Optional[str] = Field(default=None, max_length=512)


class SessionStartResponse(BaseModel):
    session_id: str
    status: str


@app.on_event("startup")
async def startup_event():
    """Initialize the coaching observer system on startup"""
    global orchestrator
    
    assemblyai_key = settings.assemblyai_key
    gemini_key = settings.gemini_key

    if not assemblyai_key:
        logger.warning("⚠️ ASSEMBLYAI_API_KEY not found in environment variables")
    
    if not gemini_key:
        logger.warning("⚠️ GEMINI_API_KEY not found - reports will use local analysis only")
    
    orchestrator = CoachingObserverSystem(
        assemblyai_key=assemblyai_key,
        gemini_key=gemini_key
    )
    
    logger.info("✅ AI Coaching Observer API started successfully")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    global orchestrator
    if orchestrator and orchestrator.session_active:
        try:
            await orchestrator.stop_session()
        except Exception as exc:  # noqa: BLE001 - shutdown must not raise
            logger.warning("Session cleanup on shutdown failed: %s", exc)
    logger.info("👋 AI Coaching Observer API shutting down")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "AI Coaching Observer API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "session_active": orchestrator.session_active if orchestrator else False
    }


@app.get("/devices/audio")
async def get_audio_devices():
    """Get available audio input devices"""
    try:
        if not orchestrator:
            raise HTTPException(status_code=500, detail="System not initialized")
        
        devices = orchestrator.get_available_audio_devices()
        return {"devices": devices}
    
    except HTTPException:
        # Raised deliberately above - it carries the right status and
        # message, so it must not be re-wrapped as a 500 below.
        raise
    except Exception as e:
        logger.error("Error getting audio devices: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=public_error(e, debug=settings.debug_errors,
                                fallback="Could not enumerate audio devices"),
        ) from e


@app.post("/session/start", response_model=SessionStartResponse)
async def start_session(request: SessionStartRequest):
    """Start a new coaching session"""
    try:
        if not orchestrator:
            raise HTTPException(status_code=500, detail="System not initialized")
        
        if orchestrator.session_active:
            raise HTTPException(
                status_code=409,
                detail=(
                    "A session is already running "
                    f"({orchestrator.state.session_type if orchestrator.state else 'live'}). "
                    "Stop it before starting another."
                ),
            )
        
        # Replay mode reads a stored transcript, so it needs no API key.
        if request.session_type != "replay" and not settings.assemblyai_key:
            raise HTTPException(
                status_code=500,
                detail="ASSEMBLYAI_API_KEY not configured. Please set it in your .env file."
            )

        # Confine the replay transcript to a configured root. Without this
        # the request body names any file on the server and the pipeline
        # streams its contents to every WebSocket client.
        transcript_path = request.transcript_path
        if transcript_path:
            try:
                transcript_path = str(settings.resolve_transcript(transcript_path))
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        session_id = await orchestrator.start_session(
            session_type=request.session_type,
            device_index=request.device_index,
            file_path=transcript_path,
            coach_speaker_id=request.coach_speaker_id
        )
        
        logger.info(f"✅ Session started: {session_id}")
        
        return SessionStartResponse(
            session_id=session_id,
            status="started"
        )
        
    except RuntimeError as e:
        # RuntimeError here is the orchestrator reporting a condition the
        # user can act on (no microphone, bad transcript), so the text is
        # worth surfacing even with debug errors off.
        logger.error("Error starting session: %s", e, exc_info=True)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except HTTPException:
        # Raised deliberately above - it carries the right status and
        # message, so it must not be re-wrapped as a 500 below.
        raise
    except Exception as e:
        logger.error("Unexpected error starting session: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=public_error(e, debug=settings.debug_errors,
                                fallback="Could not start the session"),
        ) from e


@app.post("/session/start/file")
async def start_file_session(
    file: UploadFile = File(...),
    coach_speaker_id: Optional[str] = Query(default=None, pattern=r"^[A-Za-z0-9_-]{1,16}$"),
):
    """Start a session by uploading an audio file"""
    try:
        if not orchestrator:
            raise HTTPException(status_code=500, detail="System not initialized")
        
        if orchestrator.session_active:
            raise HTTPException(
                status_code=409,
                detail=(
                    "A session is already running "
                    f"({orchestrator.state.session_type if orchestrator.state else 'live'}). "
                    "Stop it before starting another."
                ),
            )
        
        # The filename is attacker-controlled. This used to be
        # `upload_dir / file.filename`, so "../../models/x.pkl" escaped the
        # upload directory - and the model adapters unpickle everything
        # under models/ at startup, which made it code execution.
        try:
            file_path = unique_upload_path(
                settings.upload_dir, file.filename, settings.allowed_audio_extensions
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Stream to disk with a hard ceiling. `await file.read()` buffered
        # the whole body in memory first, so a large upload was a trivial
        # way to exhaust RAM on an unauthenticated endpoint.
        max_bytes = settings.max_upload_mb * 1024 * 1024
        written = 0
        try:
            with open(file_path, "wb") as handle:
                while chunk := await file.read(1024 * 1024):
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError(
                            f"Upload exceeds the {settings.max_upload_mb} MB limit"
                        )
                    handle.write(chunk)
        except ValueError as exc:
            file_path.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except Exception:
            file_path.unlink(missing_ok=True)
            raise

        # Start session with file
        session_id = await orchestrator.start_session(
            session_type="file",
            file_path=str(file_path),
            coach_speaker_id=coach_speaker_id
        )

        return {
            "session_id": session_id,
            "status": "started",
            "type": "file",
            # The sanitised name, not the one the client sent.
            "filename": file_path.name
        }

    except HTTPException:
        # Raised deliberately above - it carries the right status and
        # message, so it must not be re-wrapped as a 500 below.
        raise
    except Exception as e:
        logger.error("Error starting file session: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=public_error(e, debug=settings.debug_errors,
                                fallback="Could not start the file session"),
        ) from e


@app.post("/session/stop")
async def stop_session():
    """Stop the current coaching session and generate report.

    Idempotent: if there is no active session but we already produced a
    report for the most recent one, return it again instead of 400.
    Avoids the retry-cascade UX when the frontend times out and re-posts.
    """
    try:
        if not orchestrator:
            raise HTTPException(status_code=500, detail="System not initialized")

        if not orchestrator.session_active:
            if orchestrator.last_report is not None:
                logger.info("Stop called with no active session — returning cached last report")
                return {
                    "status": "stopped",
                    "report": orchestrator.last_report.model_dump(),
                    "report_file": None,
                    "cached": True
                }
            raise HTTPException(status_code=400, detail="No active session")

        report = await orchestrator.stop_session()
        
        # Save report to file
        reports_dir = settings.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        
        report_file = reports_dir / f"{report.session_id}.json"
        with open(report_file, "w") as f:
            f.write(report.model_dump_json(indent=2))
        
        # Also save as latest
        latest_file = reports_dir / "coaching_analysis_full_report.json"
        with open(latest_file, "w") as f:
            f.write(report.model_dump_json(indent=2))
        
        return {
            "status": "stopped",
            "report": report.model_dump(),
            # Filename only. The absolute server path is an internal
            # detail the dashboard never needed.
            "report_file": report_file.name
        }
    
    except HTTPException:
        # Raised deliberately above - it carries the right status and
        # message, so it must not be re-wrapped as a 500 below.
        raise
    except Exception as e:
        logger.error("Error stopping session: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=public_error(e, debug=settings.debug_errors,
                                fallback="Could not stop the session"),
        ) from e


@app.get("/session/status")
async def get_session_status():
    """Get current session status"""
    if not orchestrator:
        raise HTTPException(status_code=500, detail="System not initialized")
    
    state = orchestrator.state if orchestrator.session_active else None

    return {
        "active": orchestrator.session_active,
        "session_id": orchestrator.session_id if orchestrator.session_active else None,
        "chunks_processed": len(orchestrator.session_data.get("chunks", [])) if orchestrator.session_active else 0,
        "session_type": state.session_type if state else None,
        # Replay/file sources run out; the dashboard uses this to stop
        # polling and prompt for the report. Always False for live mode.
        "source_finished": bool(state.source_finished) if state else False,
        # A live capture thread that died leaves the session looking healthy
        # while nothing is recorded. Surface it instead.
        "capture_warning": (
            getattr(orchestrator.audio_processor, "capture_warning", None)
            if orchestrator.session_active and orchestrator.audio_processor
            else None
        ),
        "capture_error": (
            getattr(orchestrator.audio_processor, "stream_error", None)
            if orchestrator.session_active and orchestrator.audio_processor
            else None
        ),
        # Diarization that merged two voices onto one label makes every
        # per-role metric misleading. Surface it live rather than letting
        # the dashboard present a lopsided split as fact.
        "speaker_confidence": (
            orchestrator._speaker_confidence() if orchestrator.session_active else {}
        ),
        # Frames the capture thread had to drop because the queue was full.
        # This counter was incremented and never read, so lost speech - and
        # therefore lost turns - left no trace anywhere.
        "frames_dropped": (
            getattr(orchestrator.audio_processor, "_frames_dropped", 0)
            if orchestrator.session_active and orchestrator.audio_processor
            else 0
        ),
    }


@app.websocket("/ws/feedback")
async def websocket_feedback(websocket: WebSocket):
    """WebSocket endpoint for real-time coaching feedback.

    Checks happen *before* ``accept()``. CORS middleware does not apply to
    WebSockets, so without the origin check any page in the user's browser
    could subscribe to the live transcript of a private coaching session.
    """
    origin = websocket.headers.get("origin")
    if settings.ws_check_origin and not origin_allowed(origin, settings.cors_allowed_origins):
        logger.warning("Rejected WebSocket handshake from origin %r", origin)
        await websocket.close(code=1008, reason="Origin not allowed")
        return

    if not orchestrator:
        await websocket.close(code=1011, reason="System not initialized")
        return

    if len(orchestrator.websocket_clients) >= settings.ws_max_clients:
        logger.warning("Refused WebSocket client: %d already connected", settings.ws_max_clients)
        await websocket.close(code=1013, reason="Too many clients")
        return

    await websocket.accept()

    # Add client to orchestrator's websocket clients
    orchestrator.websocket_clients.add(websocket)
    logger.info(f"✅ WebSocket client connected. Total clients: {len(orchestrator.websocket_clients)}")
    
    try:
        # Keep connection alive and receive messages if needed
        while True:
            try:
                # Wait for messages from client (e.g., ping/pong)
                data = await websocket.receive_text()
                logger.debug(f"Received from client: {data}")
                
                # Echo back or handle client messages
                if data == "ping":
                    await websocket.send_text("pong")
                    
            except WebSocketDisconnect:
                break
            except Exception as e:
                logger.error(f"WebSocket error: {e}")
                break
    
    finally:
        # Remove client on disconnect
        orchestrator.websocket_clients.discard(websocket)
        logger.info(f"❌ WebSocket client disconnected. Remaining clients: {len(orchestrator.websocket_clients)}")


@app.delete("/session/{session_id}")
async def delete_session(session_id: str = PathParam(pattern=r"^[A-Za-z0-9_-]{1,64}$")):
    """Erase a stored session: its ChromaDB records and its report file.

    Coaching transcripts are stored verbatim and unencrypted, so there has
    to be a supported way to remove one rather than deleting directories by
    hand.
    """
    if not orchestrator:
        raise HTTPException(status_code=500, detail="System not initialized")

    if orchestrator.session_active and orchestrator.session_id == session_id:
        raise HTTPException(
            status_code=409, detail="That session is still running. Stop it first."
        )

    deleted = {"chunks": 0, "reports": 0, "report_file": False}

    if orchestrator.storage:
        try:
            deleted.update(await orchestrator.storage.delete_session(session_id))
        except Exception as e:
            logger.error("Could not delete session %s from storage: %s", session_id, e,
                         exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=public_error(e, debug=settings.debug_errors,
                                    fallback="Could not delete the stored session"),
            ) from e

    # session_id is pattern-constrained above, so it cannot traverse here.
    report_file = settings.reports_dir / f"{session_id}.json"
    if report_file.exists():
        report_file.unlink()
        deleted["report_file"] = True

    return {"session_id": session_id, "deleted": deleted}


@app.get("/model-status")
async def get_model_status():
    """Get the status of all ML models"""
    try:
        if not orchestrator:
            raise HTTPException(status_code=500, detail="System not initialized")
        
        # Returns per-model state ("trained" / "heuristic" / "unavailable")
        # with the blocking reason attached. The previous version reported
        # "all_loaded: true" whenever the wrapper classes constructed, which
        # they always did - even with no weights in memory.
        return orchestrator.inference_engine.get_model_status()
    
    except HTTPException:
        # Raised deliberately above - it carries the right status and
        # message, so it must not be re-wrapped as a 500 below.
        raise
    except Exception as e:
        logger.error("Error getting model status: %s", e, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=public_error(e, debug=settings.debug_errors,
                                fallback="Could not read model status"),
        ) from e


if __name__ == "__main__":
    import uvicorn
    
    # Run the server
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        log_level="info"
    )
