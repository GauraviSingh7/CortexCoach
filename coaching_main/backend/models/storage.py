import asyncio
import json
import logging
from typing import Dict, List
import uuid  # Add this line at the top

from backend.schemas.data_models import AudioChunk, ModelInferences, RealTimeFeedback, SessionReport


class ChromaDBStorage:
    """Handles ChromaDB integration for embeddings and metadata storage.

    Session persistence is optional: the orchestrator already tolerates a
    None storage backend. chromadb is therefore imported lazily, inside
    __init__, so that merely *not having it installed* degrades to
    "sessions are not persisted" instead of taking down the entire API at
    import time - which is what a module-level import did.
    """

    def __init__(self, persist_directory: str = None):
        import chromadb  # noqa: PLC0415 - optional dependency, see docstring
        from chromadb.config import Settings  # noqa: PLC0415

        from backend.config import settings  # noqa: PLC0415 - avoids an import cycle

        persist_directory = persist_directory or settings.chromadb_persist_dir
        # Telemetry off: chromadb 0.4.x calls posthog with an older signature
        # than the version it resolves to, so every client and collection
        # operation logs an ERROR traceback that has nothing to do with us.
        # The setting alone is not honoured in 0.4.x, so silence the logger
        # too - otherwise a working backend looks like a failing one.
        logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        # Two collections: one for real-time feedback, one for final reports
        self.sessions_collection = self.client.get_or_create_collection("coaching_sessions")
        self.feedback_collection = self.client.get_or_create_collection("real_time_feedback")

    async def store_session_chunk(
        self, session_id: str, chunk: AudioChunk, inferences: ModelInferences, feedback: RealTimeFeedback
    ):
        """Store processed chunk data with embeddings + metadata"""
        metadata = {
            "session_id": session_id,
            "timestamp": chunk.timestamp,
            "speaker": chunk.speaker,
            # emotion may legitimately be empty ("no signal"); max() on an
            # empty dict would raise, so record it as unknown instead.
            "emotion_primary": (
                max(inferences.emotion.items(), key=lambda x: x[1])[0]
                if inferences.emotion else "unknown"
            ),
            "interest_level": inferences.interest_level or 0.0,
            "grow_phase": feedback.grow_phase.phase,
            "engagement_score": feedback.engagement_score,
        }

        chunk_id = f"{session_id}_{chunk.timestamp}_{uuid.uuid4().hex[:6]}"

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self.feedback_collection.add(
                documents=[chunk.transcript],
                metadatas=[metadata],
                ids=[chunk_id],
            ),
        )

    async def store_session_report(self, report: SessionReport):
        """Store final session report summary & metadata"""
        # SessionReport is a Pydantic model; flatten nested dicts/lists to JSON
        # strings since ChromaDB metadata only accepts scalar values.
        raw = report.model_dump()
        metadata = {k: (v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
                    for k, v in raw.items()}
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self.sessions_collection.add(
                documents=[report.transcript_summary],
                metadatas=[metadata],
                ids=[report.session_id],
            ),
        )

    async def get_session_context(self, session_id: str, limit: int = 10) -> List[Dict]:
        """Retrieve recent session context"""
        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: self.feedback_collection.query(
                query_texts=["recent context"],
                where={"session_id": session_id},
                n_results=limit,
            ),
        )
        return results.get("metadatas", [[]])[0]

    async def delete_session(self, session_id: str) -> Dict[str, int]:
        """Erase every stored trace of one session.

        Coaching transcripts are stored here verbatim and unencrypted, so
        there has to be a way to remove one. Returns how many records went
        from each collection.

        ``session_id`` is coerced to ``str`` deliberately: Chroma's ``where``
        filter treats a dict value as an operator expression, so a non-string
        reaching it would be interpreted rather than matched.
        """
        session_id = str(session_id)
        loop = asyncio.get_event_loop()

        def _delete() -> Dict[str, int]:
            feedback = self.feedback_collection.get(where={"session_id": session_id})
            reports = self.sessions_collection.get(where={"session_id": session_id})

            feedback_ids = feedback.get("ids", []) or []
            report_ids = reports.get("ids", []) or []

            if feedback_ids:
                self.feedback_collection.delete(ids=feedback_ids)
            if report_ids:
                self.sessions_collection.delete(ids=report_ids)

            return {"chunks": len(feedback_ids), "reports": len(report_ids)}

        return await loop.run_in_executor(None, _delete)