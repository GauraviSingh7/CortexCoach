"""
Gemini narrative layer.

Gemini is used to *write* about the session, not to measure it. It receives
the metrics the pipeline already computed - GROW distribution and coverage,
engagement, listening and questioning breakdowns, sarcasm and digression
moments, learning style, and which models were degraded - and returns prose
only. The caller merges just the prose fields back in.

Previously this class received nothing but ``speaker``/``transcript``/
``timestamp`` for the first ten chunks and was asked to invent
``grow_phases``, ``coaching_effectiveness``, ``emotional_journey`` and
engagement figures. Those invented numbers then replaced the computed ones,
which is why a Gemini-generated report could contain less information than
the local analyzer's.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional, Sequence

from google import genai

from backend.config import settings

logger = logging.getLogger(__name__)


class GeminiAnalyzer:
    """Generates the narrative sections of a session report.

    Uses the Google Gen AI SDK (``google-genai``). The previous SDK,
    ``google-generativeai``, was deprecated on 30 November 2025 and is no
    longer maintained.

    Model ids are configuration, not constants. ``gemini-2.5-flash``, which
    this class used to hardcode, reached its shutdown date on 1 December
    2026 - requests to it are now silently rerouted, so pinning an id in
    source means the code quietly stops doing what it says. Override with
    ``GEMINI_MODEL`` / ``GEMINI_FALLBACK_MODELS``.
    """

    def __init__(self, api_key: str, model: Optional[str] = None,
                 fallbacks: Optional[Sequence[str]] = None):
        self.client = None
        self.model_name: Optional[str] = None

        # Candidate order: explicit argument, then the configured primary,
        # then the configured fallbacks, de-duplicated but order-preserving.
        candidates: List[str] = []
        for name in [model, settings.gemini_model, *(fallbacks or settings.gemini_fallback_models)]:
            if name and name not in candidates:
                candidates.append(name)

        if not api_key:
            logger.info("No Gemini API key; reports will use local analysis only.")
            return

        try:
            self.client = genai.Client(api_key=api_key)
        except Exception as exc:
            logger.warning("Gemini client construction failed: %s. Gemini disabled.", exc)
            return

        # Constructing a client validates nothing, so ask the service which
        # of the candidates it will actually serve. One cheap call at startup
        # beats discovering a retired model id mid-report.
        self.model_name = self._first_available(candidates)
        if self.model_name:
            logger.info("Gemini model selected: %s", self.model_name)
        else:
            logger.warning(
                "None of the candidate Gemini models are available (%s); "
                "falling back to %s and letting the first call decide.",
                ", ".join(candidates), candidates[0],
            )
            self.model_name = candidates[0]

    def _first_available(self, candidates: Sequence[str]) -> Optional[str]:
        """Return the first candidate the API lists as usable, if we can tell.

        A failure to list models is not fatal - the key may lack the
        permission while still being able to generate - so this returns
        ``None`` and the caller proceeds optimistically.
        """
        try:
            available = {
                m.name.removeprefix("models/")
                for m in self.client.models.list()
                if getattr(m, "name", None)
            }
        except Exception as exc:
            logger.debug("Could not list Gemini models (%s); skipping availability check", exc)
            return None

        for candidate in candidates:
            if candidate in available:
                return candidate
        return None

    @property
    def model(self):
        """Back-compat shim: truthy when Gemini is usable.

        Callers test ``if analyzer.model`` to decide whether to attempt a
        narrative pass.
        """
        return self.client if self.model_name else None

    # -- report narration --------------------------------------------------

    async def generate_session_report(
        self,
        session_data: Dict[str, Any],
        computed: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Return narrative fields for a session.

        Only ``key_insights``, ``recommendations`` and ``transcript_summary``
        are returned; the caller keeps its own computed metrics.
        """
        if not self.client or not self.model_name:
            raise RuntimeError("Gemini model not available")

        computed = computed or {}
        prompt = self._build_prompt(session_data, computed)
        response = await self.client.aio.models.generate_content(
            model=self.model_name, contents=prompt
        )
        parsed = self._parse_json(response.text or "")

        return {
            "key_insights": self._as_str_list(parsed.get("key_insights")),
            "recommendations": self._as_str_list(parsed.get("recommendations")),
            "transcript_summary": str(parsed.get("transcript_summary") or "").strip(),
        }

    def _build_prompt(
        self, session_data: Dict[str, Any], computed: Dict[str, Any]
    ) -> str:
        chunks = session_data.get("chunks", []) or []
        model_status = computed.get("model_status", {}) or {}
        degraded = model_status.get("degraded", [])

        caveat = (
            "\nIMPORTANT: these signals came from rule-based heuristics rather "
            f"than trained models: {', '.join(degraded)}. Do not overstate "
            "their precision in your narrative.\n" if degraded else ""
        )

        return f"""You are an expert coaching supervisor writing up a session.

All figures below were computed by the application. Treat them as facts:
do NOT recalculate, contradict or invent metrics.

SESSION
- Duration: {session_data.get('duration', 0):.1f} minutes
- Turns: {len(chunks)} ({computed.get('participants', {})})

GROW PHASES
{self._fmt(computed.get('grow_phases'))}
Coverage: {self._fmt(computed.get('grow_coverage'))}

COACHING EFFECTIVENESS
{self._fmt(computed.get('coaching_effectiveness'))}

QUESTIONING BREAKDOWN
{self._fmt(computed.get('questioning')) or 'Not computed'}

LISTENING BREAKDOWN
{self._fmt(computed.get('listening')) or 'Not computed'}

ENGAGEMENT
{self._fmt(computed.get('engagement')) or 'Not computed'}

THEMES
{self._fmt(computed.get('themes')) or 'None identified'}
Mentions per theme: {self._fmt(computed.get('theme_breakdown')) or 'n/a'}

LEARNING STYLE (VAK)
{self._fmt(computed.get('learning_style_analysis')) or 'Insufficient data'}

SARCASM
{self._fmt(computed.get('sarcasm_summary')) or 'None detected'}

DIGRESSION
{self._fmt(computed.get('digression_summary')) or 'None detected'}

EMOTIONAL JOURNEY
{self._fmt(computed.get('emotional_journey'))}
{caveat}
TRANSCRIPT
{self._format_transcript(chunks)}

Write the narrative sections. Return ONLY this JSON, no markdown fences:
{{
  "key_insights": ["3-6 specific observations grounded in the data above"],
  "recommendations": ["3-5 concrete, actionable suggestions for the coach"],
  "transcript_summary": "One paragraph: what was discussed, how the coach worked, where it landed."
}}"""

    # -- helpers -----------------------------------------------------------

    @staticmethod
    def _format_transcript(chunks: Sequence[Any], limit: int = 60) -> str:
        """Full conversation, not the first ten turns."""
        if not chunks:
            return "No interactions recorded."
        lines = []
        for index, chunk in enumerate(chunks[:limit], start=1):
            speaker = getattr(chunk, "speaker", None) or (
                chunk.get("speaker") if isinstance(chunk, dict) else "unknown"
            )
            text = getattr(chunk, "transcript", None) or (
                chunk.get("transcript") if isinstance(chunk, dict) else ""
            )
            lines.append(f"{index}. [{speaker}] {text}")
        if len(chunks) > limit:
            lines.append(f"... ({len(chunks) - limit} further turns omitted)")
        return "\n".join(lines)

    @staticmethod
    def _fmt(value: Any) -> str:
        if not value:
            return ""
        return json.dumps(value, indent=2, default=str)

    @staticmethod
    def _as_str_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        return []

    def _parse_json(self, raw_text: str) -> Dict[str, Any]:
        """Extract a JSON object from a model response."""
        text = (raw_text or "").strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        for match in re.findall(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL):
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue

        braces = re.findall(r"\{.*\}", text, re.DOTALL)
        for match in sorted(braces, key=len, reverse=True):
            try:
                return json.loads(match)
            except json.JSONDecodeError:
                continue

        logger.error("Could not parse Gemini JSON. Raw output: %.500s", text)
        raise ValueError("Could not extract valid JSON from Gemini response")
