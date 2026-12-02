from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


@dataclass
class AudioChunk:
    """A processed audio chunk with its transcript and speaker attribution."""

    timestamp: float
    duration: float
    speaker: str  # "coach" or "coachee"
    transcript: str
    audio_data: Optional[bytes] = None
    speaker_id: Optional[str] = None  # Raw diarization id, e.g. "SPEAKER_A"
    is_final: bool = True             # False while the utterance is in progress


@dataclass
class ModelInferences:
    """Raw output of the trained models for one chunk.

    Every field is ``Optional`` and defaults to ``None``, which means "no
    trained model produced this value". That is deliberately distinct from
    a real prediction: the orchestrator substitutes a labelled heuristic
    and records which source was used. Defaulting these to neutral values
    is what previously made every turn report 100% neutral emotion and a
    constant 0.30 sarcasm score.
    """

    emotion: Optional[Dict[str, float]] = None
    interest_level: Optional[float] = None
    sarcasm_score: Optional[float] = None
    vak_style: Optional[Dict[str, float]] = None
    digression_score: Optional[float] = None

    # Provenance: "model", "heuristic" or None.
    emotion_source: Optional[str] = None
    sarcasm_source: Optional[str] = None
    vak_source: Optional[str] = None
    interest_source: Optional[str] = None


@dataclass
class GROWPhase:
    """GROW model phase classification for one turn."""

    phase: str  # "Goal", "Reality", "Options", "Way Forward" or "Uncertain"
    confidence: float
    reasoning: str
    inherited: bool = False  # True when continuing the phase already in progress


@dataclass
class RealTimeFeedback:
    """Per-turn feedback pushed to connected dashboards."""

    timestamp: float
    speaker: str
    grow_phase: GROWPhase
    emotion_trend: Dict[str, float]
    engagement_score: float
    coaching_quality: Dict[str, Any]  # scores plus listening_moves
    suggestions: List[str]
    emotion_source: Optional[str] = None


@dataclass
class SpeakerRevision:
    """A correction to speaker labels on turns already emitted.

    AssemblyAI re-clusters speakers as a session goes on and sends back the
    turns whose labels changed. This travels down the same queue as
    :class:`AudioChunk` so the orchestrator can rewrite the affected turns
    in order, rather than racing the pipeline from another thread.
    """

    #: turn_order -> corrected diarization label.
    revisions: Dict[int, str] = field(default_factory=dict)
    #: diarization label -> role ("coach"/"coachee") after re-deciding.
    roles: Dict[str, str] = field(default_factory=dict)


class SessionReport(BaseModel):
    """Final session assessment."""

    session_id: str
    duration_minutes: float
    participants: Dict[str, Dict[str, float]]
    grow_phases: List[Dict]
    emotional_journey: Dict[str, List]
    learning_style_analysis: Dict[str, float]
    key_insights: List[str]
    coaching_effectiveness: Dict[str, float]
    recommendations: List[str]
    transcript_summary: str
    sarcasm_summary: Dict[str, Any] = {}
    digression_summary: Dict[str, Any] = {}

    #: Turn-level GROW coverage: how much of the session could be attributed
    #: to a phase at all. Kept separate from ``grow_phases`` so percentages
    #: there always describe classified turns and sum to 100%.
    grow_coverage: Dict[str, Any] = {}

    #: Which models were trained vs. running on documented heuristics.
    model_status: Dict[str, Any] = {}

    #: Provenance per signal, e.g. {"emotion": "heuristic", ...}.
    analysis_sources: Dict[str, str] = {}

    # The four below were computed all along but collapsed into
    # ``coaching_effectiveness``' two scalars before they reached the report
    # or the narrative pass, which is why a Gemini report could say less
    # than the local analyzer knew.

    #: {total, open, closed, powerful, ratio} over coach turns.
    questioning: Dict[str, Any] = {}

    #: {listening_indicators, reflections, by_move, frequency} over coach turns.
    listening: Dict[str, Any] = {}

    #: {average, trend, low_points} - only ``average`` used to survive.
    engagement: Dict[str, Any] = {}

    #: Dominant conversation themes, most prominent first.
    themes: List[str] = []

    #: Mentions per theme, including those below the prominence floor.
    theme_breakdown: Dict[str, int] = {}

    #: Standing caveat on ``learning_style_analysis``. VAK is reported
    #: because the product has always reported it, but the learning-styles
    #: hypothesis is not evidenced and there is no labelled corpus to train
    #: against - so whichever path produced the numbers, they describe the
    #: sensory language a client used rather than measuring a preference.
    #: Carried in the report so a reader cannot see the figures without it.
    learning_style_confidence: Dict[str, Any] = {}

    #: Whether the coach/coachee split can be trusted. Diarization that
    #: merges two voices onto one label makes every per-role number
    #: misleading, and that used to be invisible in the report.
    speaker_confidence: Dict[str, Any] = {}
