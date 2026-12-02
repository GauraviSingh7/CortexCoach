"""Display thresholds and derived metrics, in one place.

These values were inline literals repeated across the UI: 0.3 / 0.6 for
engagement, focus and sarcasm bands appeared four separate times in
``live.py`` alone, with a different pair again in ``StatsBanner.tsx``
(0.4 / 0.6). Worse, none of them matched the backend: a turn is recorded
as sarcastic at ``backend/analysis/sarcasm.py::SARCASM_THRESHOLD`` =
0.45, while the UI called the same turn "Possibly Sarcastic" from 0.3 and
"Sarcastic" only from 0.6. So the banner and the report could describe
the same number differently.

The backend is the source of truth for anything it defines, and this
module imports it rather than restating it.

The derived metrics live here too. ``focus = 1 - digression`` and
``authenticity = 1 - sarcasm`` are business rules the backend never
defines, and they were computed independently in two files each.
"""

from __future__ import annotations

from typing import Tuple

try:
    # The dashboard normally runs beside the backend, so prefer its value.
    from backend.analysis.sarcasm import SARCASM_THRESHOLD
except ImportError:  # pragma: no cover - UI started without backend on path
    SARCASM_THRESHOLD = 0.45

#: Engagement bands. Below LOW is a problem, above HIGH is good.
ENGAGEMENT_LOW = 0.3
ENGAGEMENT_HIGH = 0.6

#: Digression bands. Above DRIFTING the conversation is wandering;
#: above OFF_TOPIC it has left the subject.
DIGRESSION_DRIFTING = 0.3
DIGRESSION_OFF_TOPIC = 0.6

#: Below this a turn reads as sincere. The upper bound is the backend's
#: own threshold, so "Sarcastic" in the UI means exactly what
#: ``sarcasm_summary`` in the report counted.
SARCASM_SINCERE = 0.3
SARCASM_DETECTED = SARCASM_THRESHOLD


def focus_from_digression(digression: float) -> float:
    """Topic focus is the complement of digression."""
    return max(0.0, min(1.0, 1.0 - digression))


def authenticity_from_sarcasm(sarcasm: float) -> float:
    """Tone authenticity is the complement of the sarcasm score."""
    return max(0.0, min(1.0, 1.0 - sarcasm))


def engagement_band(engagement: float) -> Tuple[str, str]:
    """(icon, label) for an engagement score."""
    if engagement > ENGAGEMENT_HIGH:
        return "🟢", "Engaged"
    if engagement > ENGAGEMENT_LOW:
        return "🟡", "Moderate"
    return "🔴", "Low"


def focus_band(digression: float) -> Tuple[str, str]:
    """(icon, label) for a digression score."""
    if digression < DIGRESSION_DRIFTING:
        return "🟢", "Focused"
    if digression < DIGRESSION_OFF_TOPIC:
        return "🟡", "Drifting"
    return "🔴", "Off-Topic"


def sarcasm_band(sarcasm: float) -> Tuple[str, str]:
    """(icon, label) for a sarcasm score.

    The middle band is "Possibly Sarcastic" and only scores at or above
    the backend's threshold are called sarcastic outright, so the UI never
    claims something the report does not also count.
    """
    if sarcasm < SARCASM_SINCERE:
        return "🟢", "Genuine"
    if sarcasm < SARCASM_DETECTED:
        return "🟡", "Possibly Sarcastic"
    return "😏", "Sarcastic"


def format_metric(value, digits: int = 2, *, unavailable: str = "Not Available") -> str:
    """Render a score that may legitimately be missing.

    "Not Available" is the honest answer when a model is degraded and a
    signal was never computed - 0.00 would read as a measurement of zero.
    This existed twice, in ``panels.py`` and ``report.py``, with the same
    intent and separate implementations.
    """
    if isinstance(value, (int, float)) and value > 0:
        return f"{value:.{digits}f}"
    return unavailable


def dominant_emotion(distribution) -> str:
    """Highest-scoring emotion in a distribution, or "" when empty.

    The same argmax was written three times - ``live.py``,
    ``lib/format.ts`` and ``backend/models/storage.py``.
    """
    if not distribution:
        return ""
    return max(distribution.items(), key=lambda kv: kv[1])[0]
