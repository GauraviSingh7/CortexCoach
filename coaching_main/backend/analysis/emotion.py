"""
Text-based emotion estimation.

This is a lexicon heuristic and is labelled as such everywhere it surfaces.
The shipped ``models/emotion_recognition/model_weight.pth`` is a graph
convolution network over 40-dimensional *audio* features with 6 output
classes; it needs torch-geometric plus a real audio feature pipeline, and
cannot score text at all. See :mod:`backend.models.model_status`.

The function returns ``{}`` when it finds no emotional signal. Callers must
render that as "not available" rather than substituting neutral - reporting
a confident ``{"neutral": 1.0}`` for every turn was the single most
misleading output in the previous build.
"""

from __future__ import annotations

import re
from typing import Dict, Sequence

from backend.analysis.text import normalize

#: Emotion vocabulary, weighted by how strongly each term implies the label.
_LEXICON: Dict[str, Dict[str, float]] = {
    "happy": {
        "happy": 2.0, "glad": 1.5, "pleased": 1.5, "joy": 2.0, "delighted": 2.0,
        "wonderful": 1.5, "great": 1.0, "love": 1.5, "enjoy": 1.5, "grateful": 1.5,
        "thank you": 1.0,
    },
    "excited": {
        "excited": 2.0, "excites": 2.0, "exciting": 2.0, "thrilled": 2.0,
        "eager": 1.5, "energised": 1.5, "energized": 1.5, "pumped": 1.5,
        "can't wait": 2.0, "genuinely": 0.5, "unreal": 1.0,
    },
    "hopeful": {
        "hope": 1.5, "hopeful": 2.0, "optimistic": 2.0, "looking forward": 1.5,
        "workable": 1.5, "possible": 1.0, "i'll do it": 1.0, "committed": 1.0,
        # Coaching register. In the Options and Way Forward phases a client
        # expresses hope by naming what they will do, not by saying
        # "hopeful" - which is why those turns used to read as no emotion
        # at all. Weights are modest because each term alone is weak; two
        # or three together clear the evidence floor, one does not.
        "i could": 0.9, "i can": 0.7, "i will": 0.9, "i'll": 0.9,
        "going to": 0.7, "i'd like": 0.9, "i want to": 0.8,
        "first step": 1.2, "next step": 1.2, "plan to": 1.2,
        "by friday": 0.8, "tomorrow": 0.6, "concrete": 1.0,
        "something i can": 1.2, "get a grip": 1.0, "actionable": 1.2,
        "volunteer": 0.9, "i'd walk": 0.8, "worth a": 0.8,
        "owning": 1.0, "leading": 0.9, "come to me": 1.0,
        "booking": 1.2, "setting a": 1.0, "doing it": 1.0,
        "specifics": 1.0, "act on": 1.2, "walk out with": 1.2,
        "mentor": 0.9, "present the": 0.9, "speak up": 1.0,
    },
    "relieved": {
        "relief": 2.5, "relieved": 2.5, "lighter": 2.0, "weight off": 2.0,
        "finally": 1.0, "at last": 1.0, "makes sense now": 1.5,
        "way lighter": 2.5, "off my chest": 2.0, "breathe": 1.5,
        "unburdened": 2.0, "glad that's": 1.5,
    },
    "sad": {
        "sad": 2.0, "hurt": 1.8, "hurts": 1.8, "stings": 1.8, "down": 1.0,
        "disappointed": 2.0, "unhappy": 2.0, "miserable": 2.0, "heavy": 1.5,
        "lonely": 2.0, "defeated": 2.0,
    },
    "frustrated": {
        "frustrated": 2.5, "frustration": 2.5, "annoyed": 2.0, "annoying": 2.0,
        "angry": 2.0, "mad": 1.5, "irritated": 2.0, "resentful": 2.5,
        "fed up": 2.0, "sick of": 2.0, "passed over": 1.5, "nobody": 0.8,
        "hilarious": 0.8,
        # Coaching register: the grievance vocabulary clients actually use.
        "keep getting": 1.2, "third cycle": 1.0, "over and over": 1.4,
        "go around me": 1.4, "went around": 1.2, "unfair": 2.0,
        "nobody else": 1.2, "no one noticed": 1.5, "didn't even": 1.0,
        "wasted": 1.5, "pointless": 1.8,
    },
    "anxious": {
        "worried": 2.0, "worry": 2.0, "anxious": 2.5, "nervous": 2.0,
        "scared": 2.0, "afraid": 2.0, "uneasy": 1.5, "exposed": 1.8,
        "vulnerable": 1.8, "lose my nerve": 2.0, "not sure": 1.0,
        "stuck": 1.5, "guessing": 1.0,
        # Coaching register: self-protective hedging. A client rarely says
        # "I am anxious" - they say they hang back, or stay quiet, or need
        # to be certain before speaking.
        "hang back": 1.5, "stay quiet": 1.5, "hundred percent": 1.2,
        "chaos": 1.0, "hesitant": 1.8, "hold back": 1.5,
        "second-guess": 1.8, "second guess": 1.8, "overthink": 1.6,
        "what if": 0.8, "afraid of": 2.0, "risky": 1.0,
    },
    "conflicted": {
        "complicated": 1.5, "torn": 2.0, "mixed": 1.5, "but also": 1.2,
        "weirdly": 1.2, "kind of": 0.6, "pretending": 1.5,
        # Coaching register: the sound of a client mid-realisation -
        # unclear, reconsidering, or holding two readings at once.
        "a blur": 1.6, "blurry": 1.4, "i guess": 1.0, "sort of": 0.8,
        "i suppose": 1.0, "doing wrong": 1.2, "never thought": 1.4,
        "on the other hand": 1.5, "part of me": 1.8, "conflicted": 2.5,
        "not that simple": 1.6, "more complicated": 1.8, "unsure": 1.6,
        "i don't know": 1.0, "ambivalent": 2.0,
    },
}

# Clause splitters - negation is scoped to the clause it appears in.
_CLAUSE_SPLIT = re.compile(r"[.!?;,]| but | and | because | although | though ")
_NEGATORS = ("not", "never", "no", "dont", "don't", "didnt", "didn't",
             "isnt", "isn't", "wasnt", "wasn't", "cant", "can't", "wouldn't")

#: A pronoun between a negator and an emotion term means the term belongs
#: to a new predicate, so the negation does not reach it.
_SCOPE_BREAKERS = frozenset({
    "it", "that", "this", "which", "they", "he", "she", "we", "you", "i",
    "there", "everything", "something", "nothing",
})

#: How many words before a term a negator may sit and still govern it.
#: 4 covers "not happy" and "didn't really feel great". Distance alone is
#: not enough to stop a negator reaching into the *next* predicate, so
#: _SCOPE_BREAKERS closes the scope as well.
_NEGATION_WINDOW = 4

#: Minimum total weight before we claim any emotional reading at all.
_MIN_EVIDENCE = 1.5


def _clause_is_negated(clause: str) -> bool:
    tokens = re.findall(r"[a-z']+", clause.lower())
    return any(tok in _NEGATORS for tok in tokens)


def _negated_at(clause: str, position: int) -> bool:
    """Whether a negator governs the term starting at *position*.

    Clause-wide negation is too blunt. "because caring and then not
    getting it hurts more" is unambiguously painful, but a clause-level
    check sees the "not", suppresses "hurts", and the turn reads as having
    no emotion at all - which is how a genuinely sad turn came back empty.

    English negation scopes forward and locally, so only a negator that
    appears *before* the term and within a few words of it counts - and the
    scan stops at a pronoun, because a pronoun starts a new predicate.
    That is what separates the two cases a pure word-distance window cannot:

        "didn't really feel great"   -> negated  (no pronoun in between)
        "not getting it hurts more"  -> not      ("it" starts a new clause)
    """
    preceding = re.findall(r"[a-z']+", clause[:position].lower())

    for token in reversed(preceding[-_NEGATION_WINDOW:]):
        if token in _SCOPE_BREAKERS:
            return False
        if token in _NEGATORS:
            return True
    return False


def analyze_text_emotion(text: str) -> Dict[str, float]:
    """Estimate an emotion distribution for one utterance.

    Returns a normalised distribution, or ``{}`` when there is no signal.
    Terms inside a negated clause are skipped rather than inverted - "I'm
    not happy" should not read as happiness, and guessing the opposite
    label would be worse than abstaining.
    """
    if not text or not text.strip():
        return {}

    lowered = text.lower()
    scores: Dict[str, float] = {label: 0.0 for label in _LEXICON}

    for clause in _CLAUSE_SPLIT.split(lowered):
        clause = clause.strip()
        if not clause:
            continue
        for label, terms in _LEXICON.items():
            for term, weight in terms.items():
                position = clause.find(term)
                if position < 0:
                    continue
                if _negated_at(clause, position):
                    continue
                scores[label] += weight

    if sum(scores.values()) < _MIN_EVIDENCE:
        return {}

    distribution = normalize({k: v for k, v in scores.items() if v > 0})
    # Keep the report readable: drop negligible tails.
    trimmed = {k: v for k, v in distribution.items() if v >= 0.05}
    return normalize(trimmed) if trimmed else distribution


def dominant_emotion(distribution: Dict[str, float]) -> str:
    """Label of the highest-scoring emotion, or "unknown" for no signal."""
    if not distribution:
        return "unknown"
    return max(distribution.items(), key=lambda kv: kv[1])[0]


def emotional_journey(feedback_history: Sequence) -> Dict[str, list]:
    """Per-speaker timeline of dominant emotions.

    Turns with no emotional signal are skipped entirely rather than being
    plotted as neutral.
    """
    journey: Dict[str, list] = {"coach": [], "coachee": []}
    for feedback in feedback_history:
        trend = getattr(feedback, "emotion_trend", None)
        if not trend:
            continue
        label, confidence = max(trend.items(), key=lambda kv: kv[1])
        bucket = journey.get(feedback.speaker)
        if bucket is None:
            continue
        bucket.append({
            "timestamp": feedback.timestamp,
            "emotion": label,
            "confidence": confidence,
        })
    return journey
