"""
Regression tests for the issues raised in the AI Coach Observer review.

Each test names the finding it guards. Run with:

    python -m pytest tests/ -v
"""

from types import SimpleNamespace

import pytest

from backend.analysis import emotion, quality, themes
from backend.analysis.digression import DigressionAnalyzer
from backend.analysis.grow import (
    CANONICAL_PHASES,
    GROWClassifier,
    phase_coverage,
    phase_distribution,
)
from backend.analysis.sarcasm import SarcasmAnalyzer
from backend.analysis.text import has_term
from backend.analysis.vak import VAKAnalyzer
from backend.models.speaker_router import SpeakerRouter
from tests.fixtures import DIGRESSION_TURN, SARCASTIC_TURNS, TURNS, chunks, utterances

# -- word-boundary matching (root cause of several findings) ---------------

def test_substring_matches_do_not_fire():
    """"now" must not match inside "know", "do" not inside "don't"."""
    assert not has_term("I know the answer", "now")
    assert not has_term("I don't announce it", "do")
    assert not has_term("my team-lead role", "relationship")
    assert has_term("right now", "now")
    assert has_term("my team-lead role", "team lead")


# -- Finding 4: speaker identification --------------------------------------

@pytest.mark.parametrize("coach_label", ["A", "B"])
def test_speaker_split_is_correct_regardless_of_diarization_label(coach_label):
    """Was 33/7 when the coachee happened to be labelled "A"."""
    router = SpeakerRouter()
    router.assign_batch(utterances(coach_label))
    roles = [router.role_for(u.speaker, u.text) for u in utterances(coach_label)]
    assert roles.count("coach") == 20
    assert roles.count("coachee") == 20
    for (expected, _), actual in zip(TURNS, roles, strict=True):
        assert expected == actual


def test_pinned_coach_speaker_is_honoured():
    router = SpeakerRouter(coach_speaker_id="B")
    router.assign_batch(utterances("B"))
    assert router.role_for("B") == "coach"
    assert router.role_for("A") == "coachee"


def test_role_is_stable_for_a_speaker():
    """The same speaker id must never flip role between utterances."""
    router = SpeakerRouter()
    router.assign_batch(utterances("A"))
    first = router.role_for("A", "What would you like to focus on?")
    second = router.role_for("A", "I feel stuck and I don't know why.")
    assert first == second


# -- Findings 5 & 6: GROW phases -------------------------------------------

def _feedback_history():
    classifier = GROWClassifier()
    history = []
    for speaker, text in TURNS:
        result = classifier.classify(text, speaker)
        history.append(SimpleNamespace(
            grow_phase=SimpleNamespace(
                phase=result.phase, confidence=result.confidence
            ),
            speaker=speaker,
        ))
    return history


def test_grow_percentages_sum_to_100():
    """Was 220% total with a single row reading 120%."""
    rows = phase_distribution(_feedback_history())
    assert rows
    total = sum(row["percentage"] for row in rows)
    assert total == pytest.approx(100.0, abs=0.01)


def test_grow_distribution_never_emits_uncertain_as_a_phase():
    rows = phase_distribution(_feedback_history())
    assert all(row["phase"] in CANONICAL_PHASES for row in rows)


def test_all_four_grow_phases_are_detected():
    """Options and Way Forward were previously never reported."""
    coverage = phase_coverage(_feedback_history())
    assert coverage["phases_missing"] == []
    assert coverage["coverage_pct"] == pytest.approx(100.0)


def test_grow_progression_is_in_canonical_order():
    classifier = GROWClassifier()
    opened = [
        (index, classifier.classify(text, speaker).phase)
        for index, (speaker, text) in enumerate(TURNS, start=1)
    ]
    ordering = []
    for _, phase in opened:
        if not ordering or ordering[-1] != phase:
            ordering.append(phase)
    assert ordering == ["Goal", "Reality", "Options", "Way Forward"]


# -- Findings 1 & 13: emotion ----------------------------------------------

def test_emotion_is_not_always_neutral():
    """Every turn previously reported 100% neutral."""
    readings = [emotion.analyze_text_emotion(text) for _, text in TURNS]
    labels = {emotion.dominant_emotion(r) for r in readings if r}
    assert len(labels) >= 4
    assert "neutral" not in labels


def test_emotion_returns_empty_when_there_is_no_signal():
    """No signal must be {}, never a fabricated neutral."""
    assert emotion.analyze_text_emotion("The meeting is at three.") == {}
    assert emotion.analyze_text_emotion("") == {}


def test_emotion_respects_negation():
    assert "happy" not in emotion.analyze_text_emotion("I am not happy about it")


# -- Finding 3: sarcasm -----------------------------------------------------

def test_obvious_sarcasm_is_detected():
    """Both flagged lines previously scored below threshold."""
    analyzer = SarcasmAnalyzer()
    history = []
    detected = []
    for index, (speaker, text) in enumerate(TURNS, start=1):
        result = analyzer.analyze(text, speaker, history)
        history.append(SimpleNamespace(speaker=speaker, transcript=text))
        if result.is_sarcastic:
            detected.append(index)
    for turn in SARCASTIC_TURNS:
        assert turn in detected, f"missed sarcasm on turn {turn}"


def test_sarcasm_has_no_false_positives_on_this_session():
    analyzer = SarcasmAnalyzer()
    history = []
    detected = []
    for index, (speaker, text) in enumerate(TURNS, start=1):
        if analyzer.analyze(text, speaker, history).is_sarcastic:
            detected.append(index)
        history.append(SimpleNamespace(speaker=speaker, transcript=text))
    assert detected == list(SARCASTIC_TURNS)


def test_sarcasm_score_is_not_a_constant():
    """The old fallback returned a flat 0.30 for every utterance."""
    analyzer = SarcasmAnalyzer()
    scores = {analyzer.analyze(text, speaker).score for speaker, text in TURNS}
    assert len(scores) > 1


# -- Finding 7: listening ---------------------------------------------------

def test_listening_recognises_real_reflective_moves():
    """Scored 1/20 coach turns (0.04 average) before."""
    coach_turns = [c for c in chunks() if c.speaker == "coach"]
    result = quality.analyze_listening(coach_turns)
    assert result["listening_indicators"] >= 10
    assert result["frequency"] >= 0.5


def test_effectiveness_reflects_observed_listening():
    coach_turns = [c for c in chunks() if c.speaker == "coach"]
    scores = quality.effectiveness(
        quality.analyze_questions(coach_turns),
        quality.analyze_listening(coach_turns),
        0.6,
    )
    assert scores["listening"] > 0.5
    assert scores["overall"] > 0.5


# -- Finding 10: digression -------------------------------------------------

def test_explicit_digression_is_detected():
    analyzer = DigressionAnalyzer()
    history = []
    flagged = []
    for index, chunk in enumerate(chunks(), start=1):
        if analyzer.analyze(chunk.transcript, history).is_digression:
            flagged.append(index)
        history.append(chunk)
    assert flagged == [DIGRESSION_TURN]


def test_on_topic_turns_are_not_flagged():
    """Lexical overlap alone must never flag a turn."""
    analyzer = DigressionAnalyzer()
    history = list(chunks()[:10])
    result = analyzer.analyze(
        "I want to talk about the promotion and my manager again.", history
    )
    assert not result.is_digression


# -- Finding 11: themes -----------------------------------------------------

def test_relationships_is_not_a_false_positive():
    """"team-lead" and "my manager" are career signals, not relational ones."""
    coachee = [c for c in chunks() if c.speaker == "coachee"]
    assert "relationships" not in themes.extract_themes(coachee)
    assert "career" in themes.extract_themes(coachee)


# -- Finding 9: VAK ---------------------------------------------------------

def test_vak_reports_insufficient_data_rather_than_a_fake_split():
    result = VAKAnalyzer().analyze([])
    assert result.dominant == "Insufficient Data"
    assert result.confidence == 0.0
    assert result.to_dict()["visual"] == 0.0


def test_vak_scores_only_coachee_speech():
    coach_only = [c for c in chunks() if c.speaker == "coach"]
    assert VAKAnalyzer().analyze(coach_only).confidence == 0.0


# -- Finding 1 (follow-up): emotion coverage on coaching speech -------------
#
# The original fix stopped emotion from being a fabricated "neutral 100%".
# It did not make the lexicon good: on hand-labelled turns from the bundled
# session it got 30% top-1 and abstained on 12 of 20, because the vocabulary
# was written for explicit feeling-words and coaching clients express
# emotion through action and hedging instead.
#
# Three trained alternatives were measured against this same set and all
# lost badly - TF-IDF/GoEmotions 5%, a public RoBERTa GoEmotions checkpoint
# 10% - because GoEmotions is short Reddit comments and does not transfer.
# Extending the lexicon for coaching register was the thing that worked.
# These thresholds lock that in.

def _coaching_emotion_examples():
    import json
    from pathlib import Path

    payload = json.loads(
        (Path(__file__).parent / "data" / "emotion_eval.json").read_text(encoding="utf-8")
    )
    return [(TURNS[row["turn"] - 1][1], row["emotion"]) for row in payload["examples"]]


def test_emotion_lexicon_covers_coaching_register():
    """Set at the measured 70%/85%, less a margin for annotation debate."""
    examples = _coaching_emotion_examples()
    hits = top2 = 0
    for text, expected in examples:
        ranked = sorted(
            emotion.analyze_text_emotion(text).items(), key=lambda kv: -kv[1]
        )
        if ranked and ranked[0][0] == expected:
            hits += 1
        if expected in {label for label, _ in ranked[:2]}:
            top2 += 1

    assert hits / len(examples) >= 0.60, f"top-1 regressed to {hits}/{len(examples)}"
    assert top2 / len(examples) >= 0.75, f"top-2 regressed to {top2}/{len(examples)}"


def test_emotion_rarely_abstains_on_coaching_speech():
    """Abstaining is honest but useless; it used to happen 12 times in 20."""
    silent = [
        text for text, _ in _coaching_emotion_examples()
        if not emotion.analyze_text_emotion(text)
    ]
    assert len(silent) <= 3, f"abstained on {len(silent)} turns: {silent}"


def test_negation_does_not_reach_across_a_predicate():
    """'not getting it hurts more' is painful, not neutral.

    A clause-wide negation check suppressed 'hurts' here and the turn read
    as having no emotion at all.
    """
    distribution = emotion.analyze_text_emotion(
        "I've just been pretending I don't care, because caring and then not "
        "getting it hurts more."
    )
    assert distribution, "turn should carry emotion"
    assert "sad" in distribution


def test_negation_still_suppresses_the_term_it_governs():
    assert "happy" not in emotion.analyze_text_emotion("I am not happy about it")
    assert "great" not in emotion.analyze_text_emotion("I didn't really feel great")


# -- Finding 9: VAK is reported, but never as a measurement ------------------
#
# The review's point was that the VAK result "appears correct by
# coincidence" - it came from keyword matching, not the model. A trained
# model now exists, but it was fine-tuned on labels derived from that same
# keyword lexicon, and the learning-styles hypothesis it rests on has
# repeatedly failed to replicate. So neither path earns confidence, and the
# report has to say so rather than present three percentages as a finding.

def test_vak_is_always_reported_as_low_confidence():
    from backend.reporting.local_analyzer import LocalAnalyzer

    scores = [{"visual": 0.6, "auditory": 0.2, "kinesthetic": 0.2, "confidence": 0.8}]

    # "model" is what analysis_sources actually carries;
    # "trained" is the model-status vocabulary. Both must work.
    for source in ("heuristic", "trained", "model"):
        confidence = LocalAnalyzer._vak_confidence({"vak": source}, scores)
        assert confidence["low_confidence"] is True, source
        assert confidence["source"] == source
        assert confidence["scored_turns"] == 1
        assert confidence["reason"], "a reason must be given, not just a flag"
        assert "not an evidenced construct" in confidence["caveat"]
        if source in ("trained", "model"):
            assert "weak-labelled" in confidence["reason"], (
                f"{source!r} must not be given the heuristic explanation"
            )


def test_vak_confidence_counts_only_turns_that_actually_scored():
    from backend.reporting.local_analyzer import LocalAnalyzer

    scores = [
        {"visual": 0.6, "confidence": 0.8},
        {"visual": 0.0, "confidence": 0.0},   # no signal - must not count
        {"not": "a dict"},
    ]
    confidence = LocalAnalyzer._vak_confidence({"vak": "heuristic"}, scores)
    assert confidence["scored_turns"] == 1
