# Where this project stands, and what to pick up next

Short handover note. Full per-model detail lives in
`coaching_main/docs/known-gaps.md` — read that before touching the models.

## What this is

Real-time coaching-session analyser. A FastAPI backend transcribes a
conversation, scores each turn (GROW phase, engagement, emotion, sarcasm,
digression, VAK learning style), streams the results over a WebSocket, and
builds a report when the session stops. A Streamlit dashboard consumes it.
There is also a newer React app in `coaching_main/frontend-web/`.

Everything described here is on `main` — the refactor and model-integration
work was merged in PR #4. Clone and work from `main`.

## Run it in five minutes, no API keys needed

```bash
cd coaching_main
pip install -r requirements.txt

# terminal 1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# terminal 2
streamlit run frontend/streamlit_app.py --server.port 8501
```

Open http://localhost:8501 and click **🔁 Replay sample session**. That
feeds a bundled 40-turn transcript (`tests/data/sample_session.json`)
through the real analysis pipeline — same code path as a live session,
no AssemblyAI or Gemini credentials required. It runs ~18s, then says
playback is complete; press **⏹️ Stop Session** to generate the report.

Live and file modes do need keys. Copy `coaching_main/.env.example` to
`.env` and fill in `ASSEMBLYAI_API_KEY` (required for those modes) and
`GEMINI_API_KEY` (optional — it only rewrites prose; the numbers are
computed locally either way).

Tests: `python -m pytest tests` from `coaching_main` (49 pass).
Linting: `ruff check .` — both run in CI (`.github/workflows/ci.yml`).

## State of play

A reviewer filed 14 findings. **All 14 are now addressed**, though not all
by writing a model — three were addressed by measuring a model and
deciding not to ship it. `docs/known-gaps.md` has the detail; the summary:

| Finding | Where it stands |
| --- | --- |
| 1 Emotion always neutral | Fixed, then improved: 30% → **75%** top-1 on hand-labelled coaching turns |
| 2 Trained models not used | Three trained, all measured worse than the heuristics on this domain. Not shipped, scripts kept |
| 3 Sarcasm misses | Fixed; rule-based catches both, zero false positives |
| 4 Speaker split wrong | Correct on clean labels; merged diarization now flagged `low_confidence` instead of reported as fact |
| 5/6 GROW percentages and phases | Fixed; sums to 100%, all four phases |
| 7 Listening 0.0 | Fixed; 0.7 frequency |
| 8 Model status misleading | Fixed; three-valued state with a blocking reason |
| 9 VAK by coincidence | Trained (weak supervision), shipped `low_confidence` — see known-gaps 10 |
| 10 Digression conservative | Fixed |
| 11 Theme false positives | Fixed |
| 12 Turns dropped | Fixed: stop drains the queue, turns dedupe on `turn_order`, failed analysis no longer half-commits |
| 13 Audio not analysed | Plumbing **done** (file + live); the audio model is written but unrun (~3 GB download) |
| 14 Gemini missing metrics | Fixed; themes, engagement detail and the questioning/listening breakdowns now reach the prompt |

Two things the review did not catch, both since fixed:

* **Gemini was dead.** `gemini-2.5-flash` was hardcoded and reached its
  shutdown date on 1 December 2026; the SDK (`google-generativeai`) was
  deprecated in November 2025. Now on `google-genai` with the model id in
  configuration.
* **The backend was unauthenticated with an RCE path** — the upload route
  wrote the client's filename verbatim, and model pickles load at startup.
  Closed, along with CORS `*`, an arbitrary-file-read via `transcript_path`,
  and an unchecked WebSocket. See the Security section of the README.

## The one thing worth knowing before you retrain anything

**Public text datasets do not transfer to coaching speech.** This was
tested three times, not assumed:

| | own held-out score | top-1 on coaching turns |
| --- | --- | --- |
| lexicon | n/a | **75%** |
| TF-IDF on GoEmotions | macro-F1 0.56 | 5% |
| public RoBERTa GoEmotions | strong | 10% |

Sarcasm went the same way: macro-F1 0.866 on headlines, 0 of 2 caught and
10 false positives on the real session.

So every training script is gated by a domain eval
(`training/eval_emotion_on_coaching.py`,
`training/eval_sarcasm_on_coaching.py`) that compares against the
heuristic it would replace, and refuses to recommend shipping if it
loses. Run those before trusting any new artifact. The real unblocker is
300–500 hand-labelled coaching turns; nothing less will beat the lexicon.

## Suggested order of work

1. **Hand-label coaching turns.** The single highest-value thing left.
   `tests/data/emotion_eval.json` is a 20-row start; 300–500 would make
   fine-tuning viable and would immediately pay off for emotion and sarcasm.
2. **Run the audio training** if vocal cues matter:
   `python training/train_audio_emotion.py --data-dir <ravdess-or-crema>`.
   The plumbing is done, so the artifact is all that is missing. Note those
   are acted corpora — check the domain gap before trusting it.
3. **The engagement feature extractor** is still undocumented. Populated
   audio alone does not revive `engagement_pipeline.pkl`.
4. **Digression via embeddings.** Still marker-based and deliberately so.
   Lowest priority, clearly scoped.
5. **Git LFS for the model pickles** — `model_lstm.pkl` (47 MB) and
   `engagement_pipeline.pkl` (43 MB) are committed as ordinary blobs. They
   belong in LFS, but adding the pattern to `.gitattributes` does **not**
   convert files already in history: it just makes the next checkout write
   a pointer stub over the real file, which is exactly what happened when
   this was tried. Doing it properly needs `git lfs migrate`, a history
   rewrite that has to be coordinated with everyone holding a clone, so it
   is left as a deliberate decision rather than a quiet one.

## Things worth knowing before you change anything

- **Replay mode is the test harness.** Any pipeline change should be
  checked by replaying the sample session and diffing the report — it is
  deterministic and exercises the full path.
- **Metrics are computed locally and are authoritative.** Gemini only
  rewrites `key_insights`, `recommendations` and `transcript_summary`;
  `_merge_narrative` in `backend/core/orchestrator.py` deliberately keeps
  it away from the numbers. Keep it that way.
- **Diarization merges consecutive same-speaker segments**, which can
  silently halve the turn count on real audio. The processor logs a
  warning when it sees this — check for it before trusting per-turn
  metrics from an audio session.
- Streamlit reruns the whole script on every interaction. `streamlit_app.py`
  calls `main()` unconditionally, not behind an `if __name__ == "__main__"`
  guard, for that reason.
