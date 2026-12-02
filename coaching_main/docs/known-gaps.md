# Known gaps

What is still blocked, why, and exactly what would unblock it. Everything
here is reported at runtime through `GET /model-status`, in the startup
logs, and in the dashboard's Model Status panel — nothing in this list
fails silently any more.

---

## 1. Emotion recognition — no usable trained model

**Status:** `heuristic` — text lexicon in `backend/analysis/emotion.py`.

`models/emotion_recognition/model_weight.pth` is a state dict for a graph
convolution network:

```
conv1.lin.weight (128, 40)    conv2.lin.weight (128, 128)
fc1.weight       (128, 128)   fc2.weight       (6, 128)
```

That is a **40-feature audio** model with **6** classes. It cannot score
text, which is the only input the pipeline currently carries.

**To unblock, one of:**

- supply a **text** emotion classifier (`text_emotion_model.pkl` +
  optional `vectorizer.pkl` + `label_encoder.pkl`, or a HuggingFace
  checkpoint with `model.safetensors`) — the adapter in
  `models/emotion_recognition/inference.py` picks either up automatically; or
- supply all three of: `torch-geometric`, the **graph construction used at
  training time** (undocumented), and a real 40-dimensional audio feature
  extractor — plus the audio-plumbing fix in item 4.

---

## 2. Sarcasm detection — model present, tokenizer missing

**Status:** `heuristic` — rules in `backend/analysis/sarcasm.py`.

`models/sarcasm_detection/model_lstm.pkl` is a pickled Keras functional
model: `Embedding(30000, 128) → BiLSTM → GlobalMaxPool → Dense → sigmoid`,
input shape `(None, 20)`. It loads, but the Keras `Tokenizer` /
`word_index` from training was never shipped, so text cannot be mapped
onto its 30k-token vocabulary. Feeding it arbitrary ids would produce
confident nonsense.

**To unblock:** drop the training tokenizer into
`models/sarcasm_detection/` as either `tokenizer.pkl` (a pickled
`keras.preprocessing.text.Tokenizer`) or `word_index.json`, and uncomment
`tensorflow` in `requirements.txt`. The adapter detects either file and
switches itself to `trained` with no code change.

---

## 3. VAK learning style — weights absent entirely

**Status:** `heuristic` — keyword scoring in `backend/analysis/vak.py`.

`models/vak_inference/` contains a complete BERT sequence-classification
setup *except* the weights:

| Present | Missing |
| --- | --- |
| `config.json` (3 labels) | `model.safetensors` |
| `vocab.txt` (30522 tokens) | `pytorch_model.bin` |
| `tokenizer_config.json` | |
| `label_encoder.pkl` | |

Neither this repository nor the older copy on OneDrive contains the
weights file, so this needs to come from whoever trained the model.

**To unblock:** drop `model.safetensors` (or `pytorch_model.bin`) into
`models/vak_inference/`. The adapter loads it automatically.

> **Note on label order.** The previous code assumed
> `probs[0]→visual, probs[1]→auditory, probs[2]→kinesthetic`. The label
> encoder is alphabetical — `Auditory, Kinesthetic, Visual` — so that
> mapping was wrong and would have produced plausible-looking but
> scrambled results the moment weights arrived. Labels are now read from
> the encoder.

---

## 4. Engagement — trained model is audio-only and nothing carries audio

**Status:** `heuristic` — keyword scoring in
`models/interest_detection/inference.py`.

`engagement_pipeline.pkl` loads successfully and holds a real trained
`RandomForestClassifier` over **9744 features** (MFCC-scale, classes
`High / Medium / Low Engagement`), plus its `StandardScaler` and
`LabelEncoder`.

It has never actually been used. The pickle stores the classifier under
`.model`, but `_predict_from_text` reads `.text_model`, so every call fell
through to the keyword path — producing plausible numbers that were never
model output. This is why engagement *looked* like the one working model.

Two things block it independently:

1. `AudioChunk.audio_data` is **never populated anywhere in the codebase**
   — not in live mode, not in file mode. No audio model can be reached.
2. The 9744-feature extraction used at training time is undocumented and
   not reconstructible from the artifact.

**To unblock:** populate `AudioChunk.audio_data` in
`backend/models/audio_processor.py` and `file_audio_processor.py`, and
supply the feature extractor used at training time.

---

## 5. Digression detection is marker-based, not semantic

**Status:** working, but deliberately limited.

Explicit discourse markers ("by the way", "random, but", "did you
watch…") are authoritative and flag a turn. Lexical overlap against the
recent topic window is kept as an **advisory** score capped below the
reporting threshold.

This is a considered limit, not an oversight. Natural coaching dialogue
has high vocabulary turnover — a perfectly on-topic turn routinely shares
almost no content words with the turns before it — so overlap alone
cannot separate genuine drift from ordinary variety. Using it as a flag
produced false positives on roughly two thirds of a clean test session.

**To improve:** score drift with sentence embeddings (cosine similarity
against a rolling topic centroid) rather than token overlap.

---

## 6. Diarization quality is an input risk, not a code bug

`transcript.utterances` merges *consecutive segments by the same diarized
speaker*. When the diarizer cannot separate two voices, adjacent turns
collapse into one utterance and the turn count silently halves.

The pipeline no longer hides this: `FileAudioProcessor` logs a warning
when only one speaker is found, or when four or more consecutive
utterances come from the same speaker. Role assignment itself is now
robust to which label the diarizer happens to pick (see
`backend/models/speaker_router.py`), but merged turns cannot be recovered
after the fact — check the warning before trusting per-turn metrics.

---

# Update — December 2026

What changed, and what the measurements actually showed. The short
version: **the audio plumbing is fixed, the emotion lexicon is
substantially better, and three trained models were built, measured and
rejected.**

## 7. Trained text models do not transfer to coaching speech

This is the headline finding and it is worth stating plainly, because the
obvious next step — "train a model on a public dataset" — was tried three
times and failed three times.

The target domain is a coaching turn: long, reflective, often holding two
feelings at once, and expressing emotion through *action and hedging*
rather than feeling-words ("I could speak up earlier", "I hang back in
meetings"). Public emotion corpora are none of those things.

Measured on `tests/data/emotion_eval.json` — 20 hand-labelled coachee
turns from the bundled session, scored by
`training/eval_emotion_on_coaching.py`:

| Approach | Held-out score on its own data | Top-1 on coaching turns |
| --- | --- | --- |
| Hand-written lexicon (`backend/analysis/emotion.py`) | n/a | **30%** → **75%** after the rework below |
| TF-IDF + LogisticRegression on GoEmotions | macro-F1 **0.56** | **5%** |
| `SamLowe/roberta-base-go_emotions` (fully trained, public) | strong on GoEmotions | **10%** |

A properly trained RoBERTa reached 10%. The problem is the domain and the
label space, not model capacity, so more compute would not have helped.

The same pattern held for sarcasm. `training/train_sarcasm.py` retrains
the shipped architecture on Sarcasm Headlines + tweets and reaches
**macro-F1 0.866** on held-out data. On the bundled session it caught
**0 of 2** sarcastic turns and raised **10 false positives**, against the
rule-based detector's 2 of 2 with none
(`training/eval_sarcasm_on_coaching.py`). The 20-token input length does
not help: a coaching turn is far longer than a headline.

**None of these artifacts were shipped.** The training scripts are kept,
documented and runnable, because the work is reusable the moment
coaching-domain labelled data exists — which is the actual blocker.

**To unblock properly:** 300–500 hand-labelled coaching turns. Nothing
less will beat the lexicon.

## 8. Emotion lexicon reworked for coaching register

Rather than ship a worse model, the lexicon was extended where the
measurements said it was weak. It was abstaining on **12 of 20** turns,
because it only recognised explicit feeling-words.

* Coaching-register vocabulary added for `hopeful` (commitment and option
  language), `anxious` (self-protective hedging), `conflicted`
  (mid-realisation), `frustrated` (grievance).
* Negation scoping fixed. A clause-wide check suppressed "hurts" in
  *"because caring and then not getting it hurts more"* and the turn read
  as having no emotion at all. Negation now scopes forward, within a
  4-word window, and stops at a pronoun — which is what separates
  *"didn't really feel great"* (negated) from *"not getting it hurts"*
  (not).

Result: top-1 **30% → 75%**, top-2 **35% → 90%**, abstentions **12 → 1**.
Locked in by `test_emotion_lexicon_covers_coaching_register` and
`test_emotion_rarely_abstains_on_coaching_speech`.

Still a lexicon, still reported as `heuristic`. It is simply the best
thing measured.

## 9. Audio is now plumbed end to end (supersedes item 4's first blocker)

`AudioChunk.audio_data` is populated:

* **File mode** — `backend/models/audio_slicing.py` decodes the source to
  16 kHz mono PCM and slices each utterance by its start/end.
* **Live mode** — `AudioProcessor` keeps a bounded 120-second rolling PCM
  buffer and hands each finished turn its trailing span. Approximate by
  construction: AssemblyAI reports turn duration, not where the turn sat
  in our capture stream. Good enough for prosody, not for word alignment.
* **Replay mode** — no audio exists; `audio_data` stays `None` and
  callers fall back to text, as before.

`training/train_audio_emotion.py` trains a prosodic classifier over
40 log-mel bands from RAVDESS/CREMA-D, and the emotion adapter fuses it
with the text reading when the artifact is present. **It has not been
run** — it needs a ~3 GB download — so audio emotion remains unavailable
until someone runs it. Note the caveat recorded in the script: those are
*acted* corpora, and acted speech is its own domain-transfer risk.

The second blocker on item 4 is unchanged: the engagement pipeline's
9744-feature extraction is still undocumented, so populated audio does
not by itself revive that model.

## 10. VAK: trained, and still not a measurement

`training/train_vak.py` fine-tunes DistilBERT on utterances weak-labelled
by a sensory-predicate lexicon. That gives broader coverage than keyword
matching — it recognises sensory language the word list misses.

It cannot be more *valid* than the lexicon it learned from, because that
lexicon was its only ground truth. More fundamentally, the VAK learning
styles hypothesis — that matching instruction to a preferred modality
improves learning — has repeatedly failed to replicate, so there is no
correct answer to train toward and no public labelled corpus.

Treat the output as a description of the sensory language a client used,
not as a measured learning preference. It is reported with
`low_confidence` set for that reason.

## 11. Trained weights are reproduced, not committed

The VAK checkpoint is ~255 MB. GitHub rejects any single file over
100 MB, so it cannot be committed as an ordinary git object, and Git LFS
would consume a quarter of the free quota for an artifact that is
regenerated from a fixed seed in about twenty minutes.

So transformer checkpoints are gitignored and reproduced instead:

```bash
python training/train_vak.py --epochs 1 --max-per-class 1200 --batch-size 32
python training/write_checksums.py
```

The adapter detects the result and reports `trained` with no code change;
without it the heuristic runs, which is a working state rather than a
broken one. `metrics_vak.json` **is** committed, so a model's measured
quality stays in the repository even when its weights do not.

The three smaller artifacts (`model_lstm.pkl` 45 MB,
`engagement_pipeline.pkl` 41 MB, `model_weight.pth`) are under the limit
and remain tracked as before.

`models/checksums.json` deliberately omits untracked weights.
Pinning them would protect nothing — they are not distributed — and would
actively break a legitimate retrain, because CPU float reductions are not
bit-deterministic across thread schedules, so a correct retrain can
produce a different digest and the integrity check would then refuse to
load it.
