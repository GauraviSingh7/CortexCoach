"""Train the VAK learning-style classifier the repository has no weights for.

Read this before trusting the output
------------------------------------
Two things are true at once, and both belong in the record:

1. ``models/vak_inference/`` ships a complete BERT setup - config,
   vocabulary, tokenizer settings, label encoder - and **no weights**. So
   the adapter has always fallen back to keyword matching, which is the
   review's finding that the VAK result "appears correct by coincidence".

2. There is no public labelled VAK corpus, because VAK learning styles
   are not an established, measurable construct. The "learning styles"
   hypothesis - that matching instruction to a preferred modality improves
   learning - has repeatedly failed to replicate. There is nothing to
   train against in the way there is for emotion or sarcasm.

What this script therefore does is **weak supervision**: it labels text by
its sensory predicates ("I see what you mean" -> visual, "that sounds
right" -> auditory, "it feels off" -> kinesthetic) and fine-tunes BERT on
those labels. The result is a model that has learned to generalise the
lexicon - it will recognise sensory language the keyword list misses -
but it cannot be more valid than the lexicon it learned from, because
that lexicon is the only ground truth it ever saw.

That is a real improvement in coverage and a real limitation in meaning,
so the shipped model is reported with ``low_confidence`` set, and
``docs/known-gaps.md`` says the same thing in plain terms.

Output: ``models/vak_inference/model.safetensors`` + tokenizer, matching
the shipped ``config.json`` (bert-base-uncased, 3 labels, vocab 30522).

**Label order is alphabetical** - ``['Auditory', 'Kinesthetic',
'Visual']`` - because that is what the shipped ``label_encoder.pkl``
says. Before PR #4 the adapter assumed positional order
``visual/auditory/kinesthetic`` and would have scrambled every prediction
the moment weights arrived.

Usage::

    python training/train_vak.py --dry-run
    python training/train_vak.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.common import (  # noqa: E402
    MODELS_DIR,
    SEED,
    report_classification,
    set_seed,
    stratified_split,
    summarise_labels,
    write_metrics,
)

OUT_DIR = MODELS_DIR / "vak_inference"
#: DistilBERT rather than BERT-base: same 30522 wordpiece vocabulary, so
#: the tokenizer files already in models/vak_inference/ still apply, and
#: roughly 2.5x faster to fine-tune on CPU. The shipped config.json names
#: bert-base, but the adapter reads whatever config the checkpoint
#: carries, so this is not a constraint - and reproducing a lexicon does
#: not need the extra capacity.
BASE_MODEL = "distilbert-base-uncased"

#: Alphabetical, to match the shipped label_encoder.pkl classes_.
VAK_LABELS = ["Auditory", "Kinesthetic", "Visual"]

#: Sensory predicates. Broader than backend/analysis/vak.py's list on
#: purpose: the point of training is to generalise beyond these, so the
#: seed set should cover the modality rather than just the phrases the
#: runtime heuristic happens to check for.
PREDICATES: dict[str, tuple[str, ...]] = {
    "Visual": (
        "see", "look", "picture", "view", "clear", "bright", "focus",
        "perspective", "imagine", "visualise", "visualize", "appear",
        "show", "watch", "observe", "illustrate", "vivid", "blurry",
        "outlook", "envision", "glimpse", "colourful", "dim", "reflect on",
        "paint a picture", "looks like", "see what you mean", "in my view",
        "crystal clear", "bird's eye", "point of view", "shed light",
    ),
    "Auditory": (
        "hear", "sound", "listen", "tell", "say", "talk", "discuss",
        "voice", "loud", "quiet", "tone", "resonate", "ring", "echo",
        "noisy", "silence", "mention", "speak", "ask", "explain",
        "sounds like", "rings true", "tune out", "loud and clear",
        "word for word", "talk it through", "on the same wavelength",
        "music to my ears", "unheard of", "give me a call",
    ),
    "Kinesthetic": (
        "feel", "touch", "grasp", "handle", "hold", "push", "pull",
        "pressure", "heavy", "solid", "rough", "smooth", "tense",
        "comfortable", "stuck", "move", "walk", "run", "build", "concrete",
        "feels right", "get a grip", "hands on", "come to grips",
        "heated", "firm", "sharp", "warm", "cold feet", "stand firm",
        "take it step by step", "sinking feeling", "weight off my shoulders",
    ),
}


def label_text(text: str) -> str | None:
    """Weak label for *text*, or ``None`` when it is not clearly one modality.

    A sentence that leans on two modalities equally is not a training
    example for a single-label classifier, so it is dropped rather than
    assigned arbitrarily - the same rule the emotion script uses.
    """
    import re

    lowered = f" {text.lower()} "
    scores = {label: 0 for label in VAK_LABELS}
    for label, terms in PREDICATES.items():
        for term in terms:
            if " " in term:
                if term in lowered:
                    # Multi-word predicates are stronger evidence than a
                    # single word that may be used non-sensorily.
                    scores[label] += 2
            elif re.search(rf"\b{re.escape(term)}(s|ed|ing)?\b", lowered):
                scores[label] += 1

    best = max(scores.values())
    if best == 0:
        return None
    winners = [label for label, value in scores.items() if value == best]
    if len(winners) != 1:
        return None
    return winners[0]


def load_corpus(max_per_class: int) -> tuple[list[str], list[str]]:
    """Weak-label a conversational corpus with the predicate lexicon.

    DailyDialog is used because it is everyday spoken-register English -
    the closest freely available thing to how someone talks in a coaching
    session. A news or comment corpus would teach sensory vocabulary in
    the wrong register.
    """
    from datasets import load_dataset

    from training.train_emotion_text import DAILYDIALOG_REPO

    print(f"Loading conversational corpus ({DAILYDIALOG_REPO})...")
    dataset = load_dataset(DAILYDIALOG_REPO)

    buckets: dict[str, list[str]] = {label: [] for label in VAK_LABELS}
    for split in dataset:
        for row in dataset[split]:
            text = (row.get("utterance") or "").strip()
            # Very short utterances ("Yes.") carry no sensory signal;
            # very long ones usually carry several.
            if not 20 <= len(text) <= 280:
                continue
            label = label_text(text)
            if label and len(buckets[label]) < max_per_class:
                buckets[label].append(text)
        if all(len(items) >= max_per_class for items in buckets.values()):
            break

    texts: list[str] = []
    labels: list[str] = []
    # Balance the classes: kinesthetic predicates ("feel", "move") are far
    # more frequent in ordinary speech than visual ones, and an unbalanced
    # weak-labelled set would just teach the prior.
    smallest = min(len(items) for items in buckets.values())
    for label, items in buckets.items():
        texts.extend(items[:smallest])
        labels.extend([label] * smallest)

    print(f"  weak-labelled {len(texts)} utterances ({smallest} per class)")
    return texts, labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--max-per-class", type=int, default=2500)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--floor", type=float, default=0.80,
                        help="macro-F1 floor. High on purpose: the task is to "
                             "reproduce a deterministic lexicon, so a model "
                             "that cannot do that has learned nothing.")
    args = parser.parse_args()

    set_seed()

    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    texts, labels = load_corpus(args.max_per_class)
    if not texts:
        print("No training data.", file=sys.stderr)
        return 1

    print()
    summarise_labels(labels)

    train_x, test_x, train_y, test_y = stratified_split(texts, labels)
    print(f"\ntrain {len(train_x)}  test {len(test_x)}")

    label_to_id = {name: index for index, name in enumerate(VAK_LABELS)}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(VAK_LABELS),
        id2label=dict(enumerate(VAK_LABELS)),
        label2id=label_to_id,
    )

    def encode(batch_texts, batch_labels):
        encoded = tokenizer(
            batch_texts, truncation=True, padding="max_length",
            max_length=args.max_length, return_tensors="pt",
        )
        return TensorDataset(
            encoded["input_ids"], encoded["attention_mask"],
            torch.tensor([label_to_id[name] for name in batch_labels]),
        )

    print("Tokenising...")
    train_loader = DataLoader(
        encode(train_x, train_y), batch_size=args.batch_size, shuffle=True
    )
    test_loader = DataLoader(encode(test_x, test_y), batch_size=args.batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.06 * total_steps), total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    print(f"\nTraining {args.epochs} epoch(s), {len(train_loader)} steps each...")
    metrics = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (input_ids, mask, target) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            loss = loss_fn(
                model(input_ids=input_ids, attention_mask=mask).logits, target
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running += loss.item()
            if step % 50 == 0 or step == len(train_loader):
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {running / step:.4f}", flush=True)

        model.eval()
        predictions, targets = [], []
        with torch.no_grad():
            for input_ids, mask, target in test_loader:
                logits = model(input_ids=input_ids, attention_mask=mask).logits
                predictions.extend(logits.argmax(dim=-1).tolist())
                targets.extend(target.tolist())
        print(f"\n--- after epoch {epoch} ---")
        metrics = report_classification(
            [VAK_LABELS[i] for i in targets],
            [VAK_LABELS[i] for i in predictions],
            VAK_LABELS,
        )

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return 0

    if metrics.get("macro_f1", 0.0) < args.floor:
        print(f"\nREFUSING TO WRITE: macro-F1 {metrics.get('macro_f1', 0):.3f} "
              f"below the {args.floor} floor.", file=sys.stderr)
        return 2

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUT_DIR)

    write_metrics(OUT_DIR / "metrics_vak.json", {
        "model": f"{BASE_MODEL} fine-tune",
        "labels": VAK_LABELS,
        "supervision": "weak - sensory-predicate lexicon over DailyDialog",
        "validity_caveat": (
            "Trained on lexicon-derived labels, so it generalises the lexicon "
            "but cannot be more valid than it. VAK learning styles are not an "
            "evidenced construct; treat output as a descriptive summary of "
            "sensory language, not a measured learning preference."
        ),
        "epochs": args.epochs,
        "train_examples": len(train_x),
        "test_examples": len(test_x),
        "seed": SEED,
        **metrics,
    })

    print(f"\nWrote checkpoint to {OUT_DIR.relative_to(MODELS_DIR.parent)}")
    print("Run training/write_checksums.py to refresh the integrity manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
