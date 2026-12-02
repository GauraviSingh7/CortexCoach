"""Fine-tune DistilBERT for coaching-turn emotion, on CPU.

Why not the linear model
------------------------
``train_emotion_text.py`` trains TF-IDF + logistic regression on
GoEmotions. It reaches macro-F1 0.56 on held-out GoEmotions and then
scores **5%** top-1 on real coaching turns - against **30%** for the
hand-written lexicon it was meant to replace
(``training/eval_emotion_on_coaching.py``). Bag-of-words learns Reddit
vocabulary, and a coaching turn is long, reflective and frequently holds
two feelings at once ("Kind of heavy. But also weirdly a relief").

A pretrained transformer carries sentence-level semantics into the task
instead of learning them from the training distribution, which is exactly
what the domain gap needs. Whether that is enough is decided by the same
coaching eval, not by the held-out GoEmotions score.

Cost: roughly 30-50 minutes on 8 CPU cores for 2 epochs. No GPU needed.

Output goes to ``models/emotion_recognition/`` as a standard HuggingFace
checkpoint (``model.safetensors`` + config + tokenizer), which the adapter
loads through its transformer branch.

Usage::

    python training/train_emotion_transformer.py
    python training/train_emotion_transformer.py --epochs 3 --max-rows 15000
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
from training.train_emotion_text import (  # noqa: E402
    COACHING_EMOTIONS,
    load_goemotions,
)

OUT_DIR = MODELS_DIR / "emotion_recognition"
BASE_MODEL = "distilbert-base-uncased"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=96,
                        help="coaching turns are longer than Reddit comments")
    parser.add_argument("--max-rows", type=int, default=0,
                        help="cap the training set (0 = all); useful for a quick pass")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--dry-run", action="store_true",
                        help="train and report, write nothing")
    args = parser.parse_args()

    set_seed()

    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    texts, labels = load_goemotions()
    print()
    summarise_labels(labels)

    train_x, test_x, train_y, test_y = stratified_split(texts, labels)
    if args.max_rows and len(train_x) > args.max_rows:
        train_x, train_y = train_x[: args.max_rows], train_y[: args.max_rows]
        print(f"capped training set at {args.max_rows} rows")
    print(f"\ntrain {len(train_x)}  test {len(test_x)}")

    # Fixed, alphabetical label order. The adapter reads id2label from the
    # saved config, so this ordering is what the report will show; it must
    # not depend on what order the data happened to arrive in.
    label_to_id = {name: index for index, name in enumerate(COACHING_EMOTIONS)}

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=len(COACHING_EMOTIONS),
        id2label={index: name for name, index in label_to_id.items()},
        label2id=label_to_id,
    )

    def encode(batch_texts, batch_labels):
        encoded = tokenizer(
            batch_texts, truncation=True, padding="max_length",
            max_length=args.max_length, return_tensors="pt",
        )
        return TensorDataset(
            encoded["input_ids"],
            encoded["attention_mask"],
            torch.tensor([label_to_id[name] for name in batch_labels]),
        )

    print("Tokenising...")
    train_loader = DataLoader(
        encode(train_x, train_y), batch_size=args.batch_size, shuffle=True
    )
    test_loader = DataLoader(encode(test_x, test_y), batch_size=args.batch_size)

    # Class weights: "relieved" is 0.3% of GoEmotions after mapping, and an
    # unweighted model simply never predicts it.
    counts = np.bincount(
        [label_to_id[name] for name in train_y], minlength=len(COACHING_EMOTIONS)
    )
    weights = torch.tensor(
        (counts.sum() / np.maximum(counts, 1)) ** 0.5, dtype=torch.float
    )
    weights = weights / weights.mean()
    print("class weights:", {n: round(float(weights[i]), 2)
                             for n, i in label_to_id.items()})

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.06 * total_steps), total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    print(f"\nTraining {args.epochs} epoch(s), {len(train_loader)} steps each...")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for step, (input_ids, mask, target) in enumerate(train_loader, start=1):
            optimizer.zero_grad()
            logits = model(input_ids=input_ids, attention_mask=mask).logits
            loss = loss_fn(logits, target)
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
            [COACHING_EMOTIONS[i] for i in targets],
            [COACHING_EMOTIONS[i] for i in predictions],
            COACHING_EMOTIONS,
        )

    if args.dry_run:
        print("\n--dry-run: nothing written.")
        return 0

    # No macro-F1 floor here on purpose. The held-out GoEmotions score is
    # not the thing that decides whether this model ships - the linear
    # model proved that by clearing 0.45 and then being six times worse
    # than the lexicon on real coaching speech. Write the checkpoint, then
    # run training/eval_emotion_on_coaching.py and let that decide.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT_DIR, safe_serialization=True)
    tokenizer.save_pretrained(OUT_DIR)

    write_metrics(OUT_DIR / "metrics_text_emotion.json", {
        "model": f"{BASE_MODEL} fine-tune",
        "labels": COACHING_EMOTIONS,
        "sources": ["go_emotions"],
        "epochs": args.epochs,
        "max_length": args.max_length,
        "train_examples": len(train_x),
        "test_examples": len(test_x),
        "seed": SEED,
        **metrics,
    })

    print(f"\nWrote checkpoint to {OUT_DIR.relative_to(MODELS_DIR.parent)}")
    print("Now run: python training/eval_emotion_on_coaching.py")
    print("Ship it only if it beats the lexicon there.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
