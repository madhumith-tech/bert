"""Fine-tune a BERT model for Token Classification (Named Entity Recognition)."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from seqeval.metrics import f1_score, precision_score, recall_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.config import (
    DATA_DIR,
    DEFAULT_BASE_MODEL,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_WARMUP_RATIO,
    DEFAULT_WEIGHT_DECAY,
    FINETUNED_MODEL_DIR,
    ID2LABEL,
    LABEL2ID,
    LABEL_LIST,
    OUTPUT_DIR,
    RANDOM_SEED,
)
from src.data_utils import (
    NERTokenDataset,
    collate_ner_batch,
    decode_word_predictions,
    load_dataset_splits,
    tokenize_and_align_labels,
)


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_records(
    model: AutoModelForTokenClassification,
    tokenizer: Any,
    records: list[dict[str, Any]],
    device: torch.device,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> tuple[list[list[str]], list[list[str]], float]:
    """Run batched inference on word-tokenized records and compute average loss."""
    model.eval()
    all_true: list[list[str]] = []
    all_pred: list[list[str]] = []
    total_loss = 0.0
    num_batches = 0

    model_id2label = {int(k): v for k, v in model.config.id2label.items()}
    model_label2id = {v: int(k) for k, v in model_id2label.items()}

    for start in range(0, len(records), batch_size):
        batch_recs = records[start : start + batch_size]
        encoded = [
            tokenize_and_align_labels(
                tokenizer=tokenizer,
                tokens=rec["tokens"],
                ner_tags=rec["ner_tags"],
                max_length=max_length,
                label2id=model_label2id,
            )
            for rec in batch_recs
        ]
        padded = collate_ner_batch(
            encoded, pad_token_id=tokenizer.pad_token_id or 0
        )
        input_ids = padded["input_ids"].to(device)
        attention_mask = padded["attention_mask"].to(device)
        labels = padded["labels"].to(device)

        outputs = model(
            input_ids=input_ids, attention_mask=attention_mask, labels=labels
        )
        total_loss += float(outputs.loss.item())
        num_batches += 1

        pred_ids = outputs.logits.argmax(dim=-1).cpu().tolist()
        for rec, feat, p_ids in zip(batch_recs, encoded, pred_ids):
            word_preds = decode_word_predictions(
                word_ids=feat["word_ids"],
                pred_label_ids=p_ids,
                id2label=model_id2label,
                num_words=len(rec["tokens"]),
            )
            all_true.append(rec["ner_tags"])
            all_pred.append(word_preds)

    avg_loss = total_loss / max(num_batches, 1)
    return all_true, all_pred, avg_loss


def train_ner_model(
    model_name: str = DEFAULT_BASE_MODEL,
    data_dir: Path = DATA_DIR,
    save_dir: Path = FINETUNED_MODEL_DIR,
    output_dir: Path = OUTPUT_DIR,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    max_length: int = DEFAULT_MAX_LENGTH,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Fine-tune BERT on the custom NER dataset and save the best checkpoint."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {model_name} on device={device} for {epochs} epochs...")

    splits = load_dataset_splits(data_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).to(device)

    train_dataset = NERTokenDataset(
        splits["train"], tokenizer=tokenizer, max_length=max_length
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_ner_batch(
            b, pad_token_id=tokenizer.pad_token_id or 0
        ),
    )

    no_decay = {"bias", "LayerNorm.weight"}
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if not any(nd in n for nd in no_decay)
            ],
            "weight_decay": DEFAULT_WEIGHT_DECAY,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * DEFAULT_WARMUP_RATIO)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    save_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        train_loss = running_loss / max(len(train_loader), 1)
        val_true, val_pred, val_loss = predict_records(
            model=model,
            tokenizer=tokenizer,
            records=splits["val"],
            device=device,
            max_length=max_length,
            batch_size=batch_size,
        )
        val_precision = float(precision_score(val_true, val_pred))
        val_recall = float(recall_score(val_true, val_pred))
        val_f1 = float(f1_score(val_true, val_pred))

        epoch_stats = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_precision": round(val_precision, 4),
            "val_recall": round(val_recall, 4),
            "val_f1": round(val_f1, 4),
        }
        history.append(epoch_stats)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_P={val_precision:.4f} | val_R={val_recall:.4f} | val_F1={val_f1:.4f}"
        )

        improved = (val_f1 > best_val_f1) or (
            abs(val_f1 - best_val_f1) < 1e-6 and val_loss < best_val_loss
        )
        if improved:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    elapsed = round(time.time() - start_time, 2)
    result = {
        "base_model": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "max_length": max_length,
        "best_val_f1": round(best_val_f1, 4),
        "best_val_loss": round(best_val_loss, 4),
        "training_seconds": elapsed,
        "history": history,
    }

    with (output_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"Saved best model to {save_dir} (val_F1={best_val_f1:.4f}, {elapsed}s)")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune BERT for NER.")
    parser.add_argument("--model_name", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--save_dir", type=Path, default=FINETUNED_MODEL_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_ner_model(
        model_name=args.model_name,
        save_dir=args.save_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
    )
