"""Dataset loading, BIO schema validation, subword alignment, and statistics."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.config import DATA_DIR, ENTITY_TYPES, LABEL2ID, LABEL_LIST


@dataclass(frozen=True)
class EntitySpan:
    """Represents an extracted named entity span in token coordinates."""

    text: str
    entity_type: str
    start: int  # inclusive token index
    end: int    # exclusive token index


def validate_bio_sequence(tokens: list[str], ner_tags: list[str]) -> list[str]:
    """Validate token/tag alignment and BIO transition rules.

    Returns a list of error strings (empty if valid).
    """
    errors: list[str] = []
    if not tokens:
        errors.append("Empty token sequence.")
        return errors
    if len(tokens) != len(ner_tags):
        errors.append(
            f"Length mismatch: {len(tokens)} tokens vs {len(ner_tags)} tags."
        )
        return errors

    prev_type: str | None = None
    for idx, (tok, tag) in enumerate(zip(tokens, ner_tags)):
        if not isinstance(tok, str) or not tok.strip():
            errors.append(f"Empty or non-string token at index {idx}.")
        if tag not in LABEL2ID:
            errors.append(f"Unknown label '{tag}' at index {idx}.")
            prev_type = None
            continue

        if tag == "O":
            prev_type = None
        elif tag.startswith("B-"):
            prev_type = tag[2:]
        elif tag.startswith("I-"):
            curr_type = tag[2:]
            if prev_type != curr_type:
                errors.append(
                    f"Invalid BIO transition at index {idx}: '{tag}' after '{ner_tags[idx - 1] if idx > 0 else 'START'}'."
                )
            prev_type = curr_type

    return errors


def extract_entities(tokens: list[str], ner_tags: list[str]) -> list[EntitySpan]:
    """Extract contiguous EntitySpan objects from a BIO-tagged token sequence."""
    entities: list[EntitySpan] = []
    curr_type: str | None = None
    start_idx = 0

    for idx, tag in enumerate(ner_tags):
        if tag == "O":
            if curr_type is not None:
                entities.append(
                    EntitySpan(
                        text=" ".join(tokens[start_idx:idx]),
                        entity_type=curr_type,
                        start=start_idx,
                        end=idx,
                    )
                )
                curr_type = None
        elif tag.startswith("B-"):
            if curr_type is not None:
                entities.append(
                    EntitySpan(
                        text=" ".join(tokens[start_idx:idx]),
                        entity_type=curr_type,
                        start=start_idx,
                        end=idx,
                    )
                )
            curr_type = tag[2:]
            start_idx = idx
        elif tag.startswith("I-"):
            tag_type = tag[2:]
            if curr_type != tag_type:
                if curr_type is not None:
                    entities.append(
                        EntitySpan(
                            text=" ".join(tokens[start_idx:idx]),
                            entity_type=curr_type,
                            start=start_idx,
                            end=idx,
                        )
                    )
                curr_type = tag_type
                start_idx = idx

    if curr_type is not None:
        entities.append(
            EntitySpan(
                text=" ".join(tokens[start_idx:len(tokens)]),
                entity_type=curr_type,
                start=start_idx,
                end=len(tokens),
            )
        )

    return entities


def load_split(path: Path) -> list[dict[str, Any]]:
    """Load and validate a JSON split file."""
    with path.open("r", encoding="utf-8") as f:
        records = json.load(f)

    for idx, rec in enumerate(records):
        errs = validate_bio_sequence(rec["tokens"], rec["ner_tags"])
        if errs:
            raise ValueError(
                f"Invalid record {rec.get('id', idx)} in {path.name}: {'; '.join(errs)}"
            )
    return records


def load_dataset_splits(data_dir: Path = DATA_DIR) -> dict[str, list[dict[str, Any]]]:
    """Load train, validation, and test splits from disk."""
    return {
        "train": load_split(data_dir / "train.json"),
        "val": load_split(data_dir / "val.json"),
        "test": load_split(data_dir / "test.json"),
    }


def compute_dataset_stats(
    splits: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute entity, token, sentence length, and domain statistics across splits."""
    summary: dict[str, Any] = {"splits": {}, "overall": {}}
    total_entity_counts: Counter[str] = Counter()
    total_tag_counts: Counter[str] = Counter()
    total_sentences = 0
    total_tokens = 0

    for split_name, records in splits.items():
        ent_counts: Counter[str] = Counter()
        tag_counts: Counter[str] = Counter()
        domain_counts: Counter[str] = Counter()
        sent_lengths: list[int] = []
        multiword_count = 0
        total_split_entities = 0
        entities_per_sentence: list[int] = []

        for rec in records:
            tokens = rec["tokens"]
            tags = rec["ner_tags"]
            sent_lengths.append(len(tokens))
            tag_counts.update(tags)
            domain_counts[rec.get("domain", "general")] += 1

            spans = extract_entities(tokens, tags)
            entities_per_sentence.append(len(spans))
            for sp in spans:
                ent_counts[sp.entity_type] += 1
                total_split_entities += 1
                if (sp.end - sp.start) > 1:
                    multiword_count += 1

        split_tokens = sum(sent_lengths)
        summary["splits"][split_name] = {
            "num_sentences": len(records),
            "num_tokens": split_tokens,
            "avg_sentence_length": round(split_tokens / max(len(records), 1), 2),
            "min_sentence_length": min(sent_lengths) if sent_lengths else 0,
            "max_sentence_length": max(sent_lengths) if sent_lengths else 0,
            "num_entities": total_split_entities,
            "avg_entities_per_sentence": round(
                total_split_entities / max(len(records), 1), 2
            ),
            "multiword_entity_ratio": round(
                multiword_count / max(total_split_entities, 1), 4
            ),
            "entity_counts": {etype: ent_counts[etype] for etype in ENTITY_TYPES},
            "tag_counts": {lbl: tag_counts[lbl] for lbl in LABEL_LIST},
            "domain_counts": dict(domain_counts),
        }

        total_sentences += len(records)
        total_tokens += split_tokens
        total_entity_counts.update(ent_counts)
        total_tag_counts.update(tag_counts)

    summary["overall"] = {
        "num_sentences": total_sentences,
        "num_tokens": total_tokens,
        "num_entities": sum(total_entity_counts.values()),
        "entity_counts": {etype: total_entity_counts[etype] for etype in ENTITY_TYPES},
    }
    return summary


def tokenize_and_align_labels(
    tokenizer: Any,
    tokens: list[str],
    ner_tags: list[str] | None = None,
    max_length: int = 96,
    label2id: dict[str, int] = LABEL2ID,
) -> dict[str, Any]:
    """Tokenize word-level tokens and align BIO labels to the first subword only."""
    encoding = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        return_attention_mask=True,
    )
    word_ids = encoding.word_ids()

    result: dict[str, Any] = {
        "input_ids": encoding["input_ids"],
        "attention_mask": encoding["attention_mask"],
        "word_ids": word_ids,
    }

    if ner_tags is not None:
        aligned_labels: list[int] = []
        prev_word_idx: int | None = None
        for word_idx in word_ids:
            if word_idx is None:
                aligned_labels.append(-100)
            elif word_idx != prev_word_idx:
                aligned_labels.append(label2id[ner_tags[word_idx]])
            else:
                aligned_labels.append(-100)
            prev_word_idx = word_idx
        result["labels"] = aligned_labels

    return result


def decode_word_predictions(
    word_ids: list[int | None],
    pred_label_ids: list[int],
    id2label: dict[int, str],
    num_words: int,
) -> list[str]:
    """Map subword-level predicted label IDs back to word-level BIO tags."""
    word_preds = ["O"] * num_words
    seen_words: set[int] = set()

    for word_idx, pred_id in zip(word_ids, pred_label_ids):
        if word_idx is None or word_idx >= num_words:
            continue
        if word_idx not in seen_words:
            label = id2label[int(pred_id)]
            word_preds[word_idx] = label if label in LABEL2ID else "O"
            seen_words.add(word_idx)

    return word_preds


class NERTokenDataset(Dataset):
    """PyTorch Dataset storing tokenized and label-aligned NER examples."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int = 96,
        label2id: dict[str, int] = LABEL2ID,
    ) -> None:
        self.records = records
        self.features = [
            tokenize_and_align_labels(
                tokenizer=tokenizer,
                tokens=rec["tokens"],
                ner_tags=rec["ner_tags"],
                max_length=max_length,
                label2id=label2id,
            )
            for rec in records
        ]

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        feat = self.features[idx]
        return {
            "input_ids": feat["input_ids"],
            "attention_mask": feat["attention_mask"],
            "labels": feat["labels"],
        }


def collate_ner_batch(
    batch: list[dict[str, Any]], pad_token_id: int = 0
) -> dict[str, torch.Tensor]:
    """Dynamically pad input_ids, attention_mask, and labels (-100) for a batch."""
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids, attention_mask, labels = [], [], []

    for item in batch:
        pad_len = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
        attention_mask.append(item["attention_mask"] + [0] * pad_len)
        labels.append(item["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
