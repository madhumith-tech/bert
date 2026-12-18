"""Evaluate NER models, compute confusion matrices, and run structured error analysis."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.config import (
    DATA_DIR,
    DEFAULT_MAX_LENGTH,
    ENTITY_TYPES,
    FINETUNED_MODEL_DIR,
    LABEL_LIST,
    OUTPUT_DIR,
    PRETRAINED_NER_MODEL,
)
from src.data_utils import EntitySpan, extract_entities, load_dataset_splits
from src.train import predict_records


def _spans_overlap(a: EntitySpan, b: EntitySpan) -> bool:
    return max(a.start, b.start) < min(a.end, b.end)


def analyze_errors(
    records: list[dict[str, Any]],
    y_true: list[list[str]],
    y_pred: list[list[str]],
) -> dict[str, Any]:
    """Categorize entity-level errors into Type Confusion, Boundary, FN, and FP."""
    category_counts: Counter[str] = Counter()
    error_by_gold_type: dict[str, Counter[str]] = {
        etype: Counter() for etype in ENTITY_TYPES
    }
    type_confusion_pairs: Counter[str] = Counter()
    error_examples: list[dict[str, Any]] = []
    sentence_error_count = 0

    for rec, true_tags, pred_tags in zip(records, y_true, y_pred):
        tokens = rec["tokens"]
        sentence_text = " ".join(tokens)
        gold_spans = extract_entities(tokens, true_tags)
        pred_spans = extract_entities(tokens, pred_tags)

        matched_gold: set[int] = set()
        matched_pred: set[int] = set()

        # 1. Exact matches
        for gi, g in enumerate(gold_spans):
            for pi, p in enumerate(pred_spans):
                if pi in matched_pred:
                    continue
                if g.start == p.start and g.end == p.end and g.entity_type == p.entity_type:
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    break

        sent_has_error = False

        # 2. Exact span but wrong entity type -> Type Confusion
        for gi, g in enumerate(gold_spans):
            if gi in matched_gold:
                continue
            for pi, p in enumerate(pred_spans):
                if pi in matched_pred:
                    continue
                if g.start == p.start and g.end == p.end and g.entity_type != p.entity_type:
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    sent_has_error = True
                    category_counts["Type Confusion"] += 1
                    error_by_gold_type[g.entity_type]["Type Confusion"] += 1
                    type_confusion_pairs[f"{g.entity_type} -> {p.entity_type}"] += 1
                    error_examples.append(
                        {
                            "id": rec["id"],
                            "domain": rec.get("domain", "general"),
                            "error_category": "Type Confusion",
                            "gold_text": g.text,
                            "gold_type": g.entity_type,
                            "pred_text": p.text,
                            "pred_type": p.entity_type,
                            "sentence": sentence_text,
                        }
                    )
                    break

        # 3. Partial span overlap -> Boundary Error
        for gi, g in enumerate(gold_spans):
            if gi in matched_gold:
                continue
            for pi, p in enumerate(pred_spans):
                if pi in matched_pred:
                    continue
                if _spans_overlap(g, p):
                    matched_gold.add(gi)
                    matched_pred.add(pi)
                    sent_has_error = True
                    category_counts["Boundary Error"] += 1
                    error_by_gold_type[g.entity_type]["Boundary Error"] += 1
                    error_examples.append(
                        {
                            "id": rec["id"],
                            "domain": rec.get("domain", "general"),
                            "error_category": "Boundary Error",
                            "gold_text": g.text,
                            "gold_type": g.entity_type,
                            "pred_text": p.text,
                            "pred_type": p.entity_type,
                            "sentence": sentence_text,
                        }
                    )
                    break

        # 4. Unmatched gold -> False Negative (Missed Entity)
        for gi, g in enumerate(gold_spans):
            if gi in matched_gold:
                continue
            sent_has_error = True
            category_counts["False Negative"] += 1
            error_by_gold_type[g.entity_type]["False Negative"] += 1
            error_examples.append(
                {
                    "id": rec["id"],
                    "domain": rec.get("domain", "general"),
                    "error_category": "False Negative",
                    "gold_text": g.text,
                    "gold_type": g.entity_type,
                    "pred_text": "-",
                    "pred_type": "O",
                    "sentence": sentence_text,
                }
            )

        # 5. Unmatched pred -> False Positive (Spurious Entity)
        for pi, p in enumerate(pred_spans):
            if pi in matched_pred:
                continue
            sent_has_error = True
            category_counts["False Positive"] += 1
            error_by_gold_type[p.entity_type]["False Positive"] += 1
            error_examples.append(
                {
                    "id": rec["id"],
                    "domain": rec.get("domain", "general"),
                    "error_category": "False Positive",
                    "gold_text": "-",
                    "gold_type": "O",
                    "pred_text": p.text,
                    "pred_type": p.entity_type,
                    "sentence": sentence_text,
                }
            )

        if sent_has_error:
            sentence_error_count += 1

    return {
        "total_sentences": len(records),
        "sentences_with_errors": sentence_error_count,
        "total_errors": sum(category_counts.values()),
        "category_counts": {
            "Type Confusion": category_counts["Type Confusion"],
            "Boundary Error": category_counts["Boundary Error"],
            "False Negative": category_counts["False Negative"],
            "False Positive": category_counts["False Positive"],
        },
        "error_by_entity_type": {
            etype: dict(counts) for etype, counts in error_by_gold_type.items()
        },
        "type_confusion_pairs": dict(type_confusion_pairs.most_common()),
        "examples": error_examples,
    }


def compute_domain_metrics(
    records: list[dict[str, Any]],
    y_true: list[list[str]],
    y_pred: list[list[str]],
) -> dict[str, dict[str, float]]:
    """Compute entity-level precision, recall, and F1 per domain slice."""
    grouped: dict[str, tuple[list[list[str]], list[list[str]]]] = {}
    for rec, t, p in zip(records, y_true, y_pred):
        dom = rec.get("domain", "general")
        if dom not in grouped:
            grouped[dom] = ([], [])
        grouped[dom][0].append(t)
        grouped[dom][1].append(p)

    results: dict[str, dict[str, float]] = {}
    for dom, (t_list, p_list) in sorted(grouped.items()):
        results[dom] = {
            "num_sentences": len(t_list),
            "precision": round(float(precision_score(t_list, p_list)), 4),
            "recall": round(float(recall_score(t_list, p_list)), 4),
            "f1": round(float(f1_score(t_list, p_list)), 4),
        }
    return results


def evaluate_model(
    model_name_or_path: str | Path,
    model_key: str,
    records: list[dict[str, Any]],
    output_dir: Path = OUTPUT_DIR,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> dict[str, Any]:
    """Evaluate a token classification model and save metrics + error reports."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_ref = str(model_name_or_path)
    print(f"Evaluating [{model_key}] ({model_ref}) on {len(records)} sentences...")

    tokenizer = AutoTokenizer.from_pretrained(model_ref)
    model = AutoModelForTokenClassification.from_pretrained(model_ref).to(device)

    y_true, y_pred, avg_loss = predict_records(
        model=model,
        tokenizer=tokenizer,
        records=records,
        device=device,
        max_length=max_length,
    )

    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    overall_p = float(precision_score(y_true, y_pred))
    overall_r = float(recall_score(y_true, y_pred))
    overall_f1 = float(f1_score(y_true, y_pred))

    flat_true = [tag for seq in y_true for tag in seq]
    flat_pred = [tag for seq in y_pred for tag in seq]
    cm = confusion_matrix(flat_true, flat_pred, labels=LABEL_LIST)

    error_summary = analyze_errors(records, y_true, y_pred)
    domain_metrics = compute_domain_metrics(records, y_true, y_pred)

    per_entity = {}
    for etype in ENTITY_TYPES:
        stats = report.get(etype, {"precision": 0.0, "recall": 0.0, "f1-score": 0.0, "support": 0})
        per_entity[etype] = {
            "precision": round(float(stats["precision"]), 4),
            "recall": round(float(stats["recall"]), 4),
            "f1": round(float(stats["f1-score"]), 4),
            "support": int(stats["support"]),
        }

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save confusion matrix as JSON/CSV-friendly list
    cm_path = output_dir / f"confusion_matrix_{model_key}.json"
    with cm_path.open("w", encoding="utf-8") as f:
        json.dump({"labels": LABEL_LIST, "matrix": cm.tolist()}, f, indent=2)

    # Save error analysis JSON
    err_json_path = output_dir / f"error_analysis_{model_key}.json"
    with err_json_path.open("w", encoding="utf-8") as f:
        json.dump(error_summary, f, indent=2, ensure_ascii=False)

    # Save error examples CSV
    err_csv_path = output_dir / f"error_examples_{model_key}.csv"
    with err_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "domain",
                "error_category",
                "gold_text",
                "gold_type",
                "pred_text",
                "pred_type",
                "sentence",
            ],
        )
        writer.writeheader()
        writer.writerows(error_summary["examples"])

    # Save sentence-level predictions for interactive inspection
    preds_path = output_dir / f"predictions_{model_key}.json"
    pred_records = [
        {
            "id": rec["id"],
            "domain": rec.get("domain", "general"),
            "tokens": rec["tokens"],
            "gold_tags": t,
            "pred_tags": p,
        }
        for rec, t, p in zip(records, y_true, y_pred)
    ]
    with preds_path.open("w", encoding="utf-8") as f:
        json.dump(pred_records, f, indent=2, ensure_ascii=False)

    summary = {
        "model_key": model_key,
        "model_ref": model_ref,
        "num_sentences": len(records),
        "avg_loss": round(avg_loss, 4),
        "overall": {
            "precision": round(overall_p, 4),
            "recall": round(overall_r, 4),
            "f1": round(overall_f1, 4),
        },
        "per_entity": per_entity,
        "domain_metrics": domain_metrics,
        "error_counts": error_summary["category_counts"],
        "total_errors": error_summary["total_errors"],
        "sentences_with_errors": error_summary["sentences_with_errors"],
    }
    print(
        f"  [{model_key}] P={overall_p:.4f} R={overall_r:.4f} F1={overall_f1:.4f} "
        f"| errors={error_summary['total_errors']}"
    )
    return summary


def compare_models(
    data_dir: Path = DATA_DIR,
    finetuned_dir: Path = FINETUNED_MODEL_DIR,
    pretrained_name: str = PRETRAINED_NER_MODEL,
    output_dir: Path = OUTPUT_DIR,
    split_name: str = "test",
) -> dict[str, Any]:
    """Evaluate both pre-trained BERT NER and fine-tuned BERT on the same split."""
    splits = load_dataset_splits(data_dir)
    eval_records = splits[split_name]

    results: dict[str, Any] = {
        "split": split_name,
        "models": {},
    }

    results["models"]["pretrained_bert_ner"] = evaluate_model(
        model_name_or_path=pretrained_name,
        model_key="pretrained_bert_ner",
        records=eval_records,
        output_dir=output_dir,
    )

    if finetuned_dir.exists():
        results["models"]["finetuned_bert"] = evaluate_model(
            model_name_or_path=finetuned_dir,
            model_key="finetuned_bert",
            records=eval_records,
            output_dir=output_dir,
        )

    out_path = output_dir / "metrics_comparison.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate BERT NER models.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    args = parser.parse_args()
    compare_models(split_name=args.split)
