"""Generate visualizations for entity distribution, training, evaluation, and error analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATA_DIR, ENTITY_COLORS, ENTITY_TYPES, LABEL_LIST, OUTPUT_DIR, PLOTS_DIR
from src.data_utils import compute_dataset_stats, load_dataset_splits

sns.set_theme(style="whitegrid", context="notebook")


def plot_entity_distribution(
    splits: dict[str, list[dict[str, Any]]] | None = None,
    plots_dir: Path = PLOTS_DIR,
) -> Path:
    """Plot entity counts across splits and domain breakdown."""
    if splits is None:
        splits = load_dataset_splits(DATA_DIR)
    stats = compute_dataset_stats(splits)
    plots_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    domain_rows = []
    for split_name in ["train", "val", "test"]:
        s = stats["splits"][split_name]
        for etype in ENTITY_TYPES:
            rows.append(
                {
                    "Split": split_name.capitalize(),
                    "Entity Type": etype,
                    "Count": s["entity_counts"][etype],
                }
            )
        for dom, cnt in sorted(s["domain_counts"].items()):
            domain_rows.append(
                {"Split": split_name.capitalize(), "Domain": dom.capitalize(), "Sentences": cnt}
            )

    df_ent = pd.DataFrame(rows)
    df_dom = pd.DataFrame(domain_rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Panel 1: Entity type distribution across splits
    sns.barplot(
        data=df_ent,
        x="Entity Type",
        y="Count",
        hue="Split",
        palette=["#3B82F6", "#10B981", "#F59E0B"],
        ax=axes[0],
    )
    axes[0].set_title("Entity Distribution Across Dataset Splits", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Entity Span Count")
    axes[0].set_xlabel("Entity Type")
    for container in axes[0].containers:
        axes[0].bar_label(container, fontsize=9, padding=2)

    # Panel 2: Domain sentence distribution
    sns.barplot(
        data=df_dom,
        x="Domain",
        y="Sentences",
        hue="Split",
        palette=["#3B82F6", "#10B981", "#F59E0B"],
        ax=axes[1],
    )
    axes[1].set_title("Sentence Distribution by Domain & Split", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("Number of Sentences")
    axes[1].set_xlabel("Domain")
    for container in axes[1].containers:
        axes[1].bar_label(container, fontsize=9, padding=2)

    overall = stats["overall"]
    fig.suptitle(
        f"Custom NER Corpus Overview — {overall['num_sentences']} Sentences | "
        f"{overall['num_tokens']} Tokens | {overall['num_entities']} Entity Spans",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = plots_dir / "entity_distribution.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_training_curves(
    output_dir: Path = OUTPUT_DIR, plots_dir: Path = PLOTS_DIR
) -> Path | None:
    """Plot training/validation loss and validation Precision/Recall/F1 across epochs."""
    hist_path = output_dir / "training_history.json"
    if not hist_path.exists():
        return None

    with hist_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    history = data.get("history", [])
    if not history:
        return None

    df = pd.DataFrame(history)
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(df["epoch"], df["train_loss"], marker="o", label="Train Loss", linewidth=2)
    axes[0].plot(df["epoch"], df["val_loss"], marker="s", label="Val Loss", linewidth=2)
    axes[0].set_title("Training vs Validation Loss", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].set_xticks(df["epoch"])
    axes[0].legend()

    axes[1].plot(df["epoch"], df["val_precision"], marker="o", label="Val Precision", linewidth=2)
    axes[1].plot(df["epoch"], df["val_recall"], marker="^", label="Val Recall", linewidth=2)
    axes[1].plot(df["epoch"], df["val_f1"], marker="s", label="Val F1", linewidth=2.5)
    axes[1].set_title("Validation Entity-Level Metrics (seqeval)", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xticks(df["epoch"])
    axes[1].legend()

    fig.suptitle(
        f"Fine-Tuning Progress ({data.get('base_model', 'BERT')}) — Best Val F1: {data.get('best_val_f1', 0):.4f}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = plots_dir / "training_curves.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(
    output_dir: Path = OUTPUT_DIR, plots_dir: Path = PLOTS_DIR
) -> Path | None:
    """Plot F1 comparison per entity type and per domain across evaluated models."""
    comp_path = output_dir / "metrics_comparison.json"
    if not comp_path.exists():
        return None

    with comp_path.open("r", encoding="utf-8") as f:
        comp = json.load(f)

    models = comp.get("models", {})
    if not models:
        return None

    plots_dir.mkdir(parents=True, exist_ok=True)
    name_map = {
        "pretrained_bert_ner": "Pre-trained BERT (dslim/bert-base-NER)",
        "finetuned_bert": "Fine-tuned BERT (Custom Dataset)",
    }

    ent_rows = []
    dom_rows = []
    for key, m in models.items():
        label = name_map.get(key, key)
        ent_rows.append({"Model": label, "Category": "Overall", "F1": m["overall"]["f1"]})
        for etype in ENTITY_TYPES:
            ent_rows.append(
                {
                    "Model": label,
                    "Category": etype,
                    "F1": m["per_entity"][etype]["f1"],
                }
            )
        for dom, dstats in m.get("domain_metrics", {}).items():
            dom_rows.append(
                {"Model": label, "Domain": dom.capitalize(), "F1": dstats["f1"]}
            )

    df_ent = pd.DataFrame(ent_rows)
    df_dom = pd.DataFrame(dom_rows)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    palette = ["#64748B", "#2563EB"]

    sns.barplot(data=df_ent, x="Category", y="F1", hue="Model", palette=palette, ax=axes[0])
    axes[0].set_title("Entity-Level F1 by Entity Type", fontsize=13, fontweight="bold")
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("F1 Score")
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)

    sns.barplot(data=df_dom, x="Domain", y="F1", hue="Model", palette=palette, ax=axes[1])
    axes[1].set_title("Entity-Level F1 by Domain Slice", fontsize=13, fontweight="bold")
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("F1 Score")
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.2f", fontsize=8.5, padding=2)

    fig.suptitle(
        f"Pre-trained vs Fine-tuned BERT Performance ({comp.get('split', 'test').upper()} Split)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = plots_dir / "model_comparison.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_confusion_matrix(
    output_dir: Path = OUTPUT_DIR,
    plots_dir: Path = PLOTS_DIR,
    model_key: str = "finetuned_bert",
) -> Path | None:
    """Plot row-normalized token-level BIO confusion matrix heatmap."""
    cm_path = output_dir / f"confusion_matrix_{model_key}.json"
    if not cm_path.exists():
        cm_path = output_dir / "confusion_matrix_pretrained_bert_ner.json"
        model_key = "pretrained_bert_ner"
    if not cm_path.exists():
        return None

    with cm_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    labels = data["labels"]
    matrix = np.array(data["matrix"], dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    norm_matrix = np.divide(matrix, np.maximum(row_sums, 1.0))

    plots_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 8))
    sns.heatmap(
        norm_matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"label": "Row-Normalized Proportion"},
        ax=ax,
    )
    ax.set_title(
        f"Token-Level BIO Confusion Matrix ({model_key})",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted BIO Tag")
    ax.set_ylabel("Gold BIO Tag")
    plt.tight_layout()
    out_path = plots_dir / "confusion_matrix.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_error_analysis(
    output_dir: Path = OUTPUT_DIR, plots_dir: Path = PLOTS_DIR
) -> Path | None:
    """Plot error category comparison and per-entity-type error breakdown."""
    available: dict[str, dict[str, Any]] = {}
    for key in ["pretrained_bert_ner", "finetuned_bert"]:
        p = output_dir / f"error_analysis_{key}.json"
        if p.exists():
            with p.open("r", encoding="utf-8") as f:
                available[key] = json.load(f)

    if not available:
        return None

    plots_dir.mkdir(parents=True, exist_ok=True)
    name_map = {
        "pretrained_bert_ner": "Pre-trained BERT",
        "finetuned_bert": "Fine-tuned BERT",
    }

    cat_rows = []
    for key, err in available.items():
        for cat, cnt in err["category_counts"].items():
            cat_rows.append({"Model": name_map.get(key, key), "Error Category": cat, "Count": cnt})
    df_cat = pd.DataFrame(cat_rows)

    primary_key = "finetuned_bert" if "finetuned_bert" in available else "pretrained_bert_ner"
    primary_err = available[primary_key]
    categories = ["Type Confusion", "Boundary Error", "False Negative", "False Positive"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    sns.barplot(
        data=df_cat,
        x="Error Category",
        y="Count",
        hue="Model",
        palette=["#64748B", "#EF4444"],
        ax=axes[0],
    )
    axes[0].set_title("Error Counts by Category", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("Number of Entity Errors")
    axes[0].tick_params(axis="x", rotation=15)
    for container in axes[0].containers:
        axes[0].bar_label(container, fontsize=9, padding=2)

    # Panel 2: Stacked bar by entity type for primary model
    bottom = np.zeros(len(ENTITY_TYPES))
    cat_colors = ["#F59E0B", "#8B5CF6", "#EF4444", "#3B82F6"]
    for cat, color in zip(categories, cat_colors):
        vals = np.array(
            [primary_err["error_by_entity_type"].get(et, {}).get(cat, 0) for et in ENTITY_TYPES]
        )
        axes[1].bar(ENTITY_TYPES, vals, bottom=bottom, label=cat, color=color)
        bottom += vals

    axes[1].set_title(
        f"Errors by Entity Type ({name_map.get(primary_key, primary_key)})",
        fontsize=13,
        fontweight="bold",
    )
    axes[1].set_ylabel("Error Count")
    axes[1].set_xlabel("Entity Type")
    axes[1].legend(title="Error Category")

    fig.suptitle("Named Entity Recognition Error Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = plots_dir / "error_analysis.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_plots(
    data_dir: Path = DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    plots_dir: Path = PLOTS_DIR,
) -> list[Path]:
    """Generate all project visualizations and return saved file paths."""
    splits = load_dataset_splits(data_dir)
    generated: list[Path] = []
    for p in [
        plot_entity_distribution(splits=splits, plots_dir=plots_dir),
        plot_training_curves(output_dir=output_dir, plots_dir=plots_dir),
        plot_model_comparison(output_dir=output_dir, plots_dir=plots_dir),
        plot_confusion_matrix(output_dir=output_dir, plots_dir=plots_dir),
        plot_error_analysis(output_dir=output_dir, plots_dir=plots_dir),
    ]:
        if p is not None:
            generated.append(p)
            print(f"Generated plot: {p}")
    return generated


if __name__ == "__main__":
    generate_all_plots()
