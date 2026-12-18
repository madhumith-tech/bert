"""End-to-end pipeline for BERT Named Entity Recognition: dataset, training, evaluation, error analysis, and plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.build_dataset import generate_and_save_dataset
from src.config import (
    DATA_DIR,
    DEFAULT_BASE_MODEL,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_LENGTH,
    FINETUNED_MODEL_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
    PRETRAINED_NER_MODEL,
)
from src.data_utils import compute_dataset_stats
from src.evaluate import compare_models
from src.train import train_ner_model
from src.visualize import generate_all_plots


def run_all(
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    lr: float = DEFAULT_LEARNING_RATE,
    max_length: int = DEFAULT_MAX_LENGTH,
    skip_train: bool = False,
) -> None:
    """Execute the full NER workflow end to end."""
    print("=" * 72)
    print("1. Generating and Validating Custom NER Dataset")
    print("=" * 72)
    splits = generate_and_save_dataset(DATA_DIR)
    stats = compute_dataset_stats(splits)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "dataset_stats.json").open("w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(
        f"Dataset ready: {stats['overall']['num_sentences']} sentences, "
        f"{stats['overall']['num_entities']} entities ({stats['overall']['entity_counts']})"
    )

    if not skip_train:
        print("\n" + "=" * 72)
        print(f"2. Fine-Tuning {base_model} on Custom Dataset")
        print("=" * 72)
        train_ner_model(
            model_name=base_model,
            data_dir=DATA_DIR,
            save_dir=FINETUNED_MODEL_DIR,
            output_dir=OUTPUT_DIR,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            max_length=max_length,
        )

    print("\n" + "=" * 72)
    print("3. Evaluating Pre-trained vs Fine-tuned BERT & Running Error Analysis")
    print("=" * 72)
    comparison = compare_models(
        data_dir=DATA_DIR,
        finetuned_dir=FINETUNED_MODEL_DIR,
        pretrained_name=PRETRAINED_NER_MODEL,
        output_dir=OUTPUT_DIR,
        split_name="test",
    )

    print("\n" + "=" * 72)
    print("4. Generating Visualizations")
    print("=" * 72)
    plots = generate_all_plots(
        data_dir=DATA_DIR, output_dir=OUTPUT_DIR, plots_dir=PLOTS_DIR
    )

    print("\n" + "=" * 72)
    print("Pipeline Complete Summary")
    print("=" * 72)
    for m_key, m_res in comparison["models"].items():
        ov = m_res["overall"]
        print(
            f"- {m_key}: P={ov['precision']:.4f}, R={ov['recall']:.4f}, "
            f"F1={ov['f1']:.4f} | total_errors={m_res['total_errors']} "
            f"({m_res['error_counts']})"
        )
    print(f"Saved {len(plots)} plots to {PLOTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full BERT NER pipeline.")
    parser.add_argument("--base_model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--max_length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--skip_train", action="store_true")
    args = parser.parse_args()

    run_all(
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_length=args.max_length,
        skip_train=args.skip_train,
    )
