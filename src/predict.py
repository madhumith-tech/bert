"""Inference module and CLI for BERT Named Entity Recognition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.config import (
    DEFAULT_MAX_LENGTH,
    FINETUNED_MODEL_DIR,
    PRETRAINED_NER_MODEL,
)


class NERPredictor:
    """Extract character-indexed named entities from raw text using BERT."""

    def __init__(
        self,
        model_name_or_path: str | Path = FINETUNED_MODEL_DIR,
        max_length: int = DEFAULT_MAX_LENGTH,
    ) -> None:
        model_ref = str(model_name_or_path)
        if isinstance(model_name_or_path, Path) and not model_name_or_path.exists():
            model_ref = PRETRAINED_NER_MODEL

        self.model_ref = model_ref
        self.max_length = max_length
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_ref)
        self.model = AutoModelForTokenClassification.from_pretrained(model_ref).to(
            self.device
        )
        self.model.eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}

    @torch.no_grad()
    def predict(self, text: str) -> dict[str, Any]:
        """Extract named entities with character offsets and confidence scores."""
        if not text or not text.strip():
            return {"text": text, "entities": [], "tokens": []}

        encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        offsets = encoding.pop("offset_mapping")[0].tolist()
        word_ids = encoding.word_ids(batch_index=0)

        inputs = {k: v.to(self.device) for k, v in encoding.items()}
        logits = self.model(**inputs).logits[0]
        probs = F.softmax(logits, dim=-1).cpu()
        pred_ids = logits.argmax(dim=-1).cpu().tolist()

        # Aggregate subword tokens into word-level predictions with exact char spans
        words: list[dict[str, Any]] = []
        current_word_id: int | None = None

        for idx, word_id in enumerate(word_ids):
            char_start, char_end = offsets[idx]
            if word_id is None or (char_start == 0 and char_end == 0):
                continue

            if word_id != current_word_id:
                pred_id = int(pred_ids[idx])
                label = self.id2label.get(pred_id, "O")
                score = float(probs[idx, pred_id].item())
                words.append(
                    {
                        "word_id": word_id,
                        "start": char_start,
                        "end": char_end,
                        "tag": label,
                        "score": score,
                    }
                )
                current_word_id = word_id
            else:
                # Extend character span to include trailing subwords
                words[-1]["end"] = max(words[-1]["end"], char_end)

        for w in words:
            w["token"] = text[w["start"] : w["end"]]

        entities = self._merge_bio_words(text, words)
        return {
            "text": text,
            "model": self.model_ref,
            "entities": entities,
            "tokens": [
                {"token": w["token"], "tag": w["tag"], "score": round(w["score"], 4)}
                for w in words
            ],
        }

    @staticmethod
    def _merge_bio_words(text: str, words: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge word-level BIO predictions into character-span entity dictionaries."""
        entities: list[dict[str, Any]] = []
        curr: dict[str, Any] | None = None

        def flush() -> None:
            nonlocal curr
            if curr is not None:
                avg_score = sum(curr["scores"]) / len(curr["scores"])
                entities.append(
                    {
                        "text": text[curr["start"] : curr["end"]],
                        "entity_type": curr["entity_type"],
                        "start": curr["start"],
                        "end": curr["end"],
                        "score": round(avg_score, 4),
                    }
                )
                curr = None

        for w in words:
            tag = w["tag"]
            if tag == "O":
                flush()
            elif tag.startswith("B-"):
                flush()
                curr = {
                    "entity_type": tag[2:],
                    "start": w["start"],
                    "end": w["end"],
                    "scores": [w["score"]],
                }
            elif tag.startswith("I-"):
                etype = tag[2:]
                if curr is not None and curr["entity_type"] == etype:
                    curr["end"] = w["end"]
                    curr["scores"].append(w["score"])
                else:
                    flush()
                    curr = {
                        "entity_type": etype,
                        "start": w["start"],
                        "end": w["end"],
                        "scores": [w["score"]],
                    }

        flush()
        return entities


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BERT NER inference on text.")
    parser.add_argument(
        "--text",
        type=str,
        default="Sundar Pichai announced Gemini at Google headquarters in Mountain View.",
        help="Input text to extract entities from.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(FINETUNED_MODEL_DIR),
        help="Model path or HuggingFace model ID (e.g., dslim/bert-base-NER).",
    )
    parser.add_argument("--json", action="store_true", help="Print output as JSON.")
    args = parser.parse_args()

    model_arg: str | Path = Path(args.model) if Path(args.model).exists() else args.model
    predictor = NERPredictor(model_name_or_path=model_arg)
    result = predictor.predict(args.text)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(f"Model: {result['model']}")
        print(f"Text : {result['text']}\n")
        if not result["entities"]:
            print("No named entities detected.")
        else:
            print(f"{'Entity':<30} {'Type':<8} {'Span':<12} {'Confidence':<10}")
            print("-" * 64)
            for ent in result["entities"]:
                span = f"[{ent['start']}:{ent['end']}]"
                print(
                    f"{ent['text']:<30} {ent['entity_type']:<8} {span:<12} {ent['score']:.4f}"
                )


if __name__ == "__main__":
    main()
