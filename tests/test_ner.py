"""Unit tests for BERT NER dataset processing, span extraction, and error analysis."""

from __future__ import annotations

from src.build_dataset import (
    TEST_ANNOTATED,
    TRAIN_ANNOTATED,
    VAL_ANNOTATED,
    build_split,
    parse_annotated_sentence,
)
from src.data_utils import (
    decode_word_predictions,
    extract_entities,
    validate_bio_sequence,
)
from src.evaluate import analyze_errors
from src.predict import NERPredictor


def test_parse_annotated_sentence_and_bio_tags() -> None:
    tokens, tags = parse_annotated_sentence(
        "[Sundar Pichai](PER) leads [Google](ORG) in [Mountain View](LOC)."
    )
    assert tokens == [
        "Sundar",
        "Pichai",
        "leads",
        "Google",
        "in",
        "Mountain",
        "View",
        ".",
    ]
    assert tags == [
        "B-PER",
        "I-PER",
        "O",
        "B-ORG",
        "O",
        "B-LOC",
        "I-LOC",
        "O",
    ]
    assert validate_bio_sequence(tokens, tags) == []


def test_validate_bio_sequence_catches_invalid_transitions() -> None:
    assert validate_bio_sequence(["Google"], ["I-ORG"]) != []
    assert validate_bio_sequence(["Google", "Paris"], ["B-ORG", "I-LOC"]) != []
    assert validate_bio_sequence(["Google"], ["B-ORG", "O"]) != []
    assert validate_bio_sequence(["Google"], ["BAD-TAG"]) != []


def test_extract_entities_multiword_and_adjacent() -> None:
    tokens = ["New", "York", "Times", "and", "BBC", "reported", "."]
    tags = ["B-ORG", "I-ORG", "I-ORG", "O", "B-ORG", "O", "O"]
    spans = extract_entities(tokens, tags)
    assert len(spans) == 2
    assert spans[0].text == "New York Times"
    assert spans[0].entity_type == "ORG"
    assert (spans[0].start, spans[0].end) == (0, 3)
    assert spans[1].text == "BBC"
    assert (spans[1].start, spans[1].end) == (4, 5)


def test_decode_word_predictions_takes_first_subword() -> None:
    # Word 0 split into 2 subwords; word 1 single subword; None for [CLS]/[SEP]
    word_ids = [None, 0, 0, 1, None]
    pred_ids = [0, 1, 2, 3, 0]
    id2label = {0: "O", 1: "B-PER", 2: "I-PER", 3: "B-ORG"}
    decoded = decode_word_predictions(word_ids, pred_ids, id2label, num_words=2)
    assert decoded == ["B-PER", "B-ORG"]


def test_analyze_errors_categorizes_all_four_error_types() -> None:
    records = [
        {
            "id": "s1",
            "domain": "tech",
            "tokens": ["Apple", "opened", "New", "York", "office", "for", "Ada", "and", "chips"],
            "ner_tags": ["B-ORG", "O", "B-LOC", "I-LOC", "O", "O", "B-PER", "O", "O"],
        }
    ]
    # Predictions:
    # - "Apple": B-LOC (Type Confusion: ORG -> LOC)
    # - "New": B-LOC, "York": O (Boundary Error: "New York" vs "New")
    # - "Ada": O (False Negative)
    # - "chips": B-MISC (False Positive)
    y_true = [records[0]["ner_tags"]]
    y_pred = [["B-LOC", "O", "B-LOC", "O", "O", "O", "O", "O", "B-MISC"]]

    summary = analyze_errors(records, y_true, y_pred)
    assert summary["total_errors"] == 4
    assert summary["category_counts"] == {
        "Type Confusion": 1,
        "Boundary Error": 1,
        "False Negative": 1,
        "False Positive": 1,
    }
    assert summary["type_confusion_pairs"] == {"ORG -> LOC": 1}


def test_merge_bio_words_reconstructs_char_spans() -> None:
    text = "Sundar Pichai visited Google."
    words = [
        {"start": 0, "end": 6, "tag": "B-PER", "score": 0.98},
        {"start": 7, "end": 13, "tag": "I-PER", "score": 0.96},
        {"start": 14, "end": 21, "tag": "O", "score": 0.99},
        {"start": 22, "end": 28, "tag": "B-ORG", "score": 0.95},
        {"start": 28, "end": 29, "tag": "O", "score": 0.99},
    ]
    entities = NERPredictor._merge_bio_words(text, words)
    assert len(entities) == 2
    assert entities[0]["text"] == "Sundar Pichai"
    assert entities[0]["entity_type"] == "PER"
    assert entities[0]["score"] == 0.97
    assert entities[1]["text"] == "Google"
    assert entities[1]["entity_type"] == "ORG"


def test_corpus_splits_are_valid_and_disjoint() -> None:
    train = build_split(TRAIN_ANNOTATED, "train")
    val = build_split(VAL_ANNOTATED, "val")
    test = build_split(TEST_ANNOTATED, "test")

    assert len(train) >= 140
    assert len(val) >= 30
    assert len(test) >= 45

    seen = set()
    for split in (train, val, test):
        for rec in split:
            key = tuple(t.lower() for t in rec["tokens"])
            assert key not in seen, f"Duplicate sentence: {rec['id']}"
            seen.add(key)
