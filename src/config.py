"""Configuration constants, label schemas, and paths for the BERT NER project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
FINETUNED_MODEL_DIR = MODELS_DIR / "bert-ner-finetuned"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"

# BIO tagging schema (CoNLL-2003 compatible: PER, ORG, LOC, MISC)
LABEL_LIST = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC",
    "B-MISC",
    "I-MISC",
]

LABEL2ID = {label: idx for idx, label in enumerate(LABEL_LIST)}
ID2LABEL = {idx: label for idx, label in enumerate(LABEL_LIST)}

ENTITY_TYPES = ["PER", "ORG", "LOC", "MISC"]

ENTITY_COLORS = {
    "PER": "#4C78A8",
    "ORG": "#F58518",
    "LOC": "#54A24B",
    "MISC": "#B279A2",
}

ENTITY_BADGE_COLORS = {
    "PER": {"bg": "#DBEAFE", "border": "#3B82F6", "text": "#1E3A8A"},
    "ORG": {"bg": "#FEF3C7", "border": "#F59E0B", "text": "#78350F"},
    "LOC": {"bg": "#D1FAE5", "border": "#10B981", "text": "#064E3B"},
    "MISC": {"bg": "#EDE9FE", "border": "#8B5CF6", "text": "#4C1D95"},
}

# Pre-trained models
PRETRAINED_NER_MODEL = "dslim/bert-base-NER"
DEFAULT_BASE_MODEL = "bert-base-cased"

# Training defaults (CPU-friendly for small custom dataset)
DEFAULT_MAX_LENGTH = 96
DEFAULT_BATCH_SIZE = 16
DEFAULT_LEARNING_RATE = 3e-5
DEFAULT_EPOCHS = 5
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_WARMUP_RATIO = 0.1
RANDOM_SEED = 42
