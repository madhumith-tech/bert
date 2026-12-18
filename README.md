# Named Entity Recognition (NER) with BERT

An end-to-end **Named Entity Recognition (NER)** project using **BERT for Token Classification**. It covers:

1. **Custom Multi-Domain BIO Dataset** (`PER`, `ORG`, `LOC`, `MISC`) across `tech`, `finance`, `news`, `science`, and `sports`.
2. **Two Modeling Modes**:
   - **Pre-trained BERT NER** (`dslim/bert-base-NER`) for zero-shot entity extraction and baseline benchmarking.
   - **Fine-tuned BERT** (`bert-base-cased`) trained on the custom dataset with subword-to-word BIO label alignment.
3. **Entity Distribution & Training Visualizations** (`matplotlib` + `seaborn`).
4. **Structured Error Analysis**: Categorizes prediction failures into **Type Confusion**, **Boundary Error**, **False Negative**, and **False Positive**, alongside token-level BIO confusion matrices and domain slice metrics.
5. **Interactive CLI & Streamlit Web App** for live entity extraction and error exploration.

## Project Structure

```text
bert/
├── app.py                     # Interactive Streamlit UI (Extraction, EDA, Evaluation, Error Explorer)
├── run_pipeline.py            # End-to-end pipeline (dataset -> train -> eval -> error analysis -> plots)
├── requirements.txt           # Python dependencies
├── data/                      # Generated train.json, val.json, test.json (CoNLL BIO format)
├── models/                    # Saved fine-tuned BERT checkpoint (models/bert-ner-finetuned/)
├── outputs/                   # Metrics, confusion matrices, error reports, and plots/
├── notebooks/                 # Jupyter notebook for interactive storytelling & analysis
├── src/
│   ├── config.py              # Label schema, entity colors, paths, and hyperparameters
│   ├── build_dataset.py       # Inline-annotated corpus builder & BIO validator
│   ├── data_utils.py          # Dataset loader, subword label alignment, and corpus stats
│   ├── train.py               # PyTorch + Transformers BERT token classification trainer
│   ├── evaluate.py            # seqeval metrics, domain slices, confusion matrix, error analysis
│   ├── visualize.py           # Generates entity distribution, training, comparison, and error plots
│   └── predict.py             # Offset-aware NERPredictor & CLI inference
└── tests/
    └── test_ner.py            # Pytest unit tests for BIO validation, alignment, and error analysis
```

## Quickstart

### 1. Setup Virtual Environment
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Run the Full End-to-End Pipeline
```powershell
.\.venv\Scripts\python.exe run_pipeline.py
```
Optional flags:
- `--epochs 5` (default: `5`)
- `--base_model bert-base-cased` (or `distilbert-base-cased`)
- `--skip_train` (evaluate pre-trained model and regenerate plots only)

### 3. Run Inference on Custom Text (CLI)
```powershell
.\.venv\Scripts\python.exe -m src.predict --text "Satya Nadella announced Microsoft Azure updates in Dublin."
```
Use `--model dslim/bert-base-NER` to run the pre-trained NER checkpoint directly.

### 4. Launch the Interactive Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### 5. Run Unit Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
