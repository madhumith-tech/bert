"""Interactive Streamlit dashboard for BERT Named Entity Recognition & Error Analysis."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    DATA_DIR,
    ENTITY_BADGE_COLORS,
    ENTITY_TYPES,
    FINETUNED_MODEL_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
    PRETRAINED_NER_MODEL,
)
from src.data_utils import compute_dataset_stats, load_dataset_splits
from src.predict import NERPredictor

st.set_page_config(
    page_title="BERT Named Entity Recognition",
    page_icon="🏷️",
    layout="wide",
)


@st.cache_resource
def get_predictor(model_ref: str) -> NERPredictor:
    """Cache loaded BERT model & tokenizer across Streamlit reruns."""
    arg: str | Path = Path(model_ref) if Path(model_ref).exists() else model_ref
    return NERPredictor(model_name_or_path=arg)


def render_highlighted_text(text: str, entities: list[dict[str, Any]]) -> str:
    """Render inline HTML entity spans with color-coded badges."""
    if not entities:
        return f"<div style='line-height:2.0;font-size:1.05rem;'>{html.escape(text)}</div>"

    sorted_ents = sorted(entities, key=lambda e: e["start"])
    parts: list[str] = []
    cursor = 0

    for ent in sorted_ents:
        if ent["start"] < cursor:
            continue
        if ent["start"] > cursor:
            parts.append(html.escape(text[cursor : ent["start"]]))

        colors = ENTITY_BADGE_COLORS.get(
            ent["entity_type"],
            {"bg": "#E5E7EB", "border": "#6B7280", "text": "#111827"},
        )
        span_html = (
            f"<span style='background:{colors['bg']};color:{colors['text']};"
            f"border:1px solid {colors['border']};border-radius:6px;"
            f"padding:2px 6px;margin:0 2px;display:inline-block;'>"
            f"<strong>{html.escape(ent['text'])}</strong> "
            f"<span style='font-size:0.72rem;font-weight:700;opacity:0.85;'>"
            f"{html.escape(ent['entity_type'])}</span></span>"
        )
        parts.append(span_html)
        cursor = ent["end"]

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return (
        "<div style='line-height:2.1;font-size:1.05rem;padding:12px;"
        "border:1px solid #E5E7EB;border-radius:8px;background:#FAFAFA;'>"
        + "".join(parts)
        + "</div>"
    )


def load_json_if_exists(path: Path) -> Any | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    st.title("Named Entity Recognition (NER) with BERT")
    st.caption(
        "Extract Person (PER), Organization (ORG), Location (LOC), and Miscellaneous (MISC) "
        "entities, inspect dataset distributions, and analyze model errors."
    )

    tab_infer, tab_data, tab_eval, tab_errors = st.tabs(
        [
            "Live Extraction",
            "Dataset & Entity Distribution",
            "Model Evaluation",
            "Error Analysis",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Live Extraction
    # ------------------------------------------------------------------
    with tab_infer:
        model_options = {
            "Pre-trained BERT (dslim/bert-base-NER)": PRETRAINED_NER_MODEL,
        }
        if FINETUNED_MODEL_DIR.exists():
            model_options = {
                "Fine-tuned BERT (Custom Dataset)": str(FINETUNED_MODEL_DIR),
                **model_options,
            }

        col_m, col_s = st.columns([1, 2])
        with col_m:
            selected_label = st.selectbox("Model", list(model_options.keys()))
        with col_s:
            samples = {
                "Tech + Location": (
                    "Sundar Pichai announced Gemini at Google headquarters in Mountain View."
                ),
                "Polysemy (Apple & Amazon)": (
                    "An engineer ate an apple inside the Apple store in Osaka while reading "
                    "about Amazon expanding near the Amazon rainforest in Brazil."
                ),
                "Finance & Policy": (
                    "Christine Lagarde addressed interest rate guidance at the European Central "
                    "Bank in Frankfurt before meeting Janet Yellen."
                ),
                "Science & Space": (
                    "Jennifer Doudna presented CRISPR research at UC Berkeley while NASA "
                    "and ESA monitored the James Webb Space Telescope."
                ),
                "Sports": (
                    "Jude Bellingham scored for Real Madrid in the Champions League before "
                    "Coco Gauff won the US Open in New York."
                ),
            }
            sample_choice = st.selectbox("Sample Preset", list(samples.keys()))

        input_text = st.text_area(
            "Input Text",
            value=samples[sample_choice],
            height=100,
        )

        if st.button("Extract Entities", type="primary"):
            with st.spinner("Running BERT token classification..."):
                predictor = get_predictor(model_options[selected_label])
                res = predictor.predict(input_text)

            st.subheader("Highlighted Entities")
            st.markdown(
                render_highlighted_text(res["text"], res["entities"]),
                unsafe_allow_html=True,
            )

            if res["entities"]:
                st.subheader("Extracted Entity Table")
                df_ents = pd.DataFrame(res["entities"])
                st.dataframe(df_ents, use_container_width=True, hide_index=True)
            else:
                st.info("No entities detected in this text.")

            with st.expander("Word-Level BIO Tag Breakdown"):
                st.dataframe(pd.DataFrame(res["tokens"]), use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # Tab 2: Dataset & Entity Distribution
    # ------------------------------------------------------------------
    with tab_data:
        if (DATA_DIR / "train.json").exists():
            splits = load_dataset_splits(DATA_DIR)
            stats = compute_dataset_stats(splits)

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Sentences", stats["overall"]["num_sentences"])
            c2.metric("Total Tokens", stats["overall"]["num_tokens"])
            c3.metric("Total Entity Spans", stats["overall"]["num_entities"])

            dist_plot = PLOTS_DIR / "entity_distribution.png"
            if dist_plot.exists():
                st.image(str(dist_plot), use_container_width=True)

            split_rows = []
            for sp_name, sp_stats in stats["splits"].items():
                row = {
                    "Split": sp_name,
                    "Sentences": sp_stats["num_sentences"],
                    "Tokens": sp_stats["num_tokens"],
                    "Avg Len": sp_stats["avg_sentence_length"],
                    "Entities": sp_stats["num_entities"],
                    "Multi-word %": round(sp_stats["multiword_entity_ratio"] * 100, 1),
                }
                row.update(sp_stats["entity_counts"])
                split_rows.append(row)
            st.subheader("Split Summary Statistics")
            st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)
        else:
            st.warning("Dataset files not found. Run `python run_pipeline.py` first.")

    # ------------------------------------------------------------------
    # Tab 3: Model Evaluation
    # ------------------------------------------------------------------
    with tab_eval:
        comp = load_json_if_exists(OUTPUT_DIR / "metrics_comparison.json")
        if comp:
            st.subheader(f"Evaluation Results ({comp.get('split', 'test').upper()} Split)")
            metric_rows = []
            for m_key, m_val in comp["models"].items():
                row = {
                    "Model": m_key,
                    "Precision": m_val["overall"]["precision"],
                    "Recall": m_val["overall"]["recall"],
                    "F1": m_val["overall"]["f1"],
                    "Total Errors": m_val["total_errors"],
                }
                for etype in ENTITY_TYPES:
                    row[f"{etype} F1"] = m_val["per_entity"][etype]["f1"]
                metric_rows.append(row)
            st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

            col1, col2 = st.columns(2)
            comp_plot = PLOTS_DIR / "model_comparison.png"
            train_plot = PLOTS_DIR / "training_curves.png"
            cm_plot = PLOTS_DIR / "confusion_matrix.png"

            if comp_plot.exists():
                col1.image(str(comp_plot), caption="Model & Domain Comparison", use_container_width=True)
            if train_plot.exists():
                col2.image(str(train_plot), caption="Fine-Tuning Training Curves", use_container_width=True)
            if cm_plot.exists():
                st.image(str(cm_plot), caption="Token-Level BIO Confusion Matrix", use_container_width=True)
        else:
            st.warning("Evaluation metrics not found. Run `python run_pipeline.py` first.")

    # ------------------------------------------------------------------
    # Tab 4: Error Analysis
    # ------------------------------------------------------------------
    with tab_errors:
        available_models = [
            key
            for key in ["finetuned_bert", "pretrained_bert_ner"]
            if (OUTPUT_DIR / f"error_analysis_{key}.json").exists()
        ]
        if available_models:
            err_plot = PLOTS_DIR / "error_analysis.png"
            if err_plot.exists():
                st.image(str(err_plot), use_container_width=True)

            chosen = st.selectbox("Inspect Model Errors", available_models)
            err_data = load_json_if_exists(OUTPUT_DIR / f"error_analysis_{chosen}.json")
            preds_data = load_json_if_exists(OUTPUT_DIR / f"predictions_{chosen}.json")

            c1, c2, c3, c4 = st.columns(4)
            cats = err_data["category_counts"]
            c1.metric("Type Confusion", cats.get("Type Confusion", 0))
            c2.metric("Boundary Error", cats.get("Boundary Error", 0))
            c3.metric("False Negative", cats.get("False Negative", 0))
            c4.metric("False Positive", cats.get("False Positive", 0))

            df_err = pd.DataFrame(err_data["examples"])
            if not df_err.empty:
                sel_cats = st.multiselect(
                    "Filter by Error Category",
                    options=sorted(df_err["error_category"].unique().tolist()),
                    default=sorted(df_err["error_category"].unique().tolist()),
                )
                filtered = df_err[df_err["error_category"].isin(sel_cats)]
                st.dataframe(filtered, use_container_width=True, hide_index=True)

                if preds_data:
                    st.subheader("Token-Level Prediction Inspector")
                    err_ids = sorted(filtered["id"].unique().tolist())
                    if err_ids:
                        sel_id = st.selectbox("Select Sentence ID", err_ids)
                        rec = next((r for r in preds_data if r["id"] == sel_id), None)
                        if rec:
                            tok_df = pd.DataFrame(
                                {
                                    "Token": rec["tokens"],
                                    "Gold BIO": rec["gold_tags"],
                                    "Predicted BIO": rec["pred_tags"],
                                    "Match": [
                                        "OK" if g == p else "ERR"
                                        for g, p in zip(rec["gold_tags"], rec["pred_tags"])
                                    ],
                                }
                            )
                            st.dataframe(tok_df, use_container_width=True, hide_index=True)
            else:
                st.success("Zero errors found on this evaluation split!")
        else:
            st.warning("Error analysis files not found. Run `python run_pipeline.py` first.")


if __name__ == "__main__":
    main()
