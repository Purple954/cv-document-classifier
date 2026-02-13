"""Model Metrics page: training history and evaluation results."""

import sys
import json
from pathlib import Path

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

MODEL_DIR = Path(__file__).parent.parent.parent / "models"


def render():
    st.title("Model Metrics")
    st.caption("Training history and evaluation results")

    # Training history
    history_path = MODEL_DIR / "training_history.json"
    if not history_path.exists():
        st.info("No training history found. Train the model first.")
        return

    with open(history_path) as f:
        history = json.load(f)

    st.subheader("Training History")

    col1, col2 = st.columns(2)

    with col1:
        # Loss chart
        df_loss = pd.DataFrame({
            "Epoch": list(range(1, len(history["train_loss"]) + 1)),
            "Train Loss": history["train_loss"],
            "Val Loss": history["val_loss"],
        }).melt(id_vars="Epoch", var_name="Set", value_name="Loss")

        fig = px.line(
            df_loss, x="Epoch", y="Loss", color="Set",
            title="Loss Over Epochs",
            markers=True,
        )
        fig.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=350)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Accuracy chart
        df_acc = pd.DataFrame({
            "Epoch": list(range(1, len(history["train_acc"]) + 1)),
            "Train Accuracy": history["train_acc"],
            "Val Accuracy": history["val_acc"],
        }).melt(id_vars="Epoch", var_name="Set", value_name="Accuracy")

        fig = px.line(
            df_acc, x="Epoch", y="Accuracy", color="Set",
            title="Accuracy Over Epochs",
            markers=True,
        )
        fig.update_layout(margin=dict(t=40, b=0, l=0, r=0), height=350)
        st.plotly_chart(fig, use_container_width=True)

    # Final metrics
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Final Train Accuracy", f"{history['train_acc'][-1]:.1%}")
    with col2:
        st.metric("Final Val Accuracy", f"{history['val_acc'][-1]:.1%}")
    with col3:
        st.metric("Final Val Loss", f"{history['val_loss'][-1]:.4f}")

    # Evaluation results
    st.markdown("---")
    eval_path = MODEL_DIR / "evaluation_results.json"
    if eval_path.exists():
        with open(eval_path) as f:
            eval_results = json.load(f)

        st.subheader("Evaluation Results")
        st.metric("Overall Accuracy", f"{eval_results['accuracy']:.1%}")

        # Per-class metrics
        categories = eval_results["categories"]
        report = eval_results["classification_report"]

        metrics_data = []
        for cat in categories:
            if cat in report:
                metrics_data.append({
                    "Category": cat.replace("_", " ").title(),
                    "Precision": report[cat]["precision"],
                    "Recall": report[cat]["recall"],
                    "F1-Score": report[cat]["f1-score"],
                    "Support": report[cat]["support"],
                })

        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True)

        # Confusion matrix
        st.subheader("Confusion Matrix")
        cm = np.array(eval_results["confusion_matrix"])
        labels = [c.replace("_", " ").title() for c in categories]

        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
        ))
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=450,
            margin=dict(t=40, b=0, l=0, r=0),
        )
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Run evaluation to see detailed metrics: `python -m src.evaluate`")

    # Model info
    st.markdown("---")
    st.subheader("Model Info")

    model_path = MODEL_DIR / "document_classifier.pt"
    onnx_path = MODEL_DIR / "document_classifier.onnx"

    if model_path.exists():
        st.write(f"**PyTorch model:** {model_path.stat().st_size / 1024 / 1024:.1f} MB")
    if onnx_path.exists():
        st.write(f"**ONNX model:** {onnx_path.stat().st_size / 1024 / 1024:.1f} MB")

    st.write("**Architecture:** ResNet18 (pretrained on ImageNet)")
    st.write(f"**Classes:** {', '.join(c.replace('_', ' ').title() for c in categories)}")
