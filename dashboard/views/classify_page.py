"""Classify Image page: upload a document image and get classification."""

import sys
import tempfile
from pathlib import Path

import streamlit as st
import plotly.express as px
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

MODEL_DIR = Path(__file__).parent.parent.parent / "models"


def render():
    st.title("Document Image Classifier")
    st.caption("Upload a document image to classify its type")

    # Check if model exists
    model_exists = (MODEL_DIR / "document_classifier.pt").exists()
    onnx_exists = (MODEL_DIR / "document_classifier.onnx").exists()

    if not model_exists:
        st.warning(
            "No trained model found. Run training first:\n\n"
            "```bash\npython -m src.generate_data  # Generate training images\n"
            "python -m src.classifier      # Train the model\n```"
        )
        return

    # Runtime selection
    runtime = st.radio(
        "Inference Runtime",
        ["PyTorch", "ONNX"] if onnx_exists else ["PyTorch"],
        horizontal=True,
    )

    # Upload
    uploaded = st.file_uploader(
        "Upload a document image",
        type=["png", "jpg", "jpeg", "bmp", "tiff"],
    )

    if uploaded:
        col1, col2 = st.columns(2)

        with col1:
            st.image(uploaded, caption="Uploaded Image", use_container_width=True)

        with col2:
            # Save temp file
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(uploaded.getvalue())
                tmp_path = tmp.name

            with st.spinner("Classifying..."):
                try:
                    if runtime == "ONNX":
                        from src.export_onnx import predict_onnx
                        result = predict_onnx(tmp_path)
                    else:
                        from src.classifier import predict
                        result = predict(tmp_path)
                except Exception as e:
                    st.error(f"Error: {e}")
                    return

            # Display result
            st.subheader(f"Predicted: {result['predicted_category'].replace('_', ' ').title()}")
            st.metric("Confidence", f"{result['confidence']:.1%}")

            if runtime == "ONNX":
                st.caption("Runtime: ONNX (edge-optimized)")
            else:
                st.caption("Runtime: PyTorch")

            # Confidence chart
            scores_df = pd.DataFrame([
                {"Category": k.replace("_", " ").title(), "Confidence": v}
                for k, v in result["all_scores"].items()
            ]).sort_values("Confidence", ascending=True)

            fig = px.bar(
                scores_df, x="Confidence", y="Category",
                orientation="h",
                title="Confidence Scores",
                color="Confidence",
                color_continuous_scale="Viridis",
            )
            fig.update_layout(
                margin=dict(t=40, b=0, l=0, r=0),
                height=300,
                coloraxis_showscale=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    # Batch classification
    st.markdown("---")
    st.subheader("Batch Classification")
    batch_files = st.file_uploader(
        "Upload multiple images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="batch",
    )

    if batch_files and st.button("Classify All"):
        results = []
        progress = st.progress(0)

        for i, file in enumerate(batch_files):
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(file.getvalue())
                tmp_path = tmp.name

            try:
                from src.classifier import predict
                result = predict(tmp_path)
                results.append({
                    "Filename": file.name,
                    "Predicted": result["predicted_category"].replace("_", " ").title(),
                    "Confidence": f"{result['confidence']:.1%}",
                })
            except Exception as e:
                results.append({
                    "Filename": file.name,
                    "Predicted": "Error",
                    "Confidence": str(e),
                })

            progress.progress((i + 1) / len(batch_files))

        st.dataframe(pd.DataFrame(results), use_container_width=True)
