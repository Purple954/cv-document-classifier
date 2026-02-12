"""
Export the trained PyTorch classifier to ONNX format for edge deployment.
ONNX enables inference without PyTorch installed — lighter and faster.
"""

import json
from pathlib import Path

import torch
import numpy as np

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models"


def export_to_onnx():
    """Export the document classifier to ONNX format."""
    from src.classifier import build_model, CATEGORIES, IMG_SIZE

    print("=" * 60)
    print("  Exporting Classifier to ONNX")
    print("=" * 60)

    model_path = MODEL_DIR / "document_classifier.pt"
    if not model_path.exists():
        print(f"\n  Model not found: {model_path}")
        print("  Train first: python -m src.classifier")
        return

    # Load PyTorch model
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    # Dummy input
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)

    # Export
    onnx_path = MODEL_DIR / "document_classifier.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=14,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={
            "image": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    # Verify with ONNX Runtime
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path))
    input_name = session.get_inputs()[0].name
    result = session.run(None, {input_name: dummy.numpy()})

    print(f"\n  ONNX model saved: {onnx_path}")
    print(f"  File size: {onnx_path.stat().st_size / 1024 / 1024:.1f} MB")
    print(f"  Output shape: {result[0].shape}")
    print(f"  Categories: {CATEGORIES}")
    print(f"\n{'='*60}\n")


def predict_onnx(image_path: str) -> dict:
    """Run inference using the ONNX model (no PyTorch needed).

    Args:
        image_path: Path to the image file

    Returns:
        Dict with predicted category and confidence scores
    """
    import onnxruntime as ort
    from PIL import Image
    from torchvision import transforms

    onnx_path = MODEL_DIR / "document_classifier.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError("ONNX model not found. Run: python -m src.export_onnx")

    # Load categories
    categories_path = MODEL_DIR / "categories.json"
    with open(categories_path) as f:
        categories = json.load(f)

    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).numpy()

    # Run ONNX inference
    session = ort.InferenceSession(str(onnx_path))
    input_name = session.get_inputs()[0].name
    logits = session.run(None, {input_name: tensor})[0]

    # Softmax
    exp_logits = np.exp(logits - np.max(logits))
    probs = exp_logits / exp_logits.sum()
    probs = probs[0]

    predicted_idx = int(np.argmax(probs))
    confidence_scores = {
        categories[i]: round(float(probs[i]), 4) for i in range(len(categories))
    }

    return {
        "predicted_category": categories[predicted_idx],
        "confidence": round(float(probs[predicted_idx]), 4),
        "all_scores": confidence_scores,
        "runtime": "onnx",
    }


if __name__ == "__main__":
    export_to_onnx()
