"""
Model evaluation: generates classification report, confusion matrix, and metrics.
"""

import json
from pathlib import Path

import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from src.classifier import (
    build_model, DocumentDataset, get_transforms,
    load_dataset, CATEGORIES, MODEL_DIR,
)
from sklearn.model_selection import train_test_split


def evaluate_model() -> dict:
    """Evaluate the trained classifier on the validation set.

    Returns:
        Dict with metrics, classification report, and confusion matrix
    """
    print("=" * 60)
    print("  Document Classifier — Evaluation")
    print("=" * 60)

    # Load data
    paths, labels = load_dataset()
    _, val_paths, _, val_labels = train_test_split(
        paths, labels, test_size=0.2, random_state=42, stratify=labels,
    )

    # Dataset and loader
    val_ds = DocumentDataset(val_paths, val_labels, get_transforms(train=False))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    # Load model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(pretrained=False)
    model.load_state_dict(
        torch.load(MODEL_DIR / "document_classifier.pt", map_location=device, weights_only=True)
    )
    model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            targets_tensor = torch.tensor(targets).to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(targets)

    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=CATEGORIES,
        output_dict=True,
    )
    report_text = classification_report(
        all_labels, all_preds,
        target_names=CATEGORIES,
    )

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    print(f"\n{report_text}")
    print(f"Confusion Matrix:")
    print(cm)

    # Save results
    results = {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "categories": CATEGORIES,
        "accuracy": report["accuracy"],
        "total_samples": len(all_labels),
    }

    results_path = MODEL_DIR / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  Results saved to: {results_path}")
    print(f"  Overall accuracy: {report['accuracy']:.4f}")
    print(f"{'='*60}\n")

    return results


if __name__ == "__main__":
    evaluate_model()
