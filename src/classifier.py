"""
Document Image Classifier using a CNN (ResNet18).
Classifies document images into 5 categories:
invoice, report, claim_form, damage_assessment, correspondence.
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "training_data"
MODEL_DIR = BASE_DIR / "models"

CATEGORIES = ["invoice", "report", "claim_form", "damage_assessment", "correspondence"]
NUM_CLASSES = len(CATEGORIES)
IMG_SIZE = 224


class DocumentDataset(Dataset):
    """PyTorch dataset for document images."""

    def __init__(self, image_paths: list, labels: list, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


def get_transforms(train: bool = True):
    """Get image transforms for training or inference."""
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(0.3),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Build a ResNet18 model with custom classifier head."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model


def load_dataset():
    """Load image paths and labels from the training data directory."""
    meta_path = DATA_DIR / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata not found at {meta_path}. Run: python -m src.generate_data"
        )

    with open(meta_path) as f:
        metadata = json.load(f)

    paths = []
    labels = []
    for item in metadata:
        filepath = Path(item["path"])
        if filepath.exists():
            paths.append(str(filepath))
            labels.append(CATEGORIES.index(item["category"]))

    return paths, labels


def train_model(
    epochs: int = 10,
    batch_size: int = 32,
    lr: float = 0.001,
    test_split: float = 0.2,
) -> dict:
    """Train the document classifier.

    Returns:
        Dict with training history and metrics
    """
    print("=" * 60)
    print("  Document Classifier — Training")
    print("=" * 60)

    # Load data
    paths, labels = load_dataset()
    print(f"\n  Total images: {len(paths)}")
    print(f"  Categories: {CATEGORIES}")

    # Split
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        paths, labels, test_size=test_split, random_state=42, stratify=labels,
    )
    print(f"  Train: {len(train_paths)}, Validation: {len(val_paths)}")

    # Datasets
    train_ds = DocumentDataset(train_paths, train_labels, get_transforms(train=True))
    val_ds = DocumentDataset(val_paths, val_labels, get_transforms(train=False))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        # Train
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]"):
            images, targets = images.to(device), torch.tensor(targets).to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_correct += (outputs.argmax(1) == targets).sum().item()
            train_total += images.size(0)

        # Validate
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0

        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(device), torch.tensor(targets).to(device)
                outputs = model(images)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * images.size(0)
                val_correct += (outputs.argmax(1) == targets).sum().item()
                val_total += images.size(0)

        scheduler.step()

        # Metrics
        t_loss = train_loss / train_total
        v_loss = val_loss / val_total
        t_acc = train_correct / train_total
        v_acc = val_correct / val_total

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_acc"].append(t_acc)
        history["val_acc"].append(v_acc)

        print(f"  Epoch {epoch+1}: train_loss={t_loss:.4f} train_acc={t_acc:.4f} "
              f"val_loss={v_loss:.4f} val_acc={v_acc:.4f}")

        # Save best model
        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), MODEL_DIR / "document_classifier.pt")
            print(f"    Saved best model (val_acc={v_acc:.4f})")

    # Save training history
    with open(MODEL_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Save category mapping
    with open(MODEL_DIR / "categories.json", "w") as f:
        json.dump(CATEGORIES, f)

    print(f"\n{'='*60}")
    print(f"  Training complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"  Model saved to: {MODEL_DIR / 'document_classifier.pt'}")
    print(f"{'='*60}\n")

    return history


def predict(image_path: str) -> dict:
    """Classify a single document image.

    Args:
        image_path: Path to the image file

    Returns:
        Dict with predicted category and confidence scores
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(pretrained=False)
    model_path = MODEL_DIR / "document_classifier.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found. Train first: python -m src.classifier")

    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    transform = get_transforms(train=False)
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    predicted_idx = probs.argmax().item()
    confidence_scores = {
        CATEGORIES[i]: round(probs[i].item(), 4) for i in range(NUM_CLASSES)
    }

    return {
        "predicted_category": CATEGORIES[predicted_idx],
        "confidence": round(probs[predicted_idx].item(), 4),
        "all_scores": confidence_scores,
    }


if __name__ == "__main__":
    train_model(epochs=10)
