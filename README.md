# CV Document Classifier + Local LLM

A computer vision document classifier combined with a locally fine-tuned language model for edge deployment. Classifies document images into categories using a ResNet18 CNN, and answers domain questions using a fine-tuned DistilGPT2 — all running locally without cloud APIs.

## Architecture

```
Document Image → ResNet18 CNN → Category Classification
                                 (invoice, report, claim_form, etc.)

User Question → Fine-tuned DistilGPT2 → Domain-specific Answer
                (runs locally, no API)

PyTorch Model → ONNX Export → Edge Deployment
                               (lightweight inference)
```

## Features

- **Document Image Classification** — ResNet18 CNN classifying 5 document types
- **Synthetic Data Generation** — creates realistic document thumbnail images for training
- **ONNX Export** — converts PyTorch model for lightweight edge deployment
- **Local LLM Fine-tuning** — DistilGPT2 fine-tuned on domain Q&A (runs on CPU)
- **Evaluation Pipeline** — classification report, confusion matrix, per-class metrics
- **Streamlit Dashboard** — classify images, view metrics, query the local LLM

## Document Categories

| Category | Description |
|----------|-------------|
| Invoice | Financial invoices with tables and amounts |
| Report | Technical or annual reports |
| Claim Form | Insurance claim submission forms |
| Damage Assessment | Vehicle damage inspection reports |
| Correspondence | Letters and general correspondence |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| CV Model | PyTorch, ResNet18, torchvision |
| LLM | Hugging Face Transformers, DistilGPT2 |
| Fine-tuning | PEFT, Trainer API |
| Edge Export | ONNX Runtime |
| Evaluation | scikit-learn |
| Dashboard | Streamlit, Plotly |
| Data | PIL, NumPy |

## Quick Start

### 1. Setup

```bash
git clone https://github.com/Purple954/cv-document-classifier.git
cd cv-document-classifier
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate Training Data

```bash
python -m src.generate_data
```

Creates 1,000 synthetic document images (200 per category).

### 3. Train Classifier

```bash
python -m src.classifier
```

Trains ResNet18 for 10 epochs. Saves best model to `models/document_classifier.pt`.

### 4. Evaluate

```bash
python -m src.evaluate
```

Generates classification report and confusion matrix.

### 5. Export to ONNX

```bash
python -m src.export_onnx
```

Exports model for edge deployment without PyTorch.

### 6. Fine-tune Local LLM

```bash
python -m src.llm_analyzer
```

Fine-tunes DistilGPT2 on domain-specific Q&A pairs.

### 7. Run Dashboard

```bash
streamlit run dashboard/app.py
```

## Project Structure

```
cv-document-classifier/
├── src/
│   ├── generate_data.py       # Synthetic document image generator
│   ├── classifier.py          # ResNet18 training and inference
│   ├── evaluate.py            # Model evaluation and metrics
│   ├── export_onnx.py         # ONNX export for edge deployment
│   └── llm_analyzer.py        # Local LLM fine-tuning and inference
├── dashboard/
│   ├── app.py                 # Streamlit entry point
│   └── pages/
│       ├── classify_page.py   # Image upload and classification
│       ├── metrics_page.py    # Training history and evaluation
│       └── llm_page.py        # Local LLM chat interface
├── models/                    # Saved models (generated)
├── data/
│   └── training_data/         # Generated training images
└── tests/
```

## Edge Deployment

The ONNX export enables running the classifier without PyTorch:
- Smaller binary size (no torch dependency)
- Faster cold start
- Compatible with embedded systems and mobile devices
- Can run on devices without GPU

## License

MIT
