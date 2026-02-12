"""
Generate synthetic document images for training the classifier.
Creates images that look like document thumbnails for 5 categories:
invoice, report, claim_form, damage_assessment, correspondence.
"""

import random
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import numpy as np

random.seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data" / "training_data"

CATEGORIES = ["invoice", "report", "claim_form", "damage_assessment", "correspondence"]

CATEGORY_CONFIG = {
    "invoice": {
        "headers": ["INVOICE", "TAX INVOICE", "SALES INVOICE", "PROFORMA INVOICE"],
        "fields": [
            "Invoice No:", "Date:", "Due Date:", "Customer:", "Amount:",
            "VAT:", "Total:", "Payment Terms:", "Bank Details:",
        ],
        "has_table": True,
        "has_logo_area": True,
        "bg_tint": (255, 255, 240),  # Slight yellow
    },
    "report": {
        "headers": ["REPORT", "ANNUAL REPORT", "ASSESSMENT REPORT", "TECHNICAL REPORT"],
        "fields": [
            "Report No:", "Date:", "Author:", "Department:", "Subject:",
            "Summary:", "Findings:", "Recommendations:",
        ],
        "has_table": False,
        "has_logo_area": True,
        "bg_tint": (240, 248, 255),  # Slight blue
    },
    "claim_form": {
        "headers": ["CLAIM FORM", "INSURANCE CLAIM", "MOTOR CLAIM FORM", "CLAIM NOTIFICATION"],
        "fields": [
            "Claim No:", "Policy No:", "Date of Loss:", "Claimant:",
            "Type of Claim:", "Description:", "Amount Claimed:",
            "Signature:", "Date:",
        ],
        "has_table": False,
        "has_logo_area": True,
        "bg_tint": (255, 245, 238),  # Slight orange
    },
    "damage_assessment": {
        "headers": ["DAMAGE ASSESSMENT", "VEHICLE INSPECTION", "DAMAGE REPORT", "ASSESSMENT"],
        "fields": [
            "Assessment No:", "Vehicle Reg:", "Make/Model:", "Date:",
            "Assessor:", "Damage Location:", "Severity:", "Repair Cost:",
            "Recommendation:",
        ],
        "has_table": True,
        "has_logo_area": False,
        "bg_tint": (245, 245, 245),  # Slight grey
    },
    "correspondence": {
        "headers": ["", "", "", ""],
        "fields": [
            "Dear", "Re:", "Date:", "Our Ref:", "Your Ref:",
        ],
        "has_table": False,
        "has_logo_area": False,
        "bg_tint": (255, 255, 255),  # White
    },
}


def generate_document_image(category: str, variation: int) -> Image.Image:
    """Generate a synthetic document image for a given category."""
    config = CATEGORY_CONFIG[category]

    # Image size (like a document thumbnail)
    width, height = 400, 560

    # Background with slight tint
    bg = config["bg_tint"]
    noise_r = random.randint(-10, 10)
    bg = tuple(max(0, min(255, c + noise_r)) for c in bg)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    try:
        font_large = ImageFont.truetype("arial.ttf", 20)
        font_medium = ImageFont.truetype("arial.ttf", 14)
        font_small = ImageFont.truetype("arial.ttf", 11)
    except OSError:
        font_large = ImageFont.load_default()
        font_medium = font_large
        font_small = font_large

    y = 15

    # Logo area (rectangle placeholder)
    if config["has_logo_area"]:
        logo_w = random.randint(80, 120)
        logo_h = random.randint(30, 50)
        logo_x = random.choice([15, width - logo_w - 15])
        draw.rectangle(
            [logo_x, y, logo_x + logo_w, y + logo_h],
            fill=(200, 200, 200),
            outline=(150, 150, 150),
        )
        draw.text((logo_x + 10, y + 10), "LOGO", fill=(100, 100, 100), font=font_small)
        y += logo_h + 10

    # Header
    header = random.choice(config["headers"])
    if header:
        draw.text((width // 2 - len(header) * 5, y), header, fill=(0, 0, 0), font=font_large)
        y += 35
        # Underline
        draw.line([(20, y), (width - 20, y)], fill=(0, 0, 0), width=2)
        y += 15
    else:
        # Correspondence: address block
        for _ in range(random.randint(3, 5)):
            line_len = random.randint(100, 200)
            draw.line([(20, y), (20 + line_len, y)], fill=(80, 80, 80), width=1)
            y += 14
        y += 10

    # Fields
    fields_to_show = random.sample(config["fields"], min(len(config["fields"]), random.randint(4, 7)))
    for field in fields_to_show:
        draw.text((25, y), field, fill=(50, 50, 50), font=font_medium)
        # Value line
        value_x = 25 + len(field) * 8 + 10
        value_len = random.randint(80, 200)
        draw.line([(value_x, y + 12), (min(value_x + value_len, width - 20), y + 12)],
                  fill=(100, 100, 100), width=1)
        y += 25

    y += 10

    # Table (for invoices and damage assessments)
    if config["has_table"]:
        table_y = y
        cols = random.randint(3, 5)
        rows = random.randint(4, 8)
        col_width = (width - 40) // cols

        for row in range(rows + 1):
            # Horizontal line
            draw.line([(20, table_y), (width - 20, table_y)], fill=(150, 150, 150), width=1)
            if row < rows:
                for col in range(cols + 1):
                    x = 20 + col * col_width
                    draw.line([(x, table_y), (x, table_y + 20)], fill=(150, 150, 150), width=1)

                # Fill cells with lines (simulating text)
                if row == 0:
                    for col in range(cols):
                        cell_x = 25 + col * col_width
                        draw.line([(cell_x, table_y + 8), (cell_x + col_width - 15, table_y + 8)],
                                  fill=(0, 0, 0), width=2)
                else:
                    for col in range(cols):
                        cell_x = 25 + col * col_width
                        line_len = random.randint(20, col_width - 15)
                        draw.line([(cell_x, table_y + 10), (cell_x + line_len, table_y + 10)],
                                  fill=(80, 80, 80), width=1)
                table_y += 20
        y = table_y + 15

    # Body text lines
    n_lines = random.randint(5, 15)
    for _ in range(n_lines):
        if y > height - 60:
            break
        line_len = random.randint(150, width - 50)
        draw.line([(25, y), (25 + line_len, y)], fill=(80, 80, 80), width=1)
        y += 12

    # Signature area (claim forms and correspondence)
    if category in ("claim_form", "correspondence") and y < height - 50:
        y = height - 70
        draw.text((25, y), "Signed:", fill=(50, 50, 50), font=font_medium)
        # Squiggly signature line
        sig_y = y + 5
        for x in range(100, 250, 3):
            sig_y += random.randint(-2, 2)
            draw.point((x, sig_y), fill=(0, 0, 150))

    # Add some noise/texture
    pixels = np.array(img)
    noise = np.random.normal(0, 3, pixels.shape).astype(np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(pixels)

    # Random slight rotation
    angle = random.uniform(-2, 2)
    img = img.rotate(angle, fillcolor=bg, expand=False)

    return img


def generate_dataset(n_per_class: int = 200):
    """Generate the full training dataset."""
    print("=" * 60)
    print("  Document Image Generator")
    print("=" * 60)

    metadata = []

    for category in CATEGORIES:
        cat_dir = DATA_DIR / category
        cat_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n  Generating {n_per_class} images for '{category}'...")

        for i in range(n_per_class):
            img = generate_document_image(category, i)
            filename = f"{category}_{i:04d}.png"
            filepath = cat_dir / filename
            img.save(filepath)

            metadata.append({
                "filename": filename,
                "category": category,
                "path": str(filepath),
            })

        print(f"    Saved to {cat_dir}")

    # Save metadata
    meta_path = DATA_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    total = len(metadata)
    print(f"\n{'='*60}")
    print(f"  Generated {total} images across {len(CATEGORIES)} categories")
    print(f"  Categories: {CATEGORIES}")
    print(f"  Metadata: {meta_path}")
    print(f"{'='*60}\n")

    return metadata


if __name__ == "__main__":
    generate_dataset(n_per_class=200)
