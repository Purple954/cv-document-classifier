"""
Local LLM Document Analyzer using Hugging Face Transformers.
Fine-tunes a small model (DistilGPT2) on domain-specific Q&A,
then uses it for document analysis on edge/local hardware.
"""

import json
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset

BASE_DIR = Path(__file__).parent.parent
MODEL_DIR = BASE_DIR / "models" / "finetuned_llm"

# Training data: domain-specific Q&A pairs about insurance documents
TRAINING_DATA = [
    {"prompt": "What is the excess on a motor insurance policy?",
     "response": "The excess is the amount the policyholder must pay towards a claim before the insurer pays the remainder. It consists of a compulsory excess set by the insurer and a voluntary excess chosen by the policyholder. Typical total excess ranges from 250 to 500 GBP."},
    {"prompt": "What is a no-claims discount?",
     "response": "A no-claims discount (NCD) is a reward for not making claims. Each claim-free year adds to the discount, typically up to 9 years. A full NCD can reduce premiums by up to 60%. Making a claim usually reduces the NCD by 2 years."},
    {"prompt": "What does comprehensive cover include?",
     "response": "Comprehensive motor insurance covers accidental damage to your vehicle, fire and theft, third party liability for injury and property damage, windscreen cover, personal belongings up to a limit, and usually includes a courtesy car during repairs."},
    {"prompt": "How do you detect insurance fraud?",
     "response": "Insurance fraud is detected through multiple indicators: claim frequency analysis, cost-to-value ratio checks, policy age at claim, reporting delays, inconsistencies in documentation, and cross-referencing with industry databases like CUE and MIAFTR."},
    {"prompt": "What is a fraud risk score?",
     "response": "A fraud risk score is a numerical value between 0 and 1 that indicates the likelihood a claim is fraudulent. It is calculated from weighted factors including claim frequency, cost ratios, policy age, reporting delay, and injury patterns. Scores above 0.7 are considered high risk."},
    {"prompt": "What is first notification of loss?",
     "response": "First Notification of Loss (FNOL) is the initial report made to an insurance company when a loss or incident occurs. It captures key details including policy number, incident date and location, description, third party details, and any police report references."},
    {"prompt": "What is a vehicle write-off?",
     "response": "A vehicle write-off occurs when the cost of repairing damage exceeds the economic threshold, typically 60-70% of the vehicle's pre-accident market value. The insurer declares the vehicle a total loss and pays the market value minus any excess and salvage."},
    {"prompt": "What is subrogation in insurance?",
     "response": "Subrogation is the right of an insurer to pursue a third party who caused the loss to recover the amount paid on a claim. After paying the policyholder, the insurer steps into their shoes to seek reimbursement from the at-fault party."},
    {"prompt": "What are the common types of motor claims?",
     "response": "Common motor insurance claims include collision damage, rear-end impacts, parking damage, theft, vandalism, weather damage, hit and run incidents, and windscreen damage. Each type has different typical costs and investigation requirements."},
    {"prompt": "How is repair cost estimated?",
     "response": "Repair costs are estimated by qualified vehicle assessors who inspect the damage, identify parts needed, calculate labour hours, and factor in paint materials. The estimate includes an itemised breakdown of parts, labour, and VAT. Costs are compared against manufacturer pricing guides."},
    {"prompt": "What is the claims handling procedure?",
     "response": "Claims handling follows these steps: First Notification of Loss, claim registration and triage, desktop review of policy and history, vehicle assessment appointment, liability investigation, fraud screening, settlement calculation, and payment processing."},
    {"prompt": "What are service level agreements for claims?",
     "response": "Typical claims SLAs include: same-day FNOL registration, acknowledgement within 2 working days, assessor appointment within 3 days, desktop review within 5 days, fast track settlement within 10 days, standard settlement within 20 days, and payment processing within 5 days."},
    {"prompt": "What is an independent vehicle assessment?",
     "response": "An independent vehicle assessment is conducted by a qualified assessor who inspects the damaged vehicle, documents all damage with photographs, provides an itemised repair estimate, assesses whether repair is economically viable, and recommends either repair or write-off."},
    {"prompt": "What factors affect motor insurance premiums?",
     "response": "Motor insurance premiums are influenced by driver age, vehicle value and type, engine size, postcode and location, occupation, driving history and convictions, no-claims discount, annual mileage, and the level of voluntary excess chosen."},
    {"prompt": "What is the role of the Special Investigations Unit?",
     "response": "The Special Investigations Unit (SIU) handles suspected fraudulent claims. They conduct detailed investigations including document analysis, digital forensics, field investigations, recorded interviews, and coordinate with industry bodies like the Insurance Fraud Bureau and police."},
    {"prompt": "What is a staged accident?",
     "response": "A staged accident is a form of insurance fraud where individuals deliberately cause or engineer a collision to generate fraudulent claims. Red flags include claims from recently started policies, multiple claimants using the same legal firm, and damage patterns inconsistent with described speeds."},
    {"prompt": "What health and safety requirements apply to office workers?",
     "response": "Office workers require DSE workstation assessments, adjustable furniture, regular breaks from screen work, free eye tests, ergonomic accessories, fire safety awareness, first aid access, and mental health support including employee assistance programmes."},
    {"prompt": "How long must claim records be retained?",
     "response": "Insurance claim records must be retained for a minimum of 7 years from the settlement date. Digital copies are stored in the claims management system and original documents in secure archive facilities, all in compliance with GDPR requirements."},
    {"prompt": "What is RIDDOR?",
     "response": "RIDDOR is the Reporting of Injuries, Diseases and Dangerous Occurrences Regulations. It requires employers to report specified workplace injuries, diseases, and dangerous incidents to the Health and Safety Executive. Reports must be made without delay for serious incidents."},
    {"prompt": "What is betterment in insurance?",
     "response": "Betterment occurs when a repair puts the policyholder in a better position than before the loss, for example replacing worn tyres with new ones. The insurer may deduct a betterment amount from the settlement to account for the improvement in condition."},
]


def prepare_training_data() -> Dataset:
    """Prepare training data in the format expected by the model."""
    formatted = []
    for item in TRAINING_DATA:
        text = f"### Question: {item['prompt']}\n### Answer: {item['response']}\n\n"
        formatted.append({"text": text})

    return Dataset.from_list(formatted)


def fine_tune(
    base_model: str = "distilgpt2",
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 5e-5,
):
    """Fine-tune a small language model on insurance domain Q&A.

    Uses DistilGPT2 (82M params) — runs on CPU in reasonable time.
    For GPU training, can use larger models.
    """
    print("=" * 60)
    print("  Local LLM Fine-tuning")
    print("=" * 60)
    print(f"\n  Base model: {base_model}")
    print(f"  Training samples: {len(TRAINING_DATA)}")

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(base_model)

    # Prepare dataset
    dataset = prepare_training_data()

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding="max_length",
        )

    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])

    # Training
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(MODEL_DIR),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=0.01,
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",
        fp16=torch.cuda.is_available(),
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
        data_collator=data_collator,
    )

    print("\n  Training...")
    trainer.train()

    # Save
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)

    print(f"\n{'='*60}")
    print(f"  Fine-tuning complete")
    print(f"  Model saved to: {MODEL_DIR}")
    print(f"{'='*60}\n")


def generate(prompt: str, max_new_tokens: int = 150) -> str:
    """Generate a response using the fine-tuned local model.

    Args:
        prompt: The question to answer
        max_new_tokens: Maximum tokens to generate

    Returns:
        Generated text response
    """
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found at {MODEL_DIR}. "
            "Run: python -m src.llm_analyzer"
        )

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR))

    tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    input_text = f"### Question: {prompt}\n### Answer:"
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=128)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )

    full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract just the answer part
    if "### Answer:" in full_text:
        answer = full_text.split("### Answer:")[-1].strip()
        # Stop at next question marker if present
        if "### Question:" in answer:
            answer = answer.split("### Question:")[0].strip()
        return answer

    return full_text


if __name__ == "__main__":
    fine_tune(epochs=3)
