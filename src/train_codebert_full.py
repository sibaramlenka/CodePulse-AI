
import os
import numpy as np
import torch
import torch.nn as nn

from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

# -----------------------------
# Configuration
# -----------------------------

MODEL_NAME = "microsoft/codebert-base"

TRAIN_PATH = "data/codebert/tokenized/train"
VAL_PATH = "data/codebert/tokenized/validation"

OUTPUT_DIR = "models/codebert/full"

BATCH_SIZE = 4
GRAD_ACCUMULATION = 4
EPOCHS = 2

LEARNING_RATE = 2e-5
MAX_GRAD_NORM = 1.0
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load datasets
# -----------------------------

train_dataset = load_from_disk(TRAIN_PATH)
val_dataset = load_from_disk(VAL_PATH)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

labels = np.array(train_dataset["labels"])
class_counts = np.bincount(labels, minlength=2)

class_weights = len(labels) / (2 * class_counts)

print("Class counts:", class_counts)
print("Class weights:", class_weights)

# -----------------------------
# Tokenizer and data loaders
# -----------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    padding=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=collator,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

# -----------------------------
# Model and optimizer
# -----------------------------

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

steps_per_epoch = (
    len(train_loader) + GRAD_ACCUMULATION - 1
) // GRAD_ACCUMULATION

total_steps = steps_per_epoch * EPOCHS

scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(total_steps * 0.1),
    num_training_steps=total_steps
)

weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

criterion = nn.CrossEntropyLoss(weight=weights)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=(device.type == "cuda")
)

# -----------------------------
# Validation function
# -----------------------------

def evaluate(model):

    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch in val_loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                outputs = model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"]
                )

            probabilities = torch.softmax(
                outputs.logits.float(),
                dim=1
            )[:, 1]

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_labels.extend(
                batch["labels"].cpu().numpy()
            )

    y_true = np.array(all_labels)
    y_prob = np.array(all_probabilities)

    pr_auc = average_precision_score(
        y_true, y_prob
    )

    precision, recall, thresholds = precision_recall_curve(
        y_true, y_prob
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)
    best_threshold = thresholds[best_index]

    y_pred = (y_prob >= best_threshold).astype(int)

    results = {
        "pr_auc": pr_auc,
        "threshold": float(best_threshold),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(
            y_true, y_pred, zero_division=0
        )
    }

    return results

# -----------------------------
# Training
# -----------------------------

best_pr_auc = -1.0

for epoch in range(EPOCHS):

    model.train()
    optimizer.zero_grad()

    total_loss = 0.0

    print(f"\nStarting epoch {epoch + 1}/{EPOCHS}")

    for step, batch in enumerate(train_loader):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda")
        ):
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"]
            )

            loss = criterion(
                outputs.logits,
                batch["labels"]
            )

            loss = loss / GRAD_ACCUMULATION

        scaler.scale(loss).backward()

        is_update_step = (
            (step + 1) % GRAD_ACCUMULATION == 0
            or (step + 1) == len(train_loader)
        )

        if is_update_step:

            # Correct gradient scaling for a smaller final group
            remainder = (step + 1) % GRAD_ACCUMULATION

            if remainder != 0:
                scaler.unscale_(optimizer)

                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(
                            GRAD_ACCUMULATION / remainder
                        )
            else:
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                MAX_GRAD_NORM
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            optimizer.zero_grad()

        total_loss += loss.item() * GRAD_ACCUMULATION

        if (step + 1) % 2000 == 0:
            print(
                f"Epoch {epoch + 1} | "
                f"Step {step + 1}/{len(train_loader)} | "
                f"Loss: {total_loss / (step + 1):.4f}"
            )

    avg_loss = total_loss / len(train_loader)

    print("\nTraining loss:", round(avg_loss, 4))

    # -------------------------
    # Validate after each epoch
    # -------------------------

    results = evaluate(model)

    print(f"\nEpoch {epoch + 1} validation:")
    print("PR-AUC:", round(results["pr_auc"], 4))
    print("Threshold:", round(results["threshold"], 4))
    print("Precision:", round(results["precision"], 4))
    print("Recall:", round(results["recall"], 4))
    print("F1:", round(results["f1"], 4))

    # Save epoch checkpoint
    epoch_dir = os.path.join(
        OUTPUT_DIR,
        f"epoch_{epoch + 1}"
    )

    model.save_pretrained(epoch_dir)
    tokenizer.save_pretrained(epoch_dir)

    # Save best model based on PR-AUC
    if results["pr_auc"] > best_pr_auc:

        best_pr_auc = results["pr_auc"]

        best_dir = os.path.join(
            OUTPUT_DIR,
            "best"
        )

        model.save_pretrained(best_dir)
        tokenizer.save_pretrained(best_dir)

        np.save(
            os.path.join(best_dir, "best_threshold.npy"),
            results["threshold"]
        )

        print("New best model saved!")

    # Save training state after each epoch
    torch.save(
        {
            "epoch": epoch + 1,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_pr_auc": best_pr_auc
        },
        os.path.join(
            OUTPUT_DIR,
            f"training_state_epoch_{epoch + 1}.pt"
        )
    )

    print("Epoch checkpoint saved.")

print("\nFull training completed.")
print("Best validation PR-AUC:", round(best_pr_auc, 4))
print("Best model location:", os.path.join(OUTPUT_DIR, "best"))

if device.type == "cuda":
    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**3, 2),
        "GB"
    )