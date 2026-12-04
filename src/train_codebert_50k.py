
import os
import numpy as np
import torch
import torch.nn as nn

from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import (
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

OUTPUT_DIR = "models/codebert/50k"

TRAIN_SAMPLES = 50000
BATCH_SIZE = 4
GRAD_ACCUMULATION = 4
EPOCHS = 1
LEARNING_RATE = 2e-5
MAX_GRAD_NORM = 1.0

SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -----------------------------
# Load datasets
# -----------------------------

train_dataset = load_from_disk(TRAIN_PATH)
val_dataset = load_from_disk(VAL_PATH)

train_dataset = train_dataset.shuffle(seed=SEED).select(
    range(TRAIN_SAMPLES)
)

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

# Calculate class weights from selected training data
labels = np.array(train_dataset["labels"])
class_counts = np.bincount(labels, minlength=2)

class_weights = len(labels) / (2 * class_counts)

print("Class counts:", class_counts)
print("Class weights:", class_weights)

# -----------------------------
# Data loaders
# -----------------------------

collator = DataCollatorWithPadding(
    tokenizer=None,
    padding=True
)

# Use a tokenizer for dynamic padding
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

collator = DataCollatorWithPadding(
    tokenizer=tokenizer,
    padding=True
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=collator
)

# -----------------------------
# Load CodeBERT
# -----------------------------

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

total_steps = (
    len(train_loader) // GRAD_ACCUMULATION
) * EPOCHS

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

scaler = torch.amp.GradScaler("cuda")

# -----------------------------
# Training
# -----------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

model.train()
optimizer.zero_grad()

total_loss = 0

for step, batch in enumerate(train_loader):

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    with torch.autocast(
        device_type="cuda",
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

    if (step + 1) % GRAD_ACCUMULATION == 0:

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

    if (step + 1) % 500 == 0:
        print(
            f"Step {step + 1}/{len(train_loader)} "
            f"Loss: {total_loss / (step + 1):.4f}"
        )

# Handle remaining accumulated gradients
if len(train_loader) % GRAD_ACCUMULATION != 0:

    scaler.unscale_(optimizer)

    torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        MAX_GRAD_NORM
    )

    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    optimizer.zero_grad()

print("Training loss:", total_loss / len(train_loader))

# -----------------------------
# Validation
# -----------------------------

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
            device_type="cuda",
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

pr_auc = average_precision_score(y_true, y_prob)

precision, recall, thresholds = precision_recall_curve(
    y_true,
    y_prob
)

f1_values = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_index = np.argmax(f1_values)
best_threshold = thresholds[best_index]

y_pred = (y_prob >= best_threshold).astype(int)

print("\n--- CodeBERT 50K Results ---")
print("PR-AUC:", round(pr_auc, 4))
print("Best threshold:", round(float(best_threshold), 4))
print("Precision:", round(precision_score(y_true, y_pred), 4))
print("Recall:", round(recall_score(y_true, y_pred), 4))
print("F1:", round(f1_score(y_true, y_pred), 4))

# -----------------------------
# Save model and threshold
# -----------------------------

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

np.save(
    os.path.join(OUTPUT_DIR, "best_threshold.npy"),
    best_threshold
)

print("\nModel saved to:", OUTPUT_DIR)

if device.type == "cuda":
    print(
        "GPU memory allocated:",
        round(torch.cuda.memory_allocated() / 1024**3, 2),
        "GB"
    )
