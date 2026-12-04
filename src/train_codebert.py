
import torch
import numpy as np

from pathlib import Path
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)

from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from torch.optim import AdamW

from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_NAME = "microsoft/codebert-base"

TRAIN_PATH = "data/codebert/tokenized/train"
VAL_PATH = "data/codebert/tokenized/validation"

OUTPUT_DIR = Path("models/codebert/pilot")

MAX_TRAIN_SAMPLES = 10000
MAX_VAL_SAMPLES = 5000

BATCH_SIZE = 4
GRAD_ACCUMULATION = 4

EPOCHS = 1
LEARNING_RATE = 2e-5

RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if device.type != "cuda":
    raise RuntimeError("CUDA GPU is not available!")

# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("\nLoading tokenized datasets...")

train_dataset = load_from_disk(TRAIN_PATH)
val_dataset = load_from_disk(VAL_PATH)

# Select reproducible pilot subsets
train_dataset = train_dataset.shuffle(
    seed=RANDOM_SEED
).select(range(MAX_TRAIN_SAMPLES))

val_dataset = val_dataset.shuffle(
    seed=RANDOM_SEED
).select(range(MAX_VAL_SAMPLES))

train_dataset.set_format("torch")
val_dataset.set_format("torch")

print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))

# ==========================================
# 3. TOKENIZER AND DATA COLLATOR
# ==========================================

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collator,
    num_workers=0
)

# ==========================================
# 4. LOAD CLASSIFICATION MODEL
# ==========================================

print("\nLoading CodeBERT classifier...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
)

model.to(device)

# ==========================================
# 5. CLASS WEIGHTS
# ==========================================

class_weights = torch.tensor(
    [1.0, 7.79],
    dtype=torch.float32,
    device=device
)

criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

# ==========================================
# 6. OPTIMIZER
# ==========================================

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

scaler = GradScaler("cuda")

# ==========================================
# 7. VALIDATION FUNCTION
# ==========================================

def evaluate_model():

    model.eval()

    all_labels = []
    all_probabilities = []

    with torch.no_grad():

        for batch in val_loader:

            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }

            labels = batch.pop("labels")

            with autocast(
                device_type="cuda",
                dtype=torch.float16
            ):

                outputs = model(**batch)

            probabilities = torch.softmax(
                outputs.logits.float(),
                dim=1
            )[:, 1]

            all_labels.extend(
                labels.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

    all_labels = np.array(all_labels)
    all_probabilities = np.array(all_probabilities)

    predictions = (
        all_probabilities >= 0.5
    ).astype(int)

    pr_auc = average_precision_score(
        all_labels,
        all_probabilities
    )

    precision = precision_score(
        all_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        all_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        all_labels,
        predictions,
        zero_division=0
    )

    return pr_auc, precision, recall, f1

# ==========================================
# 8. TRAINING LOOP
# ==========================================

best_pr_auc = -1.0

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

print("\nStarting CodeBERT pilot training...")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(train_loader):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        labels = batch.pop("labels")

        with autocast(
            device_type="cuda",
            dtype=torch.float16
        ):

            outputs = model(**batch)

            loss = criterion(
                outputs.logits.float(),
                labels
            )

            loss = loss / GRAD_ACCUMULATION

        scaler.scale(loss).backward()

        # Update weights after accumulated batches
        if (
            (step + 1) % GRAD_ACCUMULATION == 0
            or (step + 1) == len(train_loader)
        ):

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * GRAD_ACCUMULATION

        if (step + 1) % 100 == 0:

            print(
                f"Epoch {epoch + 1}/{EPOCHS} "
                f"| Step {step + 1}/{len(train_loader)} "
                f"| Loss: {loss.item() * GRAD_ACCUMULATION:.4f}"
            )

    avg_loss = total_loss / len(train_loader)

    print("\nTraining loss:", round(avg_loss, 4))

    # ======================================
    # 9. VALIDATION
    # ======================================

    pr_auc, precision, recall, f1 = evaluate_model()

    print("\nValidation results:")
    print("PR-AUC:", round(pr_auc, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))

    # ======================================
    # 10. SAVE BEST MODEL
    # ======================================

    if pr_auc > best_pr_auc:

        best_pr_auc = pr_auc

        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)

        print("\nNew best model saved!")

print("\nPilot training completed!")

print("Best validation PR-AUC:", round(best_pr_auc, 4))

print(
    "GPU memory allocated:",
    round(
        torch.cuda.memory_allocated() / 1024**3,
        2
    ),
    "GB"
)

print("Model location:", OUTPUT_DIR)