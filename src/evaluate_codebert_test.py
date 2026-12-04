
import os
import numpy as np
import torch

from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report,
    brier_score_loss
)

MODEL_PATH = "models/codebert/full/best"
TEST_PATH = "data/codebert/tokenized/test"

OUTPUT_DIR = "reports/codebert"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Device:", device)

# Load selected model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
).to(device)

model.eval()

# Load untouched test data
test_dataset = load_from_disk(TEST_PATH)

collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=collator
)

# Load frozen validation threshold
threshold = float(
    np.load(
        os.path.join(MODEL_PATH, "best_threshold.npy")
    )
)

print("Frozen threshold:", threshold)
print("Test samples:", len(test_dataset))

all_labels = []
all_probabilities = []

with torch.no_grad():

    for batch in test_loader:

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

y_pred = (y_prob >= threshold).astype(int)

# Metrics
results = {
    "Accuracy": accuracy_score(y_true, y_pred),
    "Precision": precision_score(
        y_true, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_true, y_pred, zero_division=0
    ),
    "F1": f1_score(
        y_true, y_pred, zero_division=0
    ),
    "PR-AUC": average_precision_score(y_true, y_prob),
    "ROC-AUC": roc_auc_score(y_true, y_prob),
    "Brier Score": brier_score_loss(y_true, y_prob)
}

print("\n--- CodeBERT Final Test Results ---")

for name, value in results.items():
    print(f"{name}: {value:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        zero_division=0
    )
)

# Save predictions
import pandas as pd

pd.DataFrame({
    "actual": y_true,
    "predicted": y_pred,
    "probability": y_prob
}).to_csv(
    os.path.join(OUTPUT_DIR, "test_predictions.csv"),
    index=False
)

# Save metrics
pd.DataFrame(
    results.items(),
    columns=["Metric", "Value"]
).to_csv(
    os.path.join(OUTPUT_DIR, "test_metrics.csv"),
    index=False
)

print("\nResults saved to:", OUTPUT_DIR)
