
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
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

MODEL_PATH = "models/codebert/50k"
VAL_PATH = "data/codebert/tokenized/validation"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

# Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
).to(device)

model.eval()

# Load complete validation dataset
val_dataset = load_from_disk(VAL_PATH)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=collator
)

all_labels = []
all_probabilities = []

# Predict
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

print("\nPR-AUC:", round(
    average_precision_score(y_true, y_prob), 4
))

# Compare thresholds
thresholds = [0.20, 0.25, 0.30, 0.363, 0.40, 0.45, 0.50, 0.60, 0.70]

print("\nThreshold | Precision | Recall | F1")
print("-" * 45)

for threshold in thresholds:

    y_pred = (y_prob >= threshold).astype(int)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    print(
        f"{threshold:9.3f} | "
        f"{precision:9.4f} | "
        f"{recall:6.4f} | "
        f"{f1:6.4f}"
    )
