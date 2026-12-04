
import torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score
from pathlib import Path

MODEL_NAME = "microsoft/codebert-base"
DATA_PATH = "data/codebert/tokenized/train"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

# Load a small sample for testing
dataset = load_from_disk(DATA_PATH)
dataset = dataset.shuffle(seed=42).select(range(512))
dataset.set_format("torch")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

collator = DataCollatorWithPadding(tokenizer=tokenizer)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    collate_fn=collator,
    num_workers=0
)

# Load binary classification model
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2
).to(device)

# Handle class imbalance
class_weights = torch.tensor(
    [1.0, 7.79],
    dtype=torch.float32,
    device=device
)

criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-5
)

model.train()

total_loss = 0

for step, batch in enumerate(loader):

    batch = {
        key: value.to(device)
        for key, value in batch.items()
    }

    labels = batch.pop("labels")

    optimizer.zero_grad()

    outputs = model(**batch)

    loss = criterion(outputs.logits, labels)

    loss.backward()
    optimizer.step()

    total_loss += loss.item()

    if (step + 1) % 25 == 0:
        print(
            f"Step {step + 1}/{len(loader)} "
            f"| Loss: {loss.item():.4f}"
        )

print("\nTraining smoke test completed!")
print("Average loss:", total_loss / len(loader))
print("GPU memory allocated:",
      round(torch.cuda.memory_allocated() / 1024**3, 2), "GB")

# Save the test model separately
Path("models/codebert").mkdir(parents=True, exist_ok=True)

model.save_pretrained("models/codebert/smoke_test")
tokenizer.save_pretrained("models/codebert/smoke_test")

print("Smoke-test model saved successfully!")
