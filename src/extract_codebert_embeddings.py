
import torch
import numpy as np

from pathlib import Path
from datasets import load_from_disk
from transformers import AutoModel, AutoTokenizer

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "codebert" / "full" / "best"

TOKENIZED_DIR = (
    ROOT / "data" / "codebert" / "tokenized"
)

OUTPUT_DIR = (
    ROOT / "data" / "hybrid" / "embeddings"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. DEVICE CONFIGURATION
# ==========================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 16

print("=" * 50)
print("CODEBERT EMBEDDING EXTRACTION")
print("=" * 50)

print("Using device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# 3. LOAD MODEL AND TOKENIZER
# ==========================================

print("\nLoading CodeBERT model...")

tokenizer = AutoTokenizer.from_pretrained(
    str(MODEL_PATH)
)

model = AutoModel.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()

HIDDEN_SIZE = model.config.hidden_size

print("CodeBERT loaded successfully!")
print("Hidden size:", HIDDEN_SIZE)

# ==========================================
# 4. EMBEDDING EXTRACTION FUNCTION
# ==========================================

def extract_embeddings(split):

    print(f"\nExtracting {split} embeddings...")

    dataset_path = TOKENIZED_DIR / split

    dataset = load_from_disk(str(dataset_path))

    total_samples = len(dataset)

    embeddings = []

    print("Total samples:", total_samples)

    # Process data in batches
    for start in range(0, total_samples, BATCH_SIZE):

        end = min(start + BATCH_SIZE, total_samples)

        batch = dataset[start:end]

        # Dynamic padding:
        # Make all sequences in this batch equal in length
        padded_batch = tokenizer.pad(
            {
                "input_ids": batch["input_ids"],
                "attention_mask": batch["attention_mask"]
            },
            padding=True,
            return_tensors="pt"
        )

        input_ids = padded_batch[
            "input_ids"
        ].to(DEVICE)

        attention_mask = padded_batch[
            "attention_mask"
        ].to(DEVICE)

        # Extract embeddings without calculating gradients
        with torch.inference_mode():

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

            # First token (<s>) representation
            cls_embeddings = outputs.last_hidden_state[:, 0, :]

        # Move embeddings from GPU to CPU
        embeddings.append(
            cls_embeddings.cpu().numpy()
        )

        # Print progress every 500 batches
        if (start // BATCH_SIZE) % 500 == 0:

            print(
                f"Processed {end:,}/{total_samples:,} "
                f"samples"
            )

    # Combine all batches
    embeddings = np.concatenate(
        embeddings,
        axis=0
    )

    # Verify dimensions
    expected_shape = (
        total_samples,
        HIDDEN_SIZE
    )

    assert embeddings.shape == expected_shape, (
        f"Unexpected shape: {embeddings.shape}"
    )

    # Verify numerical values are valid
    assert np.isfinite(embeddings).all(), (
        "NaN or infinite embedding values found"
    )

    # Save embeddings
    output_path = (
        OUTPUT_DIR / f"{split}_embeddings.npy"
    )

    np.save(output_path, embeddings)

    print("\nExtraction completed!")
    print("Embedding shape:", embeddings.shape)
    print("Saved:", output_path)

# ==========================================
# 5. PROCESS ALL DATA SPLITS
# ==========================================

for split in ["train", "validation", "test"]:

    extract_embeddings(split)

# ==========================================
# 6. FINAL MESSAGE
# ==========================================

print("\n" + "=" * 50)
print("ALL EMBEDDINGS EXTRACTED SUCCESSFULLY!")
print("=" * 50)