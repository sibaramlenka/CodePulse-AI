
import pandas as pd
from datasets import Dataset, load_from_disk
from transformers import AutoTokenizer
from pathlib import Path

MODEL_NAME = "microsoft/codebert-base"
INPUT_DIR = Path("data/codebert")
OUTPUT_DIR = Path("data/codebert/tokenized")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

splits = ["train", "validation", "test"]

def tokenize_batch(batch):
    messages = [
        str(message) if message and str(message).strip()
        else "[EMPTY COMMIT MESSAGE]"
        for message in batch["subj"]
    ]

    return tokenizer(
        messages,
        truncation=True,
        max_length=128
    )

for split in splits:
    print(f"\nTokenizing {split} dataset...")

    input_path = INPUT_DIR / f"{split}_codebert.parquet"

    df = pd.read_parquet(input_path)

    # Keep only the text and target label
    df = df[["subj", "y"]].copy()

    dataset = Dataset.from_pandas(df, preserve_index=False)

    # Tokenize messages in batches
    tokenized = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=1000,
        remove_columns=["subj"]
    )

    # Rename target column for model training
    tokenized = tokenized.rename_column("y", "labels")

    output_path = OUTPUT_DIR / split

    tokenized.save_to_disk(str(output_path))

    print("Saved:", output_path)
    print("Rows:", len(tokenized))
    print("Columns:", tokenized.column_names)

print("\nAll datasets tokenized and saved successfully!")
