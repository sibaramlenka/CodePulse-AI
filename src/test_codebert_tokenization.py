
import pandas as pd
from transformers import AutoTokenizer

MODEL_NAME = "microsoft/codebert-base"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

df = pd.read_parquet("data/codebert/train_codebert.parquet")

# Replace empty messages with a safe placeholder
messages = df["subj"].fillna("").astype(str)
messages = messages.replace("", "[EMPTY COMMIT MESSAGE]")

# Test with the first five messages
sample_messages = messages.head(5).tolist()

encoded = tokenizer(
    sample_messages,
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)

print("\nOriginal messages:")
for message in sample_messages:
    print("-", message)

print("\nToken IDs:")
print(encoded["input_ids"])

print("\nAttention masks:")
print(encoded["attention_mask"])

print("\nInput shape:", encoded["input_ids"].shape)
print("Attention mask shape:", encoded["attention_mask"].shape)
