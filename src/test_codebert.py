import torch
from transformers import AutoTokenizer, AutoModel

MODEL_NAME = "microsoft/codebert-base"

print("Loading CodeBERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Loading CodeBERT model...")

model = AutoModel.from_pretrained(MODEL_NAME)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

print("\nModel loaded successfully!")
print("Device:", device)

# Sample software commit message
text = "Fix null pointer exception in user authentication"

inputs = tokenizer(
    text,
    return_tensors="pt",
    padding=True,
    truncation=True,
    max_length=128
)

inputs = {key: value.to(device) for key, value in inputs.items()}

with torch.no_grad():
    outputs = model(**inputs)

print("\nToken IDs shape:", inputs["input_ids"].shape)
print("Embedding shape:", outputs.last_hidden_state.shape)