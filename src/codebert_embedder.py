
import numpy as np
import torch

from pathlib import Path
from transformers import AutoModel, AutoTokenizer


# --------------------------------------------------
# 1. PROJECT PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "codebert"
    / "full"
    / "best"
)

# The tokenizer is saved alongside the fine-tuned model.
TOKENIZER_PATH = MODEL_PATH

MAX_LENGTH = 128


# --------------------------------------------------
# 2. DEVICE CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 3. LOAD TOKENIZER AND MODEL
# --------------------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"CodeBERT model checkpoint not found: {MODEL_PATH}"
    )

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(
        f"CodeBERT tokenizer not found: {TOKENIZER_PATH}"
    )


tokenizer = AutoTokenizer.from_pretrained(
    str(TOKENIZER_PATH)
)

model = AutoModel.from_pretrained(
    str(MODEL_PATH)
)

model.to(DEVICE)
model.eval()


# --------------------------------------------------
# 4. GENERATE CODEBERT EMBEDDING
# --------------------------------------------------

def generate_codebert_embedding(commit_message: str) -> np.ndarray:

    # Validate input type.
    if not isinstance(commit_message, str):
        raise TypeError(
            "Commit message must be a string."
        )

    # Handle empty commit messages.
    message = (
        commit_message
        if commit_message.strip()
        else "[EMPTY COMMIT MESSAGE]"
    )

    # Tokenize commit message.
    inputs = tokenizer(
        message,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
        return_tensors="pt"
    )

    # Move tensors to the selected device.
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # Generate embedding without calculating gradients.
    with torch.inference_mode():

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        # Extract the [CLS] token representation.
        embedding = outputs.last_hidden_state[:, 0, :]

    # Convert tensor into NumPy float32 array.
    embedding = (
        embedding
        .squeeze(0)
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    # Validate embedding dimensions.
    if embedding.shape != (768,):
        raise ValueError(
            f"Unexpected embedding shape: {embedding.shape}"
        )

    # Validate numerical values.
    if not np.isfinite(embedding).all():
        raise ValueError(
            "Invalid embedding values detected."
        )

    return embedding
