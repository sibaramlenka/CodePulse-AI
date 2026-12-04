
import numpy as np

from src.codebert_embedder import generate_codebert_embedding


def test_codebert_embedding():

    message = "Fix authentication bug in login service"

    embedding = generate_codebert_embedding(message)

    assert embedding.shape == (768,)
    assert embedding.dtype == np.float32
    assert np.isfinite(embedding).all()

    print("Embedding shape:", embedding.shape)
    print("Embedding dtype:", embedding.dtype)
    print("CodeBERT inference test passed!")


if __name__ == "__main__":
    test_codebert_embedding()
