
import numpy as np
import pytest

from src.codebert_embedder import generate_codebert_embedding


@pytest.mark.integration
def test_codebert_embedding():

    message = "Fix authentication bug in login service"

    embedding = generate_codebert_embedding(message)

    assert embedding.shape == (768,)
    assert embedding.dtype == np.float32
    assert np.isfinite(embedding).all()
