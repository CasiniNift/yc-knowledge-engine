"""
Embedding module using sentence-transformers.

Uses all-mpnet-base-v2 for high-quality embeddings without API costs.
"""

from typing import Union

import numpy as np
from sentence_transformers import SentenceTransformer

# Model choice: all-mpnet-base-v2
# - 768 dimensions
# - Best quality among free models
# - Fast inference (~10-50ms per text on CPU)
MODEL_NAME = "all-mpnet-base-v2"

# Singleton model instance
_model = None


def get_model() -> SentenceTransformer:
    """Get or create the sentence transformer model."""
    global _model
    if _model is None:
        print(f"Loading embedding model: {MODEL_NAME}")
        _model = SentenceTransformer(MODEL_NAME)
        print("Model loaded successfully")
    return _model


def embed_text(text: str) -> list[float]:
    """
    Generate embedding for a single text.

    Args:
        text: Input text to embed

    Returns:
        List of floats (768 dimensions)
    """
    model = get_model()
    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """
    Generate embeddings for multiple texts efficiently.

    Args:
        texts: List of input texts
        batch_size: Batch size for processing

    Returns:
        List of embeddings (each 768 dimensions)
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 100,
        convert_to_numpy=True,
    )
    return embeddings.tolist()


def cosine_similarity(a: Union[list, np.ndarray], b: Union[list, np.ndarray]) -> float:
    """
    Calculate cosine similarity between two vectors.

    Args:
        a: First vector
        b: Second vector

    Returns:
        Cosine similarity (0-1, higher is more similar)
    """
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
