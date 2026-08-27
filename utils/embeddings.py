"""
embeddings.py
-------------
Handles Sentence Transformer model loading and embedding generation.
Uses the all-MiniLM-L6-v2 model for efficient semantic embeddings.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union
import streamlit as st


# Module-level model cache to avoid reloading on every call
_model_cache: dict = {}

MODEL_NAME = "all-MiniLM-L6-v2"


@st.cache_resource(show_spinner=False)
def load_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """
    Load and cache the Sentence Transformer model.
    Uses Streamlit's cache_resource to avoid re-downloading the model
    on every session interaction.

    Args:
        model_name: Hugging Face model identifier.

    Returns:
        Loaded SentenceTransformer model.
    """
    try:
        model = SentenceTransformer(model_name)
        return model
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model '{model_name}'. "
            f"Ensure you have an internet connection for the first run. Error: {str(e)}"
        )


def generate_embedding(text: str, model: SentenceTransformer) -> np.ndarray:
    """
    Generate a dense vector embedding for a single text input.

    Args:
        text: Input string to encode.
        model: A loaded SentenceTransformer model.

    Returns:
        1D numpy array (embedding vector).

    Raises:
        ValueError: If the input text is empty or None.
    """
    if not text or not text.strip():
        raise ValueError("Cannot generate embedding for empty text.")

    # Truncate extremely long texts to avoid memory issues (model handles internally too)
    text = text[:10000]

    embedding = model.encode(text, convert_to_numpy=True, show_progress_bar=False)
    return embedding


def generate_embeddings_batch(texts: List[str], model: SentenceTransformer) -> np.ndarray:
    """
    Generate embeddings for a list of texts in a single batch call.
    More efficient than calling generate_embedding in a loop.

    Args:
        texts: List of strings to encode.
        model: A loaded SentenceTransformer model.

    Returns:
        2D numpy array of shape (len(texts), embedding_dim).
    """
    if not texts:
        raise ValueError("Cannot generate embeddings for an empty list.")

    # Clean and truncate each text
    cleaned = [t[:10000] if t else " " for t in texts]

    embeddings = model.encode(cleaned, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


def get_embedding_dimension(model: SentenceTransformer) -> int:
    """
    Return the embedding dimension of the loaded model.

    Args:
        model: A loaded SentenceTransformer model.

    Returns:
        Integer dimension size (e.g., 384 for all-MiniLM-L6-v2).
    """
    return model.get_sentence_embedding_dimension()
