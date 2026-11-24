"""Embeddings with a local sentence-transformers model.

Any object with SentenceTransformer's encode(texts, prompt=...,
normalize_embeddings=...) works as an embedder, so tests can use a fake.
"""

import numpy as np

from ..static import EMBEDDING_INSTRUCTION, EMBEDDING_MODEL

__all__ = ["load_embedder", "embed_documents", "embed_query"]

### Qwen3 embeddings: queries carry the task instruction, documents nothing
_QUERY_PROMPT = f"Instruct: {EMBEDDING_INSTRUCTION}\nQuery:"


def load_embedder():
    from sentence_transformers import SentenceTransformer   # slow import
    ### the model's default bfloat16 is very slow on CPU: float32 is ~5x faster here
    return SentenceTransformer(EMBEDDING_MODEL, model_kwargs={"dtype": "float32"})


def embed_documents(embedder, texts):
    """Unit vectors of the texts, one row each."""
    vectors = embedder.encode(list(texts), prompt="", normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)


def embed_query(embedder, query):
    """Unit vector of a search query."""
    vectors = embedder.encode([query], prompt=_QUERY_PROMPT, normalize_embeddings=True)
    return np.asarray(vectors, dtype=np.float32)[0]
