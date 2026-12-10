"""
Text embeddings for skill retrieval.

Optional. With EMBEDDING_PROVIDER=none (the default) skills are matched by keyword
overlap only. Any failure here returns None, and the caller falls back to keywords.
"""

import math

import httpx

from .config import settings


def embed(text: str) -> list[float] | None:
    """Return an embedding for `text`, or None when no provider is configured or it fails."""
    text = (text or "").strip()
    if not text or settings.embedding_provider == "none":
        return None
    try:
        if settings.embedding_provider == "ollama":
            resp = httpx.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/embeddings",
                json={"model": settings.ollama_embedding_model, "prompt": text},
                timeout=30,
            )
            resp.raise_for_status()
            vector = resp.json().get("embedding")
        else:  # openai
            from openai import OpenAI

            client = OpenAI(api_key=settings.openai_api_key)
            result = client.embeddings.create(model=settings.openai_embedding_model, input=text)
            vector = result.data[0].embedding
        return [float(x) for x in vector] if vector else None
    except Exception:
        return None


def cosine(a: list[float] | None, b: list[float] | None) -> float:
    """Cosine similarity, or 0.0 when either vector is missing or they differ in length."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
