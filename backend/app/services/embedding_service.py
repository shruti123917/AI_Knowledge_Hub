"""Local CPU embedding generation using Sentence Transformers (`all-MiniLM-L6-v2`)."""

import logging
from threading import Lock
from typing import Sequence

from app.config import Settings

logger = logging.getLogger(__name__)

_MODEL_LOCK = Lock()
_MODEL_CACHE: dict[tuple[str, str], object] = {}


class EmbeddingServiceError(Exception):
    """Raised when local embedding model initialization or inference fails."""


def is_embedding_model_loaded(settings: Settings) -> bool:
    """Return True if the configured SentenceTransformer model is already cached in memory."""
    key = (settings.EMBEDDING_MODEL, settings.EMBEDDING_DEVICE)
    with _MODEL_LOCK:
        return key in _MODEL_CACHE


def get_embedding_model(settings: Settings):
    """Load and cache the SentenceTransformer model once per `(model_name, device)`."""
    key = (settings.EMBEDDING_MODEL, settings.EMBEDDING_DEVICE)
    with _MODEL_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            try:
                from sentence_transformers import SentenceTransformer

                logger.info(
                    "Loading embedding model '%s' on device '%s'",
                    settings.EMBEDDING_MODEL,
                    settings.EMBEDDING_DEVICE,
                )
                model = SentenceTransformer(
                    settings.EMBEDDING_MODEL,
                    device=settings.EMBEDDING_DEVICE,
                )
            except Exception as exc:
                logger.exception("Failed to initialize SentenceTransformer model.")
                raise EmbeddingServiceError(
                    f"Unable to initialize embedding model '{settings.EMBEDDING_MODEL}'."
                ) from exc
            _MODEL_CACHE[key] = model
        return model


def generate_embeddings(
    texts: Sequence[str],
    settings: Settings,
    model_override=None,
) -> list[list[float]]:
    """Generate normalized 384-dimensional embeddings in batches on CPU."""
    cleaned_texts = [text.strip() for text in texts if text and text.strip()]
    if not cleaned_texts:
        return []

    model = model_override if model_override is not None else get_embedding_model(settings)

    try:
        vectors = model.encode(
            cleaned_texts,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
    except Exception as exc:
        logger.exception("Embedding batch generation failed.")
        raise EmbeddingServiceError("Failed to generate document chunk embeddings.") from exc

    result: list[list[float]] = []
    for vec in vectors:
        as_list = [float(x) for x in vec.tolist()] if hasattr(vec, "tolist") else [float(x) for x in vec]
        if len(as_list) != settings.EMBEDDING_DIMENSION:
            raise EmbeddingServiceError(
                f"Expected {settings.EMBEDDING_DIMENSION}-dimensional embedding, got {len(as_list)}."
            )
        result.append(as_list)
    return result


def generate_query_embedding(
    query: str,
    settings: Settings,
    model_override=None,
) -> list[float]:
    """Generate a single 384-dimensional embedding vector for a search or RAG query."""
    cleaned = (query or "").strip()
    if not cleaned:
        raise EmbeddingServiceError("Query text cannot be empty.")

    vectors = generate_embeddings([cleaned], settings=settings, model_override=model_override)
    if not vectors:
        raise EmbeddingServiceError("Unable to generate embedding for query.")
    return vectors[0]
