"""Document embedding generation for vector search."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from openai import APIError, RateLimitError

from rag_agent.utils.models import DocumentChunk
from rag_agent.utils.providers import get_embedding_client, get_embedding_model

if TYPE_CHECKING:
    from collections.abc import Callable

    import openai

logger = logging.getLogger(__name__)

# Lazy initialization to avoid issues with env vars not being loaded yet
_embedding_client: openai.AsyncOpenAI | None = None


def _get_client() -> openai.AsyncOpenAI:
    """Get or create the embedding client (lazy initialization)."""
    global _embedding_client  # noqa: PLW0603
    if _embedding_client is None:
        _embedding_client = get_embedding_client()
    return _embedding_client


class EmbeddingGenerator:

    """Generates embeddings for document chunks."""

    def __init__(
        self,
        model: str | None = None,
        batch_size: int = 100,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ) -> None:
        """Initialize embedding generator.

        Args:
            model: OpenAI embedding model to use (defaults to EMBEDDING_MODEL env var)
            batch_size: Number of texts to process in parallel
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds

        """
        self.model = model or get_embedding_model()
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Model-specific configurations
        self.model_configs: dict[str, dict[str, int]] = {
            "text-embedding-3-small": {"dimensions": 1536, "max_tokens": 8191},
            "text-embedding-3-large": {"dimensions": 3072, "max_tokens": 8191},
            "text-embedding-ada-002": {"dimensions": 1536, "max_tokens": 8191},
        }

        if model not in self.model_configs:
            logger.warning(f"Unknown model {model}, using default config")
            self.config: dict[str, int] = {"dimensions": 1536, "max_tokens": 8191}
        else:
            self.config = self.model_configs[model]

    async def generate_embedding(self, text: str) -> list[float]:
        """Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector

        Raises:
            RateLimitError: If rate limit exceeded after all retries
            APIError: If API error occurs after all retries

        """
        # Truncate text if too long
        truncated_text = text
        if len(text) > self.config["max_tokens"] * 4:  # Rough token estimation
            truncated_text = text[: self.config["max_tokens"] * 4]

        last_exception: Exception | None = None
        for attempt in range(self.max_retries):
            result = await self._attempt_embedding(truncated_text, attempt)
            if result is not None:
                return result
            if hasattr(self, "_last_exception"):
                last_exception = self._last_exception

        # If we get here, all retries failed
        if last_exception is not None:
            raise last_exception
        msg = "Failed to generate embedding after all retries"
        raise RuntimeError(msg)

    async def _attempt_embedding(self, text: str, attempt: int) -> list[float] | None:
        """Attempt to generate embedding with error handling.

        Args:
            text: Text to embed
            attempt: Current attempt number

        Returns:
            Embedding vector or None if should retry

        """
        try:
            client = _get_client()
            response = await client.embeddings.create(
                model=self.model,
                input=text,
            )
            return response.data[0].embedding
        except RateLimitError as e:
            self._last_exception = e
            if attempt == self.max_retries - 1:
                return None
            delay = self.retry_delay * (2**attempt)
            logger.warning(f"Rate limit hit, retrying in {delay}s")
            await asyncio.sleep(delay)
            return None
        except APIError as e:
            self._last_exception = e
            logger.exception("OpenAI API error")
            if attempt == self.max_retries - 1:
                return None
            await asyncio.sleep(self.retry_delay)
            return None

    async def generate_embeddings_batch(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for a batch of texts.

        Args:
            texts: list of texts to embed

        Returns:
            list of embedding vectors

        """
        # Filter and truncate texts
        processed_texts = []
        max_chars = self.config["max_tokens"] * 4
        for text in texts:
            if not text or not text.strip():
                processed_texts.append("")
                continue

            # Truncate if too long
            truncated = text[:max_chars] if len(text) > max_chars else text
            processed_texts.append(truncated)

        for attempt in range(self.max_retries):
            result = await self._attempt_batch_embedding(processed_texts, attempt)
            if result is not None:
                return result

        # Fallback to individual processing if all batch attempts fail
        return await self._process_individually(processed_texts)

    async def _attempt_batch_embedding(
        self,
        texts: list[str],
        attempt: int,
    ) -> list[list[float]] | None:
        """Attempt batch embedding with error handling.

        Args:
            texts: List of texts to embed
            attempt: Current attempt number

        Returns:
            List of embeddings or None if should retry

        """
        try:
            client = _get_client()
            response = await client.embeddings.create(
                model=self.model,
                input=texts,
            )
            return [data.embedding for data in response.data]
        except RateLimitError:
            if attempt == self.max_retries - 1:
                return None
            delay = self.retry_delay * (2**attempt)
            logger.warning(f"Rate limit hit, retrying batch in {delay}s")
            await asyncio.sleep(delay)
            return None
        except APIError:
            logger.exception("OpenAI API error in batch")
            if attempt == self.max_retries - 1:
                return None
            await asyncio.sleep(self.retry_delay)
            return None

    async def _process_individually(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Process texts individually as fallback.

        Args:
            texts: list of texts to embed

        Returns:
            list of embedding vectors

        """
        embeddings = []
        zero_vector = [0.0] * self.config["dimensions"]

        for text in texts:
            embedding = await self._embed_single_text(text, zero_vector)
            embeddings.append(embedding)

        return embeddings

    async def _embed_single_text(
        self,
        text: str,
        fallback: list[float],
    ) -> list[float]:
        """Embed single text with fallback.

        Args:
            text: Text to embed
            fallback: Fallback vector if embedding fails

        Returns:
            Embedding vector

        """
        if not text or not text.strip():
            return fallback

        try:
            embedding = await self.generate_embedding(text)
            # Small delay to avoid overwhelming the API
            await asyncio.sleep(0.1)
        except (RateLimitError, APIError):
            logger.exception("Failed to embed text")
            return fallback
        else:
            return embedding

    async def embed_chunks(
        self,
        chunks: list[DocumentChunk],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[DocumentChunk]:
        """Generate embeddings for document chunks.

        Args:
            chunks: list of document chunks
            progress_callback: Callback for progress updates

        Returns:
            Chunks with embeddings added

        """
        if not chunks:
            return chunks

        logger.info(f"Generating embeddings for {len(chunks)} chunks")

        # Process chunks in batches
        embedded_chunks: list[DocumentChunk] = []
        total_batches = (len(chunks) + self.batch_size - 1) // self.batch_size

        for i in range(0, len(chunks), self.batch_size):
            batch_chunks = chunks[i : i + self.batch_size]
            batch_result = await self._process_batch_chunks(batch_chunks)
            embedded_chunks.extend(batch_result)

            # Progress update
            current_batch = (i // self.batch_size) + 1
            if progress_callback:
                progress_callback(current_batch, total_batches)

            logger.info(f"Processed batch {current_batch}/{total_batches}")

        logger.info(f"Generated embeddings for {len(embedded_chunks)} chunks")
        return embedded_chunks

    async def _process_batch_chunks(
        self,
        batch_chunks: list[DocumentChunk],
    ) -> list[DocumentChunk]:
        """Process a batch of chunks and add embeddings.

        Args:
            batch_chunks: Chunks to process

        Returns:
            Chunks with embeddings

        """
        batch_texts = [chunk.content for chunk in batch_chunks]
        embedded_chunks: list[DocumentChunk] = []

        try:
            embeddings = await self.generate_embeddings_batch(batch_texts)

            for chunk, embedding in zip(batch_chunks, embeddings, strict=True):
                embedded_chunk = DocumentChunk(
                    content=chunk.content,
                    index=chunk.index,
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                    metadata={
                        **chunk.metadata,
                        "embedding_model": self.model,
                        "embedding_generated_at": datetime.now(tz=UTC).isoformat(),
                    },
                    token_count=chunk.token_count,
                )
                embedded_chunk.embedding = embedding
                embedded_chunks.append(embedded_chunk)
        except (RateLimitError, APIError) as e:
            logger.exception("Failed to process batch")
            for chunk in batch_chunks:
                chunk.metadata.update({
                    "embedding_error": str(e),
                    "embedding_generated_at": datetime.now(tz=UTC).isoformat(),
                })
                chunk.embedding = [0.0] * self.config["dimensions"]
                embedded_chunks.append(chunk)

        return embedded_chunks

    async def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a search query.

        Args:
            query: Search query

        Returns:
            Query embedding

        """
        return await self.generate_embedding(query)

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings for this model."""
        return self.config["dimensions"]


# Cache for embeddings
class EmbeddingCache:

    """Simple in-memory cache for embeddings."""

    def __init__(self, max_size: int = 1000) -> None:
        """Initialize cache."""
        self.cache: dict[str, list[float]] = {}
        self.access_times: dict[str, datetime] = {}
        self.max_size = max_size

    def get(self, text: str) -> list[float] | None:
        """Get embedding from cache."""
        text_hash = self._hash_text(text)
        if text_hash in self.cache:
            self.access_times[text_hash] = datetime.now(tz=UTC)
            return self.cache[text_hash]
        return None

    def put(self, text: str, embedding: list[float]) -> None:
        """Store embedding in cache."""
        text_hash = self._hash_text(text)

        # Evict oldest entries if cache is full
        if len(self.cache) >= self.max_size:
            oldest_key = min(self.access_times.keys(), key=lambda k: self.access_times[k])
            del self.cache[oldest_key]
            del self.access_times[oldest_key]

        self.cache[text_hash] = embedding
        self.access_times[text_hash] = datetime.now(tz=UTC)

    def _hash_text(self, text: str) -> str:
        """Generate hash for text."""
        return hashlib.md5(text.encode()).hexdigest()  # noqa: S324


# Factory function
def create_embedder(
    model: str | None = None,
    *,
    use_cache: bool = True,
    **kwargs: Any,  # noqa: ANN401
) -> EmbeddingGenerator:
    """Create embedding generator with optional caching.

    Args:
        model: Embedding model to use
        use_cache: Whether to use caching
        **kwargs: Additional arguments for EmbeddingGenerator

    Returns:
        EmbeddingGenerator instance

    """
    embedder = EmbeddingGenerator(model=model, **kwargs)

    if use_cache:
        # Add caching capability
        cache = EmbeddingCache()
        original_generate = embedder.generate_embedding

        async def cached_generate(text: str) -> list[float]:
            cached = cache.get(text)
            if cached is not None:
                return cached

            embedding = await original_generate(text)
            cache.put(text, embedding)
            return embedding

        embedder.generate_embedding = cached_generate  # type: ignore[method-assign]

    return embedder
