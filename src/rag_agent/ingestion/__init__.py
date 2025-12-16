"""Ingestion package for processing documents into vector DB."""

from rag_agent.ingestion.chunker import create_chunker
from rag_agent.ingestion.embedder import create_embedder
from rag_agent.utils.models import ChunkingConfig, DocumentChunk

__all__ = [
    "ChunkingConfig",
    "DocumentChunk",
    "create_chunker",
    "create_embedder",
]
