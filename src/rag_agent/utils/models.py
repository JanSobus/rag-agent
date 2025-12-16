"""Pydantic models for RAG agent."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator


# Ingestion Models
class IngestionConfig(BaseModel):

    """Configuration for document ingestion."""

    chunk_size: int = Field(default=1000, ge=100, le=5000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    max_chunk_size: int = Field(default=2000, ge=500, le=10000)
    use_semantic_chunking: bool = True


class IngestionResult(BaseModel):

    """Result of document ingestion."""

    document_id: str
    title: str
    chunks_created: int
    processing_time_ms: float
    errors: list[str] = Field(default_factory=list)


# Chunking Models
class ChunkingConfig(BaseModel):

    """Configuration for document chunking."""

    chunk_size: int = Field(default=1000, description="Target characters per chunk")
    chunk_overlap: int = Field(default=200, description="Character overlap between chunks")
    max_chunk_size: int = Field(default=2000, description="Maximum chunk size")
    min_chunk_size: int = Field(default=100, ge=1, description="Minimum chunk size")
    use_semantic_splitting: bool = Field(default=True, description="Use HybridChunker")
    preserve_structure: bool = Field(default=True, description="Preserve document structure")
    max_tokens: int = Field(default=512, description="Maximum tokens for embedding models")

    @model_validator(mode="after")
    def validate_overlap(self) -> ChunkingConfig:
        """Ensure overlap is less than chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            msg = "Chunk overlap must be less than chunk size"
            raise ValueError(msg)
        return self


class DocumentChunk(BaseModel):

    """Represents a document chunk with optional embedding."""

    content: str
    index: int
    start_char: int
    end_char: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    token_count: int | None = None
    embedding: list[float] | None = None

    @model_validator(mode="after")
    def estimate_token_count(self) -> DocumentChunk:
        """Estimate token count if not provided."""
        if self.token_count is None:
            # Rough estimation: ~4 characters per token
            self.token_count = len(self.content) // 4
        return self

# RAG Agent Output Models
class Source(BaseModel):

    """A source document used in the RAG response."""

    document_title: str = Field(description="Title of the source document")
    snippet: str = Field(description="Relevant excerpt from the document")


class RAGResponse(BaseModel):

    """Structured response from the RAG agent with answer and sources."""

    answer: str = Field(description="The complete answer to the user's question")
    sources: list[Source] = Field(
        default_factory=list,
        description="Sources from the knowledge base used to construct the answer.",
    )
