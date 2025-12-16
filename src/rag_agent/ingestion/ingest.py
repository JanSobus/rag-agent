"""Main ingestion script for processing documents into vector DB."""

from __future__ import annotations

# Load environment variables BEFORE importing modules that need them
from dotenv import load_dotenv

load_dotenv()

import argparse
import asyncio
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

import yaml
from docling.document_converter import DocumentConverter

from rag_agent.ingestion.chunker import create_chunker
from rag_agent.ingestion.embedder import create_embedder
from rag_agent.utils.db_utils import close_database, db_pool, initialize_database
from rag_agent.utils.models import ChunkingConfig, DocumentChunk, IngestionConfig, IngestionResult
from rag_agent.utils.providers import get_embedding_model

logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:

    """Pipeline for ingesting documents into vector DB and knowledge graph."""

    def __init__(
        self,
        config: IngestionConfig,
        documents_folder: str = "documents",
        *,
        clean_before_ingest: bool = True,
    ) -> None:
        """Initialize ingestion pipeline.

        Args:
            config: Ingestion configuration
            documents_folder: Folder containing markdown documents
            clean_before_ingest: Whether to clean existing data before ingestion (default: True)

        """
        self.config = config
        self.documents_folder = documents_folder
        self.clean_before_ingest = clean_before_ingest

        # Initialize components
        self.chunker_config = ChunkingConfig(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            max_chunk_size=config.max_chunk_size,
            use_semantic_splitting=config.use_semantic_chunking,
        )

        self.chunker = create_chunker(self.chunker_config)
        self.embedder = create_embedder(model=get_embedding_model())

        self._initialized = False

    async def initialize(self) -> None:
        """Initialize database connections."""
        if self._initialized:
            return

        logger.info("Initializing ingestion pipeline...")

        # Initialize database connections
        await initialize_database()

        self._initialized = True
        logger.info("Ingestion pipeline initialized")

    async def close(self) -> None:
        """Close database connections."""
        if self._initialized:
            await close_database()
            self._initialized = False

    async def ingest_documents(
        self,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[IngestionResult]:
        """Ingest all documents from the documents folder.

        Args:
            progress_callback: Callback for progress updates

        Returns:
            list of ingestion results

        """
        if not self._initialized:
            await self.initialize()

        # Clean existing data if requested
        if self.clean_before_ingest:
            await self._clean_databases()

        # Find all supported document files
        document_files = self._find_document_files()

        if not document_files:
            logger.warning(f"No supported document files found in {self.documents_folder}")
            return []

        logger.info(f"Found {len(document_files)} document files to process")

        results = []

        for i, file_path in enumerate(document_files):
            result = await self._process_file(file_path, i, len(document_files), progress_callback)
            results.append(result)

        # Log summary
        total_chunks = sum(r.chunks_created for r in results)
        total_errors = sum(len(r.errors) for r in results)

        logger.info(f"Ingestion complete: {len(results)} documents, {total_chunks} chunks, {total_errors} errors")

        return results

    async def _process_file(
        self,
        file_path: str,
        index: int,
        total: int,
        progress_callback: Callable[[int, int], None] | None,
    ) -> IngestionResult:
        """Process a single file with error handling.

        Args:
            file_path: Path to the file
            index: Current file index
            total: Total number of files
            progress_callback: Progress callback

        Returns:
            Ingestion result

        """
        try:
            logger.info(f"Processing file {index + 1}/{total}: {file_path}")
            result = await self._ingest_single_document(file_path)
            if progress_callback:
                progress_callback(index + 1, total)
        except (OSError, ValueError) as e:
            logger.exception(f"Failed to process {file_path}")
            return IngestionResult(
                document_id="",
                title=Path(file_path).name,
                chunks_created=0,
                processing_time_ms=0,
                errors=[str(e)],
            )
        else:
            return result

    async def _ingest_single_document(self, file_path: str) -> IngestionResult:
        """Ingest a single document.

        Args:
            file_path: Path to the document file

        Returns:
            Ingestion result

        """
        start_time = datetime.now(tz=UTC)

        # Read document (returns tuple: content, docling_doc)
        document_content, docling_doc = self._read_document(file_path)
        document_title = self._extract_title(document_content, file_path)
        document_source = str(Path(file_path).relative_to(self.documents_folder))

        # Extract metadata from content
        document_metadata = self._extract_document_metadata(document_content, file_path)

        logger.info(f"Processing document: {document_title}")

        # Chunk the document - pass DoclingDocument for HybridChunker
        chunks = await self.chunker.chunk_document(
            content=document_content,
            title=document_title,
            source=document_source,
            metadata=document_metadata,
            docling_doc=docling_doc,  # Pass DoclingDocument for HybridChunker
        )

        if not chunks:
            logger.warning(f"No chunks created for {document_title}")
            return IngestionResult(
                document_id="",
                title=document_title,
                chunks_created=0,
                processing_time_ms=(datetime.now(tz=UTC) - start_time).total_seconds() * 1000,
                errors=["No chunks created"],
            )

        logger.info(f"Created {len(chunks)} chunks")

        # Generate embeddings
        embedded_chunks = await self.embedder.embed_chunks(chunks)
        logger.info(f"Generated embeddings for {len(embedded_chunks)} chunks")

        # Save to PostgreSQL
        document_id = await self._save_to_postgres(
            document_title,
            document_source,
            document_content,
            embedded_chunks,
            document_metadata,
        )

        logger.info(f"Saved document to PostgreSQL with ID: {document_id}")

        # Calculate processing time
        processing_time = (datetime.now(tz=UTC) - start_time).total_seconds() * 1000

        return IngestionResult(
            document_id=document_id,
            title=document_title,
            chunks_created=len(chunks),
            processing_time_ms=processing_time,
            errors=[],
        )

    def _find_document_files(self) -> list[str]:
        """Find all supported document files in the documents folder."""
        folder = Path(self.documents_folder)
        if not folder.exists():
            logger.error(f"Documents folder not found: {self.documents_folder}")
            return []

        # Supported file patterns - Docling + text formats
        patterns = [
            "*.md", "*.markdown", "*.txt",  # Text formats
            "*.pdf",  # PDF
            "*.docx", "*.doc",  # Word
            "*.pptx", "*.ppt",  # PowerPoint
            "*.xlsx", "*.xls",  # Excel
            "*.html", "*.htm",  # HTML

        ]
        files: list[str] = []

        for pattern in patterns:
            files.extend(str(f) for f in folder.rglob(pattern))

        return sorted(files)

    def _read_document(self, file_path: str) -> tuple[str, Any | None]:
        """Read document content from file - supports multiple formats via Docling.

        Returns:
            Tuple of (markdown_content, docling_document)
            docling_document is None for text files and audio files

        """
        path = Path(file_path)
        file_ext = path.suffix.lower()

        try:
            logger.info(f"Converting {file_ext} file using Docling: {path.name}")

            converter = DocumentConverter()
            result = converter.convert(file_path)

            # Export to markdown for consistent processing
            markdown_content = result.document.export_to_markdown()
            logger.info(f"Successfully converted {path.name} to markdown")
        except (OSError, ValueError):
            logger.exception(f"Failed to convert {file_path} with Docling")
            # Fall back to raw text if Docling fails
            logger.warning(f"Falling back to raw text extraction for {file_path}")
            try:
                return (path.read_text(encoding="utf-8"), None)
            except OSError:
                return (f"[Error: Could not read file {path.name}]", None)
        else:
            # Return both markdown and DoclingDocument for HybridChunker
            return (markdown_content, result.document)

    def _extract_title(self, content: str, file_path: str) -> str:
        """Extract title from document content or filename."""
        # Try to find markdown title
        lines = content.split("\n")
        for line in lines[:10]:  # Check first 10 lines
            stripped_line = line.strip()
            if stripped_line.startswith("# "):
                return stripped_line[2:].strip()

        # Fallback to filename
        return Path(file_path).stem

    def _extract_document_metadata(self, content: str, file_path: str) -> dict[str, Any]:
        """Extract metadata from document content."""
        metadata = {
            "file_path": file_path,
            "file_size": len(content),
            "ingestion_date": datetime.now(tz=UTC).isoformat(),
        }

        # Try to extract YAML frontmatter
        if content.startswith("---"):
            try:
                end_marker = content.find("\n---\n", 4)
                if end_marker != -1:
                    frontmatter = content[4:end_marker]
                    yaml_metadata = yaml.safe_load(frontmatter)
                    if isinstance(yaml_metadata, dict):
                        metadata.update(yaml_metadata)
            except ImportError:
                logger.warning("PyYAML not installed, skipping frontmatter extraction")
            except yaml.YAMLError as e:
                logger.warning(f"Failed to parse frontmatter: {e}")

        # Extract some basic metadata from content
        lines = content.split("\n")
        metadata["line_count"] = len(lines)
        metadata["word_count"] = len(content.split())

        return metadata

    async def _save_to_postgres(
        self,
        title: str,
        source: str,
        content: str,
        chunks: list[DocumentChunk],
        metadata: dict[str, Any],
    ) -> str:
        """Save document and chunks to PostgreSQL."""
        async with db_pool.acquire() as conn, conn.transaction():
            # Insert document
            document_result = await conn.fetchrow(
                """
                INSERT INTO documents (title, source, content, metadata)
                VALUES ($1, $2, $3, $4)
                RETURNING id::text
                """,
                title,
                source,
                content,
                json.dumps(metadata),
            )

            document_id = document_result["id"]

            # Insert chunks
            for chunk in chunks:
                # Convert embedding to PostgreSQL vector string format
                embedding_data = None
                if hasattr(chunk, "embedding") and chunk.embedding:
                    # PostgreSQL vector format: '[1.0,2.0,3.0]' (no spaces after commas)
                    embedding_data = "[" + ",".join(map(str, chunk.embedding)) + "]"

                await conn.execute(
                    """
                    INSERT INTO chunks (document_id, content, embedding, chunk_index, metadata, token_count)
                    VALUES ($1::uuid, $2, $3::vector, $4, $5, $6)
                    """,
                    document_id,
                    chunk.content,
                    embedding_data,
                    chunk.index,
                    json.dumps(chunk.metadata),
                    chunk.token_count,
                )

            return document_id

    async def _clean_databases(self) -> None:
        """Clean existing data from databases."""
        logger.warning("Cleaning existing data from databases...")

        # Clean PostgreSQL
        async with db_pool.acquire() as conn, conn.transaction():
            await conn.execute("DELETE FROM chunks")
            await conn.execute("DELETE FROM documents")

        logger.info("Cleaned PostgreSQL database")


async def _async_main() -> None:
    """Run async ingestion pipeline."""
    parser = argparse.ArgumentParser(description="Ingest documents into vector DB")
    parser.add_argument("--documents", "-d", default="documents", help="Documents folder path")
    parser.add_argument("--no-clean", action="store_true", help="Skip cleaning existing data before ingestion (default: cleans automatically)")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Chunk size for splitting documents")
    parser.add_argument("--chunk-overlap", type=int, default=200, help="Chunk overlap size")
    parser.add_argument("--no-semantic", action="store_true", help="Disable semantic chunking")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Configure logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    # Create ingestion configuration
    config = IngestionConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        use_semantic_chunking=not args.no_semantic,
    )

    # Create and run pipeline - clean by default unless --no-clean is specified
    pipeline = DocumentIngestionPipeline(
        config=config,
        documents_folder=args.documents,
        clean_before_ingest=not args.no_clean,
    )

    def progress_callback(current: int, total: int) -> None:
        print(f"Progress: {current}/{total} documents processed")

    try:
        start_time = datetime.now(tz=UTC)

        results = await pipeline.ingest_documents(progress_callback)

        end_time = datetime.now(tz=UTC)
        total_time = (end_time - start_time).total_seconds()

        # Print summary
        print("\n" + "=" * 50)
        print("INGESTION SUMMARY")
        print("=" * 50)
        print(f"Documents processed: {len(results)}")
        print(f"Total chunks created: {sum(r.chunks_created for r in results)}")
        print(f"Total errors: {sum(len(r.errors) for r in results)}")
        print(f"Total processing time: {total_time:.2f} seconds")
        print()

        # Print individual results
        for result in results:
            status = "✓" if not result.errors else "✗"
            print(f"{status} {result.title}: {result.chunks_created} chunks")

            if result.errors:
                for error in result.errors:
                    print(f"  Error: {error}")

    except KeyboardInterrupt:
        print("\nIngestion interrupted by user")
    except (OSError, ValueError) as e:
        logger.exception("Ingestion failed")
        msg = f"Ingestion failed: {e}"
        raise RuntimeError(msg) from e
    finally:
        await pipeline.close()


def main() -> None:
    """Run the document ingestion CLI."""
    asyncio.run(_async_main())


if __name__ == "__main__":
    main()
