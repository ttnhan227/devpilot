"""Day 2 RAG package: chunking, embeddings, vector storage, and FastAPI dependencies."""

from functools import lru_cache

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.retrieval.chunker import (
    ChunkLoadResult,
    DEFAULT_EXTENSIONS,
    DEFAULT_IGNORED_DIRS,
    DocumentChunk,
    chunk_text,
    compute_content_hash,
    load_and_chunk_directory,
)
from app.retrieval.embeddings import (
    EmbeddingClient,
    GeminiEmbeddingClient,
    OpenAICompatibleEmbeddingClient,
)
from app.retrieval.rag_service import RAGService
from app.retrieval.vector_store import (
    EmbeddedChunk,
    InMemoryVectorStore,
    PgVectorStore,
    RetrievedChunk,
    VectorStore,
    cosine_similarity,
    format_pgvector,
)


def get_embedding_client(
    settings: Settings = Depends(get_settings),
) -> EmbeddingClient:
    """Resolve the configured provider into a provider-independent EmbeddingClient."""
    if settings.llm_provider == "gemini":
        return GeminiEmbeddingClient(settings=settings)
    return OpenAICompatibleEmbeddingClient(settings=settings)


@lru_cache
def _cached_vector_store(database_url: str | None, dimensions: int) -> VectorStore:
    """Cache the vector store so InMemoryVectorStore persists across requests locally."""
    if database_url:
        return PgVectorStore(database_url=database_url, dimensions=dimensions)
    return InMemoryVectorStore()


def get_vector_store(
    settings: Settings = Depends(get_settings),
) -> VectorStore:
    """Return PgVectorStore when DATABASE_URL is set, else InMemoryVectorStore."""
    database_url = settings.database_url.strip() if settings.has_database_url else None
    return _cached_vector_store(database_url, settings.embedding_dimensions)


def get_rag_service(
    embedding_client: EmbeddingClient = Depends(get_embedding_client),
    vector_store: VectorStore = Depends(get_vector_store),
    settings: Settings = Depends(get_settings),
) -> RAGService:
    """Construct a RAGService from active FastAPI dependencies."""
    return RAGService(
        embedding_client=embedding_client,
        vector_store=vector_store,
        settings=settings,
    )


__all__ = [
    "ChunkLoadResult",
    "DEFAULT_EXTENSIONS",
    "DEFAULT_IGNORED_DIRS",
    "DocumentChunk",
    "EmbeddedChunk",
    "EmbeddingClient",
    "GeminiEmbeddingClient",
    "InMemoryVectorStore",
    "OpenAICompatibleEmbeddingClient",
    "PgVectorStore",
    "RAGService",
    "RetrievedChunk",
    "VectorStore",
    "chunk_text",
    "compute_content_hash",
    "cosine_similarity",
    "format_pgvector",
    "get_embedding_client",
    "get_rag_service",
    "get_vector_store",
    "load_and_chunk_directory",
]
