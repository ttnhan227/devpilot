"""VectorStore protocol, pure-Python InMemoryVectorStore, and PostgreSQL PgVectorStore."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol

import psycopg

from app.retrieval.chunker import DocumentChunk


@dataclass(frozen=True)
class EmbeddedChunk:
    """A DocumentChunk paired with its embedding vector."""

    chunk: DocumentChunk
    embedding: list[float]


@dataclass(frozen=True)
class RetrievedChunk:
    """A ranked chunk returned from a similarity search."""

    source_path: str
    chunk_index: int
    start_line: int
    end_line: int
    content: str
    score: float


class VectorStore(Protocol):
    """Storage interface for indexing and searching embedded document chunks."""

    def ensure_schema(self) -> None:
        """Create required extensions, tables, or indexes if they do not exist."""
        ...

    def upsert_chunks(self, items: Sequence[EmbeddedChunk]) -> int:
        """Insert or update embedded chunks idempotently and return the count processed."""
        ...

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Return up to top_k chunks ordered by descending cosine similarity."""
        ...


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] for two equal-length vectors."""
    if not a or len(a) != len(b):
        raise ValueError("Vectors must be non-empty and have matching dimensions.")

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def format_pgvector(embedding: Sequence[float]) -> str:
    """Format a Python float sequence as a pgvector literal string '[x,y,z]'."""
    if not embedding:
        raise ValueError("Embedding vector must not be empty.")
    return "[" + ",".join(f"{float(value):.8g}" for value in embedding) + "]"


class InMemoryVectorStore:
    """Pure-Python cosine-similarity vector store for tests and zero-DB local runs."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, int], EmbeddedChunk] = {}

    def ensure_schema(self) -> None:
        """No schema setup is required for the in-memory store."""

    def upsert_chunks(self, items: Sequence[EmbeddedChunk]) -> int:
        """Idempotently store chunks keyed by (source_path, chunk_index)."""
        for item in items:
            key = (item.chunk.source_path, item.chunk.chunk_index)
            self._records[key] = item
        return len(items)

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Rank stored chunks by descending cosine similarity and return top_k."""
        if top_k <= 0 or not self._records:
            return []

        scored: list[RetrievedChunk] = []
        for item in self._records.values():
            score = cosine_similarity(query_embedding, item.embedding)
            scored.append(
                RetrievedChunk(
                    source_path=item.chunk.source_path,
                    chunk_index=item.chunk.chunk_index,
                    start_line=item.chunk.start_line,
                    end_line=item.chunk.end_line,
                    content=item.chunk.content,
                    score=score,
                )
            )

        scored.sort(key=lambda c: (-c.score, c.source_path, c.chunk_index))
        return scored[:top_k]


CREATE_EXTENSION_SQL = "CREATE EXTENSION IF NOT EXISTS vector;"

UPSERT_CHUNK_SQL = """
INSERT INTO document_chunks (
    source_path,
    chunk_index,
    start_line,
    end_line,
    content,
    content_hash,
    embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (source_path, chunk_index) DO UPDATE SET
    start_line = EXCLUDED.start_line,
    end_line = EXCLUDED.end_line,
    content = EXCLUDED.content,
    content_hash = EXCLUDED.content_hash,
    embedding = EXCLUDED.embedding;
""".strip()

SEARCH_CHUNKS_SQL = """
SELECT
    source_path,
    chunk_index,
    start_line,
    end_line,
    content,
    1 - (embedding <=> %s::vector) AS score
FROM document_chunks
ORDER BY embedding <=> %s::vector
LIMIT %s;
""".strip()


class PgVectorStore:
    """PostgreSQL + pgvector VectorStore backed by psycopg v3."""

    def __init__(
        self,
        database_url: str,
        dimensions: int = 768,
        connection_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if not isinstance(dimensions, int) or dimensions <= 0:
            raise ValueError("dimensions must be a positive integer.")
        self.database_url = database_url
        self.dimensions = dimensions
        self._connect = connection_factory or psycopg.connect

    def _create_table_sql(self) -> str:
        return f"""
CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    source_path TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding vector({self.dimensions}) NOT NULL,
    UNIQUE (source_path, chunk_index)
);
""".strip()

    def ensure_schema(self) -> None:
        """Create the pgvector extension and document_chunks table if missing."""
        with self._connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(CREATE_EXTENSION_SQL)
                cur.execute(self._create_table_sql())
            conn.commit()

    def upsert_chunks(self, items: Sequence[EmbeddedChunk]) -> int:
        """Idempotently upsert embedded chunks using ON CONFLICT (source_path, chunk_index)."""
        if not items:
            return 0

        params = [
            (
                item.chunk.source_path,
                item.chunk.chunk_index,
                item.chunk.start_line,
                item.chunk.end_line,
                item.chunk.content,
                item.chunk.content_hash,
                format_pgvector(item.embedding),
            )
            for item in items
        ]

        with self._connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.executemany(UPSERT_CHUNK_SQL, params)
            conn.commit()
        return len(items)

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        """Search document_chunks using pgvector cosine distance (<=>)."""
        if top_k <= 0:
            return []

        vector_literal = format_pgvector(query_embedding)
        with self._connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(SEARCH_CHUNKS_SQL, (vector_literal, vector_literal, top_k))
                rows = cur.fetchall()

        return [
            RetrievedChunk(
                source_path=str(row[0]),
                chunk_index=int(row[1]),
                start_line=int(row[2]),
                end_line=int(row[3]),
                content=str(row[4]),
                score=float(row[5]),
            )
            for row in rows
        ]
