"""VectorStore protocol, pure-Python InMemoryVectorStore, and PostgreSQL PgVectorStore."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol

import psycopg

from app.retrieval.chunker import DocumentChunk

DEFAULT_WORKSPACE_ID = "default"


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
    """Storage interface for workspace-scoped indexing and searching of embedded chunks."""

    def ensure_schema(self) -> None:
        """Create required extensions, tables, or columns if they do not exist."""
        ...

    def upsert_chunks(
        self,
        items: Sequence[EmbeddedChunk],
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> int:
        """Insert or update embedded chunks idempotently and return the count processed."""
        ...

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> list[RetrievedChunk]:
        """Return up to top_k chunks for workspace_id ordered by descending cosine similarity."""
        ...

    def list_chunk_hashes(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> dict[tuple[str, int], str]:
        """Return existing (source_path, chunk_index) -> content_hash pairs for workspace_id."""
        ...

    def delete_stale_chunks(
        self,
        workspace_id: str,
        active_keys: set[tuple[str, int]],
    ) -> int:
        """Delete chunks in workspace_id not present in active_keys and return count removed."""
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
        self._records: dict[tuple[str, str, int], EmbeddedChunk] = {}

    def ensure_schema(self) -> None:
        """No schema setup is required for the in-memory store."""

    def upsert_chunks(
        self,
        items: Sequence[EmbeddedChunk],
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> int:
        """Idempotently store chunks keyed by (workspace_id, source_path, chunk_index)."""
        for item in items:
            key = (workspace_id, item.chunk.source_path, item.chunk.chunk_index)
            self._records[key] = item
        return len(items)

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> list[RetrievedChunk]:
        """Rank stored chunks for workspace_id by descending cosine similarity and return top_k."""
        if top_k <= 0 or not self._records:
            return []

        scored: list[RetrievedChunk] = []
        for (rec_ws, _path, _idx), item in self._records.items():
            if rec_ws != workspace_id:
                continue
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

    def list_chunk_hashes(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> dict[tuple[str, int], str]:
        """Return (source_path, chunk_index) -> content_hash for workspace_id."""
        return {
            (source_path, chunk_index): item.chunk.content_hash
            for (rec_ws, source_path, chunk_index), item in self._records.items()
            if rec_ws == workspace_id
        }

    def delete_stale_chunks(
        self,
        workspace_id: str,
        active_keys: set[tuple[str, int]],
    ) -> int:
        """Remove chunks belonging to workspace_id whose keys are not in active_keys."""
        stale = [
            key
            for key in self._records
            if key[0] == workspace_id and (key[1], key[2]) not in active_keys
        ]
        for key in stale:
            del self._records[key]
        return len(stale)


CREATE_EXTENSION_SQL = "CREATE EXTENSION IF NOT EXISTS vector;"

ADD_WORKSPACE_COLUMN_SQL = (
    "ALTER TABLE document_chunks "
    "ADD COLUMN IF NOT EXISTS workspace_id TEXT NOT NULL DEFAULT 'default';"
)

UPSERT_CHUNK_SQL = """
INSERT INTO document_chunks (
    workspace_id,
    source_path,
    chunk_index,
    start_line,
    end_line,
    content,
    content_hash,
    embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (workspace_id, source_path, chunk_index) DO UPDATE SET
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
WHERE workspace_id = %s
ORDER BY embedding <=> %s::vector
LIMIT %s;
""".strip()

LIST_HASHES_SQL = """
SELECT source_path, chunk_index, content_hash
FROM document_chunks
WHERE workspace_id = %s;
""".strip()

DELETE_WORKSPACE_CHUNKS_SQL = "DELETE FROM document_chunks WHERE workspace_id = %s;"

DELETE_CHUNK_KEY_SQL = (
    "DELETE FROM document_chunks "
    "WHERE workspace_id = %s AND source_path = %s AND chunk_index = %s;"
)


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
        self._schema_ensured = False

    def _create_table_sql(self) -> str:
        return f"""
CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    workspace_id TEXT NOT NULL DEFAULT 'default',
    source_path TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding vector({self.dimensions}) NOT NULL,
    UNIQUE (workspace_id, source_path, chunk_index)
);
""".strip()

    def ensure_schema(self) -> None:
        """Create the pgvector extension, document_chunks table, and workspace_id column if missing."""
        with self._connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(CREATE_EXTENSION_SQL)
                cur.execute(self._create_table_sql())
                cur.execute(ADD_WORKSPACE_COLUMN_SQL)
            conn.commit()
        self._schema_ensured = True

    def upsert_chunks(
        self,
        items: Sequence[EmbeddedChunk],
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> int:
        """Idempotently upsert embedded chunks using ON CONFLICT (workspace_id, source_path, chunk_index)."""
        if not items:
            return 0
        if not self._schema_ensured:
            self.ensure_schema()

        params = [
            (
                workspace_id,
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

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        *,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> list[RetrievedChunk]:
        """Search workspace-scoped document_chunks using pgvector cosine distance (<=>)."""
        if top_k <= 0:
            return []
        if not self._schema_ensured:
            self.ensure_schema()

        vector_literal = format_pgvector(query_embedding)
        with self._connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    SEARCH_CHUNKS_SQL,
                    (vector_literal, workspace_id, vector_literal, top_k),
                )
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

    def list_chunk_hashes(
        self,
        workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> dict[tuple[str, int], str]:
        """Fetch existing (source_path, chunk_index) -> content_hash pairs for workspace_id."""
        if not self._schema_ensured:
            self.ensure_schema()

        with self._connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(LIST_HASHES_SQL, (workspace_id,))
                rows = cur.fetchall()

        return {(str(row[0]), int(row[1])): str(row[2]) for row in rows}

    def delete_stale_chunks(
        self,
        workspace_id: str,
        active_keys: set[tuple[str, int]],
    ) -> int:
        """Delete chunks in workspace_id not present in active_keys."""
        if not self._schema_ensured:
            self.ensure_schema()

        existing = self.list_chunk_hashes(workspace_id)
        if not existing:
            return 0

        if not active_keys:
            with self._connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(DELETE_WORKSPACE_CHUNKS_SQL, (workspace_id,))
                conn.commit()
            return len(existing)

        stale = [key for key in existing if key not in active_keys]
        if not stale:
            return 0

        params = [(workspace_id, source_path, chunk_index) for source_path, chunk_index in stale]
        with self._connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.executemany(DELETE_CHUNK_KEY_SQL, params)
            conn.commit()
        return len(stale)
