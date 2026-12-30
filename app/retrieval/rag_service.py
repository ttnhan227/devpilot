"""RAG orchestration service tying together chunking, embeddings, and vector storage."""

from app.api.schemas import Citation, IngestResponse
from app.core.config import Settings
from app.retrieval.chunker import load_and_chunk_directory
from app.retrieval.embeddings import EmbeddingClient
from app.retrieval.vector_store import EmbeddedChunk, RetrievedChunk, VectorStore


class RAGService:
    """Framework-free service for document ingestion, vector search, and prompt grounding."""

    def __init__(
        self,
        embedding_client: EmbeddingClient,
        vector_store: VectorStore,
        settings: Settings,
    ) -> None:
        self.embedding_client = embedding_client
        self.vector_store = vector_store
        self.settings = settings

    async def ingest_directory(
        self,
        directory: str,
        extensions: list[str] | None = None,
    ) -> IngestResponse:
        """Load, chunk, embed, and idempotently upsert files from a local directory."""
        loaded = load_and_chunk_directory(
            directory,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            extensions=extensions,
        )

        self.vector_store.ensure_schema()

        embedded_items: list[EmbeddedChunk] = []
        for chunk in loaded.chunks:
            vector = await self.embedding_client.embed(chunk.content)
            embedded_items.append(EmbeddedChunk(chunk=chunk, embedding=vector))

        chunks_indexed = self.vector_store.upsert_chunks(embedded_items)
        return IngestResponse(
            files_indexed=loaded.files_indexed,
            chunks_indexed=chunks_indexed,
            skipped_files=loaded.skipped_files,
        )

    async def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return top-K chunks ranked by cosine similarity."""
        limit = top_k if top_k is not None else self.settings.rag_top_k
        query_embedding = await self.embedding_client.embed(query)
        return self.vector_store.search(query_embedding, top_k=limit)

    async def build_grounded_context(
        self,
        question: str,
        existing_context: str | None,
        top_k: int,
    ) -> tuple[str | None, list[Citation]]:
        """Retrieve relevant chunks, format them with citation tags, and return metadata."""
        retrieved = await self.search(question, top_k=top_k)
        if not retrieved:
            return existing_context, []

        sections: list[str] = []
        if existing_context and existing_context.strip():
            sections.append(existing_context.strip())

        chunk_blocks = [
            f"[{chunk.source_path}:{chunk.start_line}-{chunk.end_line}]\n{chunk.content}"
            for chunk in retrieved
        ]
        grounded_block = (
            "Retrieved project excerpts (use these as primary evidence and cite them "
            "using [source_path:start_line-end_line]):\n\n"
            + "\n\n---\n\n".join(chunk_blocks)
        )
        sections.append(grounded_block)

        citations = [
            Citation(
                source_path=chunk.source_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                score=round(chunk.score, 6),
            )
            for chunk in retrieved
        ]
        return "\n\n".join(sections), citations
