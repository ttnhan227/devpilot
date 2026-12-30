"""Line-aware document loader and overlapping chunker for RAG ingestion."""

from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path

from app.mcp.tools import is_sensitive_path

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        "bin",
        "obj",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".next",
        "target",
        "coverage",
        "vendor",
        ".audit",
        ".scratch",
        "test-results",
    }
)

DEFAULT_IGNORED_FILES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
    }
)

FORBIDDEN_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".env",
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".ppk",
    }
)

DEFAULT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".md",
        ".txt",
        ".py",
        ".ts",
        ".tsx",
        ".cs",
        ".dart",
        ".json",
        ".yaml",
        ".yml",
    }
)

DEFAULT_MAX_FILE_BYTES = 524288


@dataclass(frozen=True)
class DocumentChunk:
    """A single line-bounded chunk of text ready for embedding and indexing."""

    source_path: str
    chunk_index: int
    start_line: int
    end_line: int
    content: str
    content_hash: str


@dataclass(frozen=True)
class ChunkLoadResult:
    """Summary returned after loading and chunking all eligible files in a directory."""

    chunks: list[DocumentChunk]
    files_indexed: int
    skipped_files: int


def compute_content_hash(content: str) -> str:
    """Return a deterministic SHA-256 hex digest for chunk content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _normalize_extensions(extensions: Sequence[str] | None) -> frozenset[str]:
    """Normalize extension strings to lowercase dot-prefixed entries and block secret extensions."""
    if not extensions:
        return DEFAULT_EXTENSIONS
    normalized: set[str] = set()
    for ext in extensions:
        cleaned = ext.strip().lower()
        if not cleaned:
            continue
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        if cleaned in FORBIDDEN_EXTENSIONS:
            raise ValueError(f"Sensitive file extension is not allowed for ingestion: {cleaned}")
        normalized.add(cleaned)
    return frozenset(normalized) if normalized else DEFAULT_EXTENSIONS


def chunk_text(
    source_path: str,
    text: str,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Split UTF-8 text into overlapping, line-aware chunks with exact 1-based line spans."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    lines = text.splitlines()
    if not lines or not text.strip():
        return []

    chunks: list[DocumentChunk] = []
    start_idx = 0
    chunk_index = 0
    total_lines = len(lines)

    while start_idx < total_lines:
        end_idx = start_idx
        current_chars = 0

        # Always include at least one line so oversized single lines still advance.
        while end_idx < total_lines:
            line_len = len(lines[end_idx]) + (1 if end_idx > start_idx else 0)
            if end_idx > start_idx and current_chars + line_len > chunk_size:
                break
            current_chars += line_len
            end_idx += 1

        content = "\n".join(lines[start_idx:end_idx])
        chunks.append(
            DocumentChunk(
                source_path=source_path,
                chunk_index=chunk_index,
                start_line=start_idx + 1,
                end_line=end_idx,
                content=content,
                content_hash=compute_content_hash(content),
            )
        )
        chunk_index += 1

        if end_idx >= total_lines:
            break

        # Walk backward from end_idx to carry trailing lines as overlap while guaranteeing forward progress.
        if chunk_overlap == 0:
            next_start = end_idx
        else:
            overlap_chars = 0
            next_start = end_idx
            while next_start > start_idx + 1:
                candidate_len = len(lines[next_start - 1]) + (
                    1 if next_start < end_idx else 0
                )
                if overlap_chars + candidate_len > chunk_overlap and next_start < end_idx:
                    break
                overlap_chars += candidate_len
                next_start -= 1

        start_idx = next_start

    return chunks


def load_and_chunk_directory(
    directory: str | Path,
    *,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    extensions: Sequence[str] | None = None,
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> ChunkLoadResult:
    """Walk a local directory and chunk all readable, non-sensitive UTF-8 files."""
    root = Path(directory).resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Directory does not exist: {directory}")
    if max_file_bytes <= 0:
        raise ValueError("max_file_bytes must be greater than 0")

    allowed_extensions = _normalize_extensions(extensions)
    all_chunks: list[DocumentChunk] = []
    files_indexed = 0
    skipped_files = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in ignored_dirs)
        current_dir = Path(dirpath)

        for filename in sorted(filenames):
            if filename.lower() in DEFAULT_IGNORED_FILES:
                continue

            file_path = current_dir / filename
            if file_path.suffix.lower() not in allowed_extensions:
                continue

            try:
                resolved = file_path.resolve(strict=True)
            except OSError:
                skipped_files += 1
                continue

            if not resolved.is_relative_to(root):
                skipped_files += 1
                continue

            rel_resolved = resolved.relative_to(root)
            rel_walked = file_path.relative_to(root)
            if is_sensitive_path(rel_resolved) or is_sensitive_path(rel_walked):
                skipped_files += 1
                continue

            try:
                if resolved.stat().st_size > max_file_bytes:
                    skipped_files += 1
                    continue
                raw_bytes = resolved.read_bytes()
            except OSError:
                skipped_files += 1
                continue

            if b"\x00" in raw_bytes:
                skipped_files += 1
                continue

            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                skipped_files += 1
                continue

            if not text.strip():
                skipped_files += 1
                continue

            relative_path = rel_walked.as_posix()
            file_chunks = chunk_text(
                relative_path,
                text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            if not file_chunks:
                skipped_files += 1
                continue

            all_chunks.extend(file_chunks)
            files_indexed += 1

    return ChunkLoadResult(
        chunks=all_chunks,
        files_indexed=files_indexed,
        skipped_files=skipped_files,
    )
