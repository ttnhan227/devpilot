"""Fast, deterministic, read-only workspace scanner powering the Bento Command Dashboard."""

import os
from pathlib import Path
import re

from app.api.schemas import (
    WorkspaceFileItem,
    WorkspaceFinding,
    WorkspaceReportResponse,
    WorkspaceRuntimeInfo,
    WorkspaceStats,
)
from app.core.config import Settings
from app.mcp.tools import DEFAULT_IGNORED_DIRS, _read_git_branch, is_sensitive_path

_SOURCE_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".jsx",
        ".cs",
        ".dart",
        ".java",
        ".go",
        ".rs",
        ".cpp",
        ".c",
        ".h",
        ".html",
        ".css",
    }
)
_DOC_EXTENSIONS: frozenset[str] = frozenset({".md", ".rst", ".txt"})
_TODO_PATTERN = re.compile(r"\b(TODO|FIXME|HACK)\b")
_LARGE_FILE_THRESHOLD = 400
_MAX_FILES_TO_SCAN = 250
_MAX_SCAN_BYTES = 131072


def _is_test_path(posix_path: str) -> bool:
    lower = posix_path.lower()
    parts = lower.split("/")
    name = parts[-1]
    return (
        "tests" in parts
        or "test" in parts
        or "__tests__" in parts
        or "e2e" in parts
        or name.startswith("test_")
        or ".test." in name
        or ".spec." in name
        or name.endswith("_test.py")
        or name.endswith("tests.cs")
    )


def _extract_readme_summary(root: Path, workspace_name: str, total_files: int) -> tuple[str, bool]:
    """Extract the first clean prose paragraph from README.md, or return a factual fallback."""
    for candidate in ("README.md", "readme.md", "Readme.md"):
        readme_path = root / candidate
        if readme_path.is_file():
            try:
                text = readme_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                break

            paragraph_lines: list[str] = []
            in_code_fence = False
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if line.startswith("```"):
                    in_code_fence = not in_code_fence
                    continue
                if in_code_fence:
                    continue
                if not line:
                    if paragraph_lines:
                        break
                    continue
                if (
                    line.startswith("#")
                    or line.startswith("![")
                    or line.startswith("[![")
                    or line.startswith("<")
                    or line.startswith("|")
                    or line.startswith("---")
                ):
                    if paragraph_lines:
                        break
                    continue
                paragraph_lines.append(line)

            if paragraph_lines:
                joined = " ".join(paragraph_lines)
                cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", joined)
                cleaned = cleaned.replace("**", "").replace("`", "")
                if len(cleaned) > 320:
                    cleaned = cleaned[:317].rstrip() + "..."
                return cleaned, True
            return f"Workspace '{workspace_name}' ({total_files} indexed files).", True

    return f"Workspace '{workspace_name}' containing {total_files} files (no README.md found).", False


def _read_text_bounded(path: Path, limit: int = _MAX_SCAN_BYTES) -> str | None:
    """Read a UTF-8 file safely up to limit bytes, returning None for binary/unreadable files."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(limit)
    except OSError:
        return None
    if b"\x00" in raw:
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _detect_technologies_and_integrations(
    root: Path,
    file_paths: list[str],
    ext_counts: dict[str, int],
) -> tuple[list[str], list[str]]:
    """Inspect real manifests, filenames, and extensions to identify technologies and tooling."""
    techs: set[str] = set()
    integrations: set[str] = set()
    lower_paths = {p.lower(): p for p in file_paths}

    # Extension-based languages
    if ext_counts.get(".py", 0) > 0:
        techs.add("Python")
    if ext_counts.get(".ts", 0) > 0 or ext_counts.get(".tsx", 0) > 0:
        techs.add("TypeScript")
    if ext_counts.get(".js", 0) > 0 or ext_counts.get(".jsx", 0) > 0:
        techs.add("JavaScript")
    if ext_counts.get(".cs", 0) > 0:
        techs.add(".NET / C#")
    if ext_counts.get(".dart", 0) > 0:
        techs.add("Flutter / Dart")
    if ext_counts.get(".java", 0) > 0:
        techs.add("Java")

    # Manifest inspection
    for rel_lower, rel_orig in lower_paths.items():
        name = rel_lower.rsplit("/", 1)[-1]

        if rel_lower.startswith(".github/workflows/") and name.endswith((".yml", ".yaml")):
            integrations.add("GitHub Actions")

        if name in {"dockerfile", "docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml"}:
            integrations.add("Docker")
            content = _read_text_bounded(root / rel_orig, limit=16384) or ""
            if "pgvector" in content.lower():
                techs.add("PostgreSQL / pgvector")
            elif "postgres" in content.lower():
                techs.add("PostgreSQL")

        if name in {"requirements.txt", "pyproject.toml"}:
            techs.add("Python")
            content = (_read_text_bounded(root / rel_orig, limit=32768) or "").lower()
            if "fastapi" in content:
                techs.add("FastAPI")
            if "pydantic" in content:
                techs.add("Pydantic")
            if "psycopg" in content or "pgvector" in content:
                techs.add("PostgreSQL / pgvector")
            if "mcp" in content:
                techs.add("MCP")
                integrations.add("MCP Server")
            if "pytest" in content:
                integrations.add("Pytest")
            if "playwright" in content:
                techs.add("Playwright")
                integrations.add("Playwright")

        if name == "package.json":
            content = (_read_text_bounded(root / rel_orig, limit=32768) or "").lower()
            if '"react"' in content:
                techs.add("React")
            if '"typescript"' in content:
                techs.add("TypeScript")
            if '"vite"' in content:
                techs.add("Vite")
            if '"vitest"' in content:
                integrations.add("Vitest")
            if '"playwright"' in content or "@playwright/test" in content:
                techs.add("Playwright")
                integrations.add("Playwright")

        if name.endswith(".csproj"):
            techs.add(".NET / C#")
            content = (_read_text_bounded(root / rel_orig, limit=32768) or "").lower()
            if "xunit" in content:
                integrations.add("xUnit")

        if name == "pom.xml":
            techs.add("Java / Spring Boot")
            integrations.add("Maven")

        if name == "pubspec.yaml":
            techs.add("Flutter / Dart")

    if any(p.endswith("mcp/server.py") for p in lower_paths):
        techs.add("MCP")
        integrations.add("MCP Server")

    if any(_is_test_path(p) and p.endswith(".py") for p in file_paths):
        integrations.add("Pytest")

    return sorted(techs), sorted(integrations)


def _select_key_files(entries: list[tuple[str, int]]) -> list[WorkspaceFileItem]:
    """Rank up to 15 important files (README, manifests, entrypoints, core source) for quick browsing."""
    priority_names = {
        "readme.md": 0,
        "requirements.txt": 1,
        "pyproject.toml": 1,
        "package.json": 1,
        "docker-compose.yml": 2,
        "dockerfile": 2,
        ".env.example": 2,
        "main.py": 3,
        "routes.py": 3,
        "schemas.py": 3,
        "config.py": 3,
        "server.py": 4,
        "tools.py": 4,
        "investigator.py": 4,
        "rag_service.py": 4,
        "program.cs": 3,
        "app.tsx": 3,
        "app.jsx": 3,
    }

    def sort_key(item: tuple[str, int]) -> tuple[int, int, str]:
        path, _size = item
        lower = path.lower()
        name = lower.rsplit("/", 1)[-1]
        depth = lower.count("/")
        if name in priority_names:
            return (priority_names[name], depth, lower)
        if lower.startswith(".github/workflows/"):
            return (2, depth, lower)
        if lower.startswith("docs/") and name.endswith(".md"):
            return (5, depth, lower)
        if Path(lower).suffix in _SOURCE_EXTENSIONS and not _is_test_path(lower):
            return (6, depth, lower)
        return (8, depth, lower)

    ranked = sorted(entries, key=sort_key)[:15]
    return [WorkspaceFileItem(path=path, size_bytes=size) for path, size in ranked]


def inspect_workspace(
    workspace_root: Path,
    settings: Settings,
) -> WorkspaceReportResponse:
    """Scan workspace_root deterministically in a single walk (zero LLM or shell calls)."""
    root = Path(workspace_root).resolve()
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Workspace root does not exist: {workspace_root}")

    workspace_name = root.name
    _git_detected, git_branch = _read_git_branch(root)

    entries: list[tuple[str, int]] = []
    file_paths: list[str] = []
    extension_counts: dict[str, int] = {}
    source_files = 0
    test_files = 0
    doc_files = 0
    large_files: list[tuple[int, str]] = []
    todo_hotspots: list[tuple[int, str]] = []
    scanned = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in DEFAULT_IGNORED_DIRS)
        current_dir = Path(dirpath)

        for filename in sorted(filenames):
            file_path = current_dir / filename
            try:
                resolved_file = file_path.resolve(strict=True)
            except OSError:
                continue

            if not resolved_file.is_relative_to(root):
                continue

            rel_walked = file_path.relative_to(root)
            rel_resolved = resolved_file.relative_to(root)
            if is_sensitive_path(rel_walked) or is_sensitive_path(rel_resolved):
                continue

            try:
                size_bytes = resolved_file.stat().st_size
            except OSError:
                continue

            rel_path = rel_walked.as_posix()
            entries.append((rel_path, size_bytes))
            file_paths.append(rel_path)

            ext = file_path.suffix.lower() or "(no ext)"
            extension_counts[ext] = extension_counts.get(ext, 0) + 1

            name_lower = filename.lower()
            is_test = _is_test_path(rel_path)
            if is_test:
                test_files += 1
            elif ext in _DOC_EXTENSIONS and not name_lower.startswith("requirements"):
                doc_files += 1
            elif ext in _SOURCE_EXTENSIONS:
                source_files += 1

            if scanned >= _MAX_FILES_TO_SCAN or (
                ext not in _SOURCE_EXTENSIONS and ext not in _DOC_EXTENSIONS
            ):
                continue

            text = _read_text_bounded(resolved_file)
            if text is None:
                continue
            scanned += 1

            line_count = len(text.splitlines())
            if ext in _SOURCE_EXTENSIONS and not is_test and line_count > _LARGE_FILE_THRESHOLD:
                large_files.append((line_count, rel_path))

            todo_matches = _TODO_PATTERN.findall(text)
            if todo_matches:
                todo_hotspots.append((len(todo_matches), rel_path))

    total_files = len(entries)
    sorted_extensions = dict(
        sorted(extension_counts.items(), key=lambda item: (-item[1], item[0]))
    )

    summary, has_readme = _extract_readme_summary(root, workspace_name, total_files)
    technologies, integrations = _detect_technologies_and_integrations(
        root,
        file_paths,
        sorted_extensions,
    )

    findings: list[WorkspaceFinding] = []
    large_files.sort(key=lambda item: (-item[0], item[1]))
    for line_count, rel_path in large_files[:3]:
        findings.append(
            WorkspaceFinding(
                severity="warning",
                title=f"Large source file ({line_count} lines)",
                detail=f"{rel_path} exceeds {_LARGE_FILE_THRESHOLD} lines and may benefit from modular decomposition.",
                file_path=rel_path,
                suggested_prompt=(
                    f"Read {rel_path} and identify concrete refactoring opportunities to reduce complexity."
                ),
            )
        )

    todo_hotspots.sort(key=lambda item: (-item[0], item[1]))
    for count, rel_path in todo_hotspots[:5]:
        label = "marker" if count == 1 else "markers"
        findings.append(
            WorkspaceFinding(
                severity="info",
                title=f"TODO/FIXME hotspot ({count} {label})",
                detail=f"Found {count} TODO/FIXME/HACK {label} in {rel_path}.",
                file_path=rel_path,
                suggested_prompt=(
                    f"Inspect the TODO/FIXME/HACK comments in {rel_path} and prioritize which need action."
                ),
            )
        )

    if not has_readme:
        findings.append(
            WorkspaceFinding(
                severity="warning",
                title="Missing README.md",
                detail="No top-level README.md was found to document setup and architecture.",
                suggested_prompt=f"Inspect {workspace_name} and draft a concise README outline based on actual code.",
            )
        )

    if "GitHub Actions" not in integrations:
        findings.append(
            WorkspaceFinding(
                severity="info",
                title="No GitHub Actions CI workflow detected",
                detail="No .github/workflows/*.yml pipeline was found in this workspace.",
                suggested_prompt=f"Check how {workspace_name} is built and tested, and propose a minimal CI workflow.",
            )
        )

    if test_files == 0:
        findings.append(
            WorkspaceFinding(
                severity="warning",
                title="No automated tests detected",
                detail="No test files were found under tests/ or matching standard test naming patterns.",
                suggested_prompt=f"Identify the highest-risk modules in {workspace_name} that need unit tests first.",
            )
        )
    elif source_files >= 5 and (test_files / source_files) < 0.15:
        findings.append(
            WorkspaceFinding(
                severity="info",
                title="Low test-to-source file ratio",
                detail=f"Detected {test_files} test file(s) across {source_files} source files.",
                suggested_prompt=f"Audit test coverage gaps in {workspace_name} and suggest prioritized tests.",
            )
        )

    name = workspace_name
    second_prompt = (
        f"Inspect {large_files[0][1]} ({large_files[0][0]} lines) for refactoring opportunities."
        if large_files
        else f"Review the core modules in {name} and explain how responsibilities are separated."
    )
    suggested_prompts = [
        f"Map the architecture and key entry points of {name}.",
        second_prompt,
        f"Check security boundaries, input validation, and error handling in {name}.",
        f"Review test coverage and missing edge cases in {name}.",
    ]

    top_extensions = dict(list(sorted_extensions.items())[:8])
    stats = WorkspaceStats(
        total_files=total_files,
        source_files=source_files,
        test_files=test_files,
        doc_files=doc_files,
        top_extensions=top_extensions,
    )
    runtime = WorkspaceRuntimeInfo(
        provider=settings.llm_provider,
        model=settings.llm_model,
        api_key_configured=settings.has_api_key,
        max_steps=settings.agent_max_steps,
        allowed_tools=(
            sorted(settings.parsed_agent_allowed_tools)
            if settings.parsed_agent_allowed_tools is not None
            else None
        ),
        max_tool_calls_per_run=settings.agent_max_tool_calls_per_run,
    )

    return WorkspaceReportResponse(
        workspace_name=name,
        workspace_path=str(root),
        git_branch=git_branch,
        summary=summary,
        technologies=technologies,
        integrations=integrations,
        stats=stats,
        findings=findings,
        suggested_prompts=suggested_prompts,
        key_files=_select_key_files(entries),
        runtime=runtime,
    )
