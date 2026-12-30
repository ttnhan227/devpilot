"""Sandboxed, read-only developer tools decoupled from MCP transport."""

import fnmatch
import os
from pathlib import Path
import subprocess

from pydantic import BaseModel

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

MAX_READ_LINE_SPAN = 300

_STACK_MANIFEST_MAP: dict[str, str] = {
    "requirements.txt": "Python",
    "pyproject.toml": "Python",
    "package.json": "Node.js / JavaScript / TypeScript",
    "docker-compose.yml": "Docker Compose",
    "docker-compose.yaml": "Docker Compose",
    "dockerfile": "Docker",
    "pubspec.yaml": "Dart / Flutter",
    "pom.xml": "Java / Maven",
    "cargo.toml": "Rust",
    "go.mod": "Go",
}


class ToolSecurityError(Exception):
    """Raised when a tool path escapes workspace_root or targets a sensitive file."""


class FileEntry(BaseModel):
    """Metadata for a single file listed in the workspace."""

    path: str
    size_bytes: int


class ListFilesResult(BaseModel):
    """Structured result returned by WorkspaceToolbox.list_files()."""

    subpath: str
    pattern: str
    total_files: int
    files: list[FileEntry]


class NumberedLine(BaseModel):
    """Single source line paired with its 1-based line number."""

    line_number: int
    text: str


class ReadFileResult(BaseModel):
    """Structured result returned by WorkspaceToolbox.read_file()."""

    path: str
    start_line: int
    end_line: int
    total_lines: int
    truncated: bool
    content: str
    lines: list[NumberedLine]


class SearchMatch(BaseModel):
    """Single matching line returned by WorkspaceToolbox.search_code()."""

    path: str
    line_number: int
    line_text: str


class SearchCodeResult(BaseModel):
    """Structured result returned by WorkspaceToolbox.search_code()."""

    query: str
    subpath: str
    total_matches: int
    truncated: bool
    matches: list[SearchMatch]


class ProjectOverviewResult(BaseModel):
    """Structured summary returned by WorkspaceToolbox.project_overview()."""

    workspace_name: str
    top_level_directories: list[str]
    total_files: int
    file_counts_by_extension: dict[str, int]
    detected_manifests: list[str]
    detected_stacks: list[str]
    git_detected: bool
    git_branch: str | None


class GitDiffResult(BaseModel):
    """Structured read-only git status and diff summary for the active workspace."""

    is_git_repo: bool
    branch: str | None = None
    status_short: str = ""
    diff_stat: str = ""
    diff_patch: str = ""
    truncated: bool = False
    note: str | None = None


_SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "credentials.json",
        "appsettings.development.json",
        "appsettings.production.json",
        "local.settings.json",
        ".npmrc",
        ".pypirc",
        ".netrc",
    }
)
_SENSITIVE_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".ppk", ".p12", ".pfx", ".jks", ".env")


def is_sensitive_path(rel_path: Path) -> bool:
    """Return True if a relative workspace path refers to a secret, ADS, or git internal file."""
    if any(":" in part for part in rel_path.parts):
        return True

    lower_parts = [part.lower() for part in rel_path.parts]
    if ".git" in lower_parts:
        return True

    filename = rel_path.name.lower()
    if filename in _SENSITIVE_FILENAMES:
        return True
    if filename.startswith(".env.") and filename != ".env.example":
        return True
    if filename.startswith("service-account") and filename.endswith(".json"):
        return True
    if filename.endswith(_SENSITIVE_SUFFIXES):
        return True
    return False


def _read_git_branch(workspace_root: Path) -> tuple[bool, str | None]:
    """Read .git/HEAD directly without spawning a subprocess."""
    git_dir = workspace_root / ".git"
    if not git_dir.exists():
        return False, None

    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return True, None

    try:
        head_text = head_file.read_text(encoding="utf-8").strip()
    except OSError:
        return True, None

    if head_text.startswith("ref: refs/heads/"):
        return True, head_text.removeprefix("ref: refs/heads/").strip() or None
    if head_text.startswith("ref: "):
        return True, head_text.removeprefix("ref: ").strip() or None
    return True, head_text[:12] if head_text else None


class WorkspaceToolbox:
    """Deterministic, read-only developer toolbox jailed to a single workspace_root."""

    def __init__(
        self,
        workspace_root: str | Path,
        *,
        max_file_bytes: int = 65536,
        max_search_results: int = 50,
    ) -> None:
        root = Path(workspace_root).resolve()
        if not root.exists() or not root.is_dir():
            raise ValueError(f"Workspace root does not exist: {workspace_root}")
        if max_file_bytes <= 0:
            raise ValueError("max_file_bytes must be greater than 0")
        if max_search_results <= 0:
            raise ValueError("max_search_results must be greater than 0")

        self.workspace_root = root
        self.max_file_bytes = max_file_bytes
        self.max_search_results = max_search_results

    def resolve_safe_path(
        self,
        target_path: str = ".",
        *,
        check_sensitive: bool = True,
    ) -> Path:
        """Resolve a user-supplied path strictly inside workspace_root and block secrets."""
        cleaned = target_path.strip()
        if not cleaned:
            raise ValueError("path must not be blank")

        raw = Path(cleaned)
        if not raw.is_absolute() and ":" in cleaned:
            raise ToolSecurityError(f"Alternate data stream or colon path is blocked: {target_path}")
        if raw.is_absolute():
            resolved = raw.resolve(strict=False)
        else:
            resolved = (self.workspace_root / raw).resolve(strict=False)

        if not resolved.is_relative_to(self.workspace_root):
            raise ToolSecurityError(f"Path escapes workspace root: {target_path}")

        rel_path = resolved.relative_to(self.workspace_root)
        if any(":" in part for part in rel_path.parts):
            raise ToolSecurityError(
                f"Alternate data stream or colon path is blocked: {rel_path.as_posix()}"
            )
        if ".git" in [part.lower() for part in rel_path.parts]:
            raise ToolSecurityError(
                f"Access to git internal path is blocked: {rel_path.as_posix()}"
            )

        if check_sensitive and is_sensitive_path(rel_path):
            raise ToolSecurityError(
                f"Access to sensitive file is blocked: {rel_path.as_posix()}"
            )

        return resolved

    def list_files(
        self,
        subpath: str = ".",
        pattern: str = "*",
    ) -> ListFilesResult:
        """List non-ignored, non-sensitive files under subpath matching pattern."""
        target = self.resolve_safe_path(subpath, check_sensitive=False)
        if not target.exists() or not target.is_dir():
            raise ValueError(f"Directory does not exist: {subpath}")

        entries: list[FileEntry] = []
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(name for name in dirnames if name not in DEFAULT_IGNORED_DIRS)
            current_dir = Path(dirpath)

            for filename in sorted(filenames):
                file_path = current_dir / filename
                try:
                    resolved_file = file_path.resolve(strict=True)
                except OSError:
                    continue

                if not resolved_file.is_relative_to(self.workspace_root):
                    continue

                rel_from_root = file_path.relative_to(self.workspace_root)
                rel_resolved = resolved_file.relative_to(self.workspace_root)
                if is_sensitive_path(rel_from_root) or is_sensitive_path(rel_resolved):
                    continue

                rel_posix = rel_from_root.as_posix()
                if not (fnmatch.fnmatch(filename, pattern) or fnmatch.fnmatch(rel_posix, pattern)):
                    continue

                try:
                    size_bytes = resolved_file.stat().st_size
                except OSError:
                    continue

                entries.append(FileEntry(path=rel_posix, size_bytes=size_bytes))

        return ListFilesResult(
            subpath=subpath,
            pattern=pattern,
            total_files=len(entries),
            files=entries,
        )

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int = 200,
    ) -> ReadFileResult:
        """Read a bounded UTF-8 line range from a safe file inside workspace_root."""
        if start_line < 1:
            raise ValueError("start_line must be >= 1")
        if end_line < start_line:
            raise ValueError("end_line must be >= start_line")
        if end_line - start_line > MAX_READ_LINE_SPAN:
            raise ValueError(f"Requested line span exceeds maximum of {MAX_READ_LINE_SPAN} lines")

        target = self.resolve_safe_path(path, check_sensitive=True)
        if not target.exists() or not target.is_file():
            raise ValueError(f"File does not exist: {path}")

        with target.open("rb") as handle:
            raw = handle.read(self.max_file_bytes + 1)

        if b"\x00" in raw:
            raise ValueError(f"Refusing to read binary file: {path}")

        byte_truncated = len(raw) > self.max_file_bytes
        if byte_truncated:
            text = raw[: self.max_file_bytes].decode("utf-8", errors="ignore")
        else:
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"File is not valid UTF-8 text: {path}") from exc

        all_lines = text.splitlines()
        total_lines = len(all_lines)
        sliced = all_lines[start_line - 1 : end_line]
        actual_end = start_line + len(sliced) - 1 if sliced else start_line - 1
        truncated = byte_truncated or end_line < total_lines

        rel_posix = target.relative_to(self.workspace_root).as_posix()
        numbered = [
            NumberedLine(line_number=start_line + offset, text=line)
            for offset, line in enumerate(sliced)
        ]

        return ReadFileResult(
            path=rel_posix,
            start_line=start_line,
            end_line=actual_end,
            total_lines=total_lines,
            truncated=truncated,
            content="\n".join(sliced),
            lines=numbered,
        )

    def search_code(
        self,
        query: str,
        subpath: str = ".",
        file_glob: str = "*",
        case_sensitive: bool = False,
    ) -> SearchCodeResult:
        """Search UTF-8 workspace files for query up to max_search_results matches."""
        if not query.strip():
            raise ValueError("query must not be blank")

        target = self.resolve_safe_path(subpath, check_sensitive=False)
        if not target.exists():
            raise ValueError(f"Search path does not exist: {subpath}")

        needle = query if case_sensitive else query.lower()
        matches: list[SearchMatch] = []
        truncated = False

        candidate_files: list[Path] = []
        if target.is_file():
            self.resolve_safe_path(subpath, check_sensitive=True)
            candidate_files.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(name for name in dirnames if name not in DEFAULT_IGNORED_DIRS)
                current_dir = Path(dirpath)
                for filename in sorted(filenames):
                    candidate_files.append(current_dir / filename)

        for file_path in candidate_files:
            try:
                resolved_file = file_path.resolve(strict=True)
            except OSError:
                continue

            if not resolved_file.is_relative_to(self.workspace_root):
                continue

            rel_from_root = file_path.relative_to(self.workspace_root)
            rel_resolved = resolved_file.relative_to(self.workspace_root)
            if is_sensitive_path(rel_from_root) or is_sensitive_path(rel_resolved):
                continue

            rel_posix = rel_from_root.as_posix()
            if not (
                fnmatch.fnmatch(file_path.name, file_glob)
                or fnmatch.fnmatch(rel_posix, file_glob)
            ):
                continue

            try:
                if resolved_file.stat().st_size > self.max_file_bytes * 8:
                    continue
                raw = resolved_file.read_bytes()
            except OSError:
                continue

            if b"\x00" in raw:
                continue

            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue

            for line_no, line in enumerate(text.splitlines(), start=1):
                haystack = line if case_sensitive else line.lower()
                if needle in haystack:
                    if len(matches) >= self.max_search_results:
                        truncated = True
                        break
                    matches.append(
                        SearchMatch(
                            path=rel_posix,
                            line_number=line_no,
                            line_text=line,
                        )
                    )
            if truncated:
                break

        return SearchCodeResult(
            query=query,
            subpath=subpath,
            total_matches=len(matches),
            truncated=truncated,
            matches=matches,
        )

    def project_overview(self) -> ProjectOverviewResult:
        """Return a read-only structural summary of workspace_root without shell commands."""
        top_level_dirs = sorted(
            entry.name
            for entry in self.workspace_root.iterdir()
            if entry.is_dir() and entry.name not in DEFAULT_IGNORED_DIRS
        )

        extension_counts: dict[str, int] = {}
        detected_manifests: set[str] = set()
        detected_stacks: set[str] = set()
        total_files = 0

        for dirpath, dirnames, filenames in os.walk(self.workspace_root):
            dirnames[:] = sorted(name for name in dirnames if name not in DEFAULT_IGNORED_DIRS)
            current_dir = Path(dirpath)

            for filename in sorted(filenames):
                file_path = current_dir / filename
                rel_from_root = file_path.relative_to(self.workspace_root)
                if is_sensitive_path(rel_from_root):
                    continue

                total_files += 1
                ext = file_path.suffix.lower() or "(no ext)"
                extension_counts[ext] = extension_counts.get(ext, 0) + 1

                lower_name = filename.lower()
                if lower_name in _STACK_MANIFEST_MAP:
                    detected_manifests.add(rel_from_root.as_posix())
                    detected_stacks.add(_STACK_MANIFEST_MAP[lower_name])
                elif lower_name.endswith(".csproj"):
                    detected_manifests.add(rel_from_root.as_posix())
                    detected_stacks.add(".NET / C#")
                elif lower_name.endswith((".sln", ".slnx")):
                    detected_manifests.add(rel_from_root.as_posix())
                    detected_stacks.add(".NET Solution")

        sorted_extensions = dict(
            sorted(extension_counts.items(), key=lambda item: (-item[1], item[0]))
        )
        git_detected, git_branch = _read_git_branch(self.workspace_root)

        return ProjectOverviewResult(
            workspace_name=self.workspace_root.name,
            top_level_directories=top_level_dirs,
            total_files=total_files,
            file_counts_by_extension=sorted_extensions,
            detected_manifests=sorted(detected_manifests),
            detected_stacks=sorted(detected_stacks),
            git_detected=git_detected,
            git_branch=git_branch,
        )

    def git_status_and_diff(self, max_chars: int = 8000) -> GitDiffResult:
        """Run hardcoded read-only git status/diff commands inside workspace_root (zero shell)."""
        if max_chars <= 0:
            raise ValueError("max_chars must be > 0")
        capped_chars = min(max_chars, 32000)

        git_detected, git_branch = _read_git_branch(self.workspace_root)
        if not git_detected:
            return GitDiffResult(
                is_git_repo=False,
                note="Workspace is not a git repository.",
            )

        def _run_git(args: list[str]) -> str:
            completed = subprocess.run(
                ["git", "-c", "core.fsmonitor=false", "-c", "diff.external=", *args],
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                shell=False,
                check=False,
            )
            return completed.stdout.strip()

        try:
            status_short = _run_git(["status", "--short"])
            diff_stat = _run_git(["diff", "--no-ext-diff", "--stat"])
            raw_diff = _run_git(["diff", "--no-ext-diff"])
        except FileNotFoundError:
            return GitDiffResult(
                is_git_repo=True,
                branch=git_branch,
                note="git executable is not available on PATH.",
            )
        except subprocess.TimeoutExpired:
            return GitDiffResult(
                is_git_repo=True,
                branch=git_branch,
                note="git command timed out after 5s.",
            )

        truncated = len(raw_diff) > capped_chars
        patch = raw_diff[:capped_chars] if truncated else raw_diff
        return GitDiffResult(
            is_git_repo=True,
            branch=git_branch,
            status_short=status_short,
            diff_stat=diff_stat,
            diff_patch=patch,
            truncated=truncated,
        )
