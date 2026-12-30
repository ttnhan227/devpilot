"""Safe workspace discovery and runtime switching bounded to WORKSPACES_BASE_DIR."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fastapi import Depends

from app.core.config import Settings, get_settings

_IGNORED_WORKSPACE_NAMES: frozenset[str] = frozenset({"node_modules", "__pycache__"})


class WorkspaceNotAllowedError(Exception):
    """Raised when a requested workspace path escapes WORKSPACES_BASE_DIR."""


class WorkspaceNotFoundError(Exception):
    """Raised when a requested workspace directory does not exist."""


@dataclass(frozen=True)
class WorkspaceInfo:
    """Metadata for a single selectable workspace directory."""

    name: str
    path: str
    is_git_repo: bool
    active: bool


class WorkspaceManager:
    """Tracks the active workspace root and strictly validates runtime switches."""

    def __init__(self, initial_workspace: Path, base_dir: Path) -> None:
        self.initial_workspace = initial_workspace.resolve()
        self.base_dir = base_dir.resolve()
        self._active_workspace = self.initial_workspace

    @property
    def active_workspace(self) -> Path:
        """Return the currently active workspace root path."""
        return self._active_workspace

    def list_workspaces(self) -> list[WorkspaceInfo]:
        """List immediate non-hidden subdirectories of base_dir plus the active workspace."""
        discovered: dict[Path, Path] = {}
        if self.base_dir.is_dir():
            for entry in self.base_dir.iterdir():
                if not entry.is_dir():
                    continue
                if entry.name.startswith(".") or entry.name in _IGNORED_WORKSPACE_NAMES:
                    continue
                resolved = entry.resolve()
                discovered[resolved] = resolved

        discovered[self._active_workspace] = self._active_workspace

        items = [
            WorkspaceInfo(
                name=path.name,
                path=str(path),
                is_git_repo=(path / ".git").exists(),
                active=(path == self._active_workspace),
            )
            for path in discovered.values()
        ]
        items.sort(key=lambda item: item.name.lower())
        return items

    def select_workspace(self, path_or_name: str) -> Path:
        """Validate and switch the active workspace to an allowed project directory."""
        cleaned = path_or_name.strip()
        if not cleaned:
            raise WorkspaceNotFoundError("Workspace name or path must not be blank.")

        raw = Path(cleaned)
        if raw.is_absolute():
            candidate = raw.resolve(strict=False)
        else:
            candidate = (self.base_dir / raw).resolve(strict=False)

        in_base_subdir = candidate.is_relative_to(self.base_dir) and candidate != self.base_dir
        is_initial = candidate == self.initial_workspace
        if not (in_base_subdir or is_initial):
            raise WorkspaceNotAllowedError(
                f"Workspace '{path_or_name}' is outside allowed base directory '{self.base_dir}'."
            )

        if not candidate.exists() or not candidate.is_dir():
            raise WorkspaceNotFoundError(f"Workspace directory does not exist: {path_or_name}")

        self._active_workspace = candidate
        return candidate


@lru_cache
def _cached_workspace_manager(initial_workspace: str, base_dir: str) -> WorkspaceManager:
    """Keep WorkspaceManager alive across requests within one server process."""
    return WorkspaceManager(
        initial_workspace=Path(initial_workspace),
        base_dir=Path(base_dir),
    )


def get_workspace_manager(
    settings: Settings = Depends(get_settings),
) -> WorkspaceManager:
    """FastAPI dependency returning the process-scoped WorkspaceManager."""
    return _cached_workspace_manager(
        str(settings.resolved_workspace_root),
        str(settings.resolved_workspaces_base_dir),
    )
