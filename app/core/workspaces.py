"""Safe workspace discovery, user-opened folders, and runtime switching."""

from dataclasses import dataclass
from functools import lru_cache
import json
import os
from pathlib import Path

from fastapi import Depends

from app.core.config import Settings, get_settings

_IGNORED_WORKSPACE_NAMES: frozenset[str] = frozenset({"node_modules", "__pycache__"})
_DEFAULT_REGISTRY_PATH = Path.home() / ".devpilot" / "workspaces.json"


class WorkspaceNotAllowedError(Exception):
    """Raised when a requested workspace path escapes allowed boundaries or targets a system root."""


class WorkspaceNotFoundError(Exception):
    """Raised when a requested workspace directory does not exist."""


@dataclass(frozen=True)
class WorkspaceInfo:
    """Metadata for a single selectable workspace directory."""

    name: str
    path: str
    is_git_repo: bool
    active: bool
    custom: bool = False


def _is_blocked_system_dir(candidate: Path) -> bool:
    """Block filesystem roots and sensitive OS system directories from being opened as workspaces."""
    resolved = candidate.resolve(strict=False)
    # Never allow a drive/filesystem root (e.g. C:\ or /)
    if resolved == resolved.parent:
        return True

    norm = str(resolved).replace("\\", "/").rstrip("/").lower()
    blocked_exact_or_prefix = (
        "/etc",
        "/proc",
        "/sys",
        "/dev",
        "/boot",
        "/bin",
        "/sbin",
        "/usr",
        "/var/run",
        "/private/etc",
        "/system",
    )
    if any(norm == b or norm.startswith(b + "/") for b in blocked_exact_or_prefix):
        return True

    if os.name == "nt":
        win_dir = os.environ.get("WINDIR", r"C:\Windows").replace("\\", "/").rstrip("/").lower()
        prog_files = (
            os.environ.get("PROGRAMFILES", r"C:\Program Files")
            .replace("\\", "/")
            .rstrip("/")
            .lower()
        )
        prog_files_x86 = (
            os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")
            .replace("\\", "/")
            .rstrip("/")
            .lower()
        )
        win_blocked = (win_dir, prog_files, prog_files_x86, "c:/windows", "c:/programdata")
        if any(norm == b or norm.startswith(b + "/") for b in win_blocked if b):
            return True

    return False


def pick_folder_native(initial_dir: str | None = None) -> str | None:
    """Open the native OS folder picker dialog and return the chosen path or None if cancelled."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    try:
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
        selected = filedialog.askdirectory(
            title="Open Project Folder — DevPilot",
            initialdir=initial_dir or str(Path.home()),
            mustexist=True,
        )
        return str(selected).strip() if selected else None
    finally:
        root.destroy()


class WorkspaceManager:
    """Tracks the active workspace root, sibling discovery, and user-opened project folders."""

    def __init__(
        self,
        initial_workspace: Path,
        base_dir: Path,
        registry_path: Path | None = None,
    ) -> None:
        self.initial_workspace = initial_workspace.resolve()
        self.base_dir = base_dir.resolve()
        self._active_workspace = self.initial_workspace
        self._registry_path = registry_path
        self._custom_workspaces: set[Path] = set()
        self._load_registry()

    def _load_registry(self) -> None:
        if self._registry_path is None or not self._registry_path.is_file():
            return
        try:
            raw = json.loads(self._registry_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return

        custom_entries: list[str] = []
        saved_active: str | None = None
        if isinstance(raw, list):
            custom_entries = [item for item in raw if isinstance(item, str)]
        elif isinstance(raw, dict):
            raw_custom = raw.get("custom", [])
            if isinstance(raw_custom, list):
                custom_entries = [item for item in raw_custom if isinstance(item, str)]
            if isinstance(raw.get("active"), str) and raw["active"].strip():
                saved_active = raw["active"].strip()

        for item in custom_entries:
            if not item.strip():
                continue
            path = Path(item).resolve(strict=False)
            if path.is_dir() and not _is_blocked_system_dir(path):
                self._custom_workspaces.add(path)

        if saved_active:
            active_path = Path(saved_active).resolve(strict=False)
            if active_path.is_dir() and not _is_blocked_system_dir(active_path):
                in_base_subdir = (
                    active_path.is_relative_to(self.base_dir) and active_path != self.base_dir
                )
                if (
                    in_base_subdir
                    or active_path == self.initial_workspace
                    or active_path in self._custom_workspaces
                ):
                    self._active_workspace = active_path

    def _save_registry(self) -> None:
        if self._registry_path is None:
            return
        try:
            self._registry_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "active": str(self._active_workspace),
                "custom": sorted(str(p) for p in self._custom_workspaces),
            }
            self._registry_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    @property
    def active_workspace(self) -> Path:
        """Return the currently active workspace root path."""
        return self._active_workspace

    def list_workspaces(self) -> list[WorkspaceInfo]:
        """List sibling subdirectories of base_dir plus any user-opened custom workspaces."""
        discovered: dict[Path, bool] = {}
        if self.base_dir.is_dir():
            for entry in self.base_dir.iterdir():
                if not entry.is_dir():
                    continue
                if entry.name.startswith(".") or entry.name in _IGNORED_WORKSPACE_NAMES:
                    continue
                resolved = entry.resolve()
                discovered[resolved] = False

        for custom_path in list(self._custom_workspaces):
            if custom_path.is_dir():
                discovered.setdefault(custom_path, True)
            else:
                self._custom_workspaces.discard(custom_path)

        discovered.setdefault(self._active_workspace, False)

        items = [
            WorkspaceInfo(
                name=path.name,
                path=str(path),
                is_git_repo=(path / ".git").exists(),
                active=(path == self._active_workspace),
                custom=is_custom,
            )
            for path, is_custom in discovered.items()
        ]
        items.sort(key=lambda item: (not item.active, item.name.lower()))
        return items

    def select_workspace(self, path_or_name: str) -> Path:
        """Validate and switch the active workspace to an allowed or registered project directory."""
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
        is_custom = candidate in self._custom_workspaces
        if not (in_base_subdir or is_initial or is_custom):
            raise WorkspaceNotAllowedError(
                f"Workspace '{path_or_name}' is outside allowed base directory '{self.base_dir}'."
            )

        if not candidate.exists() or not candidate.is_dir():
            raise WorkspaceNotFoundError(f"Workspace directory does not exist: {path_or_name}")

        self._active_workspace = candidate
        self._save_registry()
        return candidate

    def open_workspace(self, folder_path: str) -> Path:
        """Register any valid local project folder (blocking OS system roots) and activate it."""
        cleaned = folder_path.strip()
        if not cleaned:
            raise WorkspaceNotFoundError("Folder path must not be blank.")
        if cleaned.startswith(("\\\\", "//")):
            raise WorkspaceNotAllowedError(f"Network/UNC paths are not allowed: {folder_path}")

        raw = Path(cleaned).expanduser()
        if not raw.is_absolute():
            raise WorkspaceNotFoundError(
                "Please provide a full folder path (for example: D:\\projects\\my-app)."
            )

        candidate = raw.resolve(strict=False)
        if _is_blocked_system_dir(candidate):
            raise WorkspaceNotAllowedError(
                f"System or drive root directory cannot be opened as a workspace: {candidate}"
            )
        if not candidate.exists() or not candidate.is_dir():
            raise WorkspaceNotFoundError(f"Folder does not exist: {folder_path}")

        in_base_subdir = candidate.is_relative_to(self.base_dir) and candidate != self.base_dir
        if not in_base_subdir and candidate != self.initial_workspace:
            self._custom_workspaces.add(candidate)

        self._active_workspace = candidate
        self._save_registry()
        return candidate


@lru_cache
def _cached_workspace_manager(initial_workspace: str, base_dir: str) -> WorkspaceManager:
    """Keep WorkspaceManager alive across requests within one server process."""
    return WorkspaceManager(
        initial_workspace=Path(initial_workspace),
        base_dir=Path(base_dir),
        registry_path=_DEFAULT_REGISTRY_PATH,
    )


def get_workspace_manager(
    settings: Settings = Depends(get_settings),
) -> WorkspaceManager:
    """FastAPI dependency returning the process-scoped WorkspaceManager."""
    return _cached_workspace_manager(
        str(settings.resolved_workspace_root),
        str(settings.resolved_workspaces_base_dir),
    )
