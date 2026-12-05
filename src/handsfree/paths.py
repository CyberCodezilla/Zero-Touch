"""Application root and resource path resolution (supports source and PyInstaller --onedir)."""

from __future__ import annotations

from pathlib import Path
import sys


def get_app_root() -> Path:
    """Return directory holding external config.yaml, profiles/, models/, and logs/.

    When running as a frozen PyInstaller --onedir executable (`HandsFreeControl.exe`),
    user-editable files reside directly beside the executable rather than inside `_internal/`.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path.cwd()


def resolve_app_path(path: str | Path, app_root: Path | None = None) -> Path:
    """Resolve relative paths against app_root while preserving explicit absolute paths."""
    p = Path(path)
    if p.is_absolute():
        return p
    root = app_root if app_root is not None else get_app_root()
    return root / p
