"""Windows installed app discovery (Start Menu / AppsFolder) and running-window switcher."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Mapping, Protocol

from handsfree.paths import resolve_app_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AppEntry:
    name: str
    app_id: str
    aliases: tuple[str, ...] = ()
    source: str = "start_apps"  # "shortcut", "system", "start_apps"


@dataclass(frozen=True, slots=True)
class WindowInfo:
    hwnd: int
    title: str


class AppIndexerProtocol(Protocol):
    def find_app(self, query: str) -> AppEntry | None: ...
    def top_app_names(self, limit: int = 20) -> list[str]: ...
    def find_running_window(self, query: str) -> WindowInfo | None: ...
    def launch(self, entry: AppEntry) -> bool: ...
    def focus_window(self, win: WindowInfo) -> bool: ...


_SYSTEM_APPS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Settings": ("ms-settings:", ("settings", "windows settings", "system settings")),
    "File Explorer": ("explorer.exe", ("explorer", "file explorer", "files", "my computer")),
    "Notepad": ("notepad.exe", ("notepad", "notes", "text editor")),
    "Calculator": ("calc.exe", ("calculator", "calc")),
    "Task Manager": ("taskmgr.exe", ("task manager", "processes")),
    "Paint": ("mspaint.exe", ("paint", "ms paint")),
    "Command Prompt": ("cmd.exe", ("terminal", "command prompt", "cmd")),
    "PowerShell": ("powershell.exe", ("powershell", "windows powershell")),
    "Control Panel": ("control.exe", ("control panel",)),
    "Microsoft Edge": ("msedge.exe", ("edge", "browser", "microsoft edge")),
    "Google Chrome": ("chrome.exe", ("chrome", "google chrome")),
    "Visual Studio Code": ("code", ("vs code", "vscode", "visual studio code", "code")),
}


def _normalize(text: str) -> str:
    clean = re.sub(r"[^a-z0-9\s]+", " ", text.lower())
    return " ".join(clean.split())


def _build_aliases(name: str, extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    aliases: set[str] = set()
    norm = _normalize(name)
    if norm:
        aliases.add(norm)
        words = norm.split()
        # Strip trailing edition tokens like "2024", "x64", "desktop"
        trimmed = [w for w in words if not w.isdigit() and w not in {"app", "desktop", "for", "windows"}]
        if trimmed:
            aliases.add(" ".join(trimmed))
        if len(words) >= 2:
            aliases.add("".join(w[0] for w in words))
    for ex in extra:
        ne = _normalize(ex)
        if ne:
            aliases.add(ne)
    return tuple(sorted(aliases))


def _score_name(query_norm: str, candidates: tuple[str, ...]) -> float:
    best = 0.0
    q_tokens = set(query_norm.split())
    for alias in candidates:
        if query_norm == alias:
            return 1.0
        if alias.startswith(query_norm) and len(query_norm) >= 3:
            best = max(best, 0.92)
        if f" {query_norm} " in f" {alias} ":
            best = max(best, 0.88)
        a_tokens = set(alias.split())
        if q_tokens and a_tokens:
            overlap = len(q_tokens & a_tokens) / max(len(q_tokens), len(a_tokens))
            if overlap > 0:
                best = max(best, 0.55 + 0.35 * overlap)
        seq = SequenceMatcher(None, query_norm, alias).ratio()
        best = max(best, seq * 0.90)
    return best


class WindowsAppIndexer:
    """Discovers Start Menu & UWP apps plus active top-level Windows cleanly without UI freezes."""

    def __init__(
        self,
        app_shortcuts: Mapping[str, list[str]] | None = None,
        cache_path: Path = Path("logs/app_index_cache.json"),
    ) -> None:
        self._lock = threading.Lock()
        self._cache_path = resolve_app_path(cache_path)
        self._entries: list[AppEntry] = []
        self._seed_defaults(app_shortcuts or {})
        self._load_cache()

    def _seed_defaults(self, app_shortcuts: Mapping[str, list[str]]) -> None:
        entries: list[AppEntry] = []
        for alias, cmd_list in app_shortcuts.items():
            if cmd_list:
                entries.append(
                    AppEntry(
                        name=alias,
                        app_id=cmd_list[0],
                        aliases=_build_aliases(alias, (cmd_list[0],)),
                        source="shortcut",
                    )
                )
        for name, (target, extra_aliases) in _SYSTEM_APPS.items():
            entries.append(
                AppEntry(
                    name=name,
                    app_id=target,
                    aliases=_build_aliases(name, extra_aliases),
                    source="system",
                )
            )
        with self._lock:
            self._entries = entries

    def _load_cache(self) -> None:
        if not self._cache_path.exists():
            return
        try:
            items = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(items, list):
                self._merge_start_apps(items)
        except Exception:
            pass

    def _merge_start_apps(self, raw_items: list[dict[str, str]]) -> None:
        with self._lock:
            seen = {(_normalize(e.name), e.app_id.lower()) for e in self._entries}
            for row in raw_items:
                name = str(row.get("Name", "")).strip()
                app_id = str(row.get("AppID", "")).strip()
                if not name or not app_id:
                    continue
                key = (_normalize(name), app_id.lower())
                if key in seen:
                    continue
                seen.add(key)
                self._entries.append(
                    AppEntry(
                        name=name,
                        app_id=app_id,
                        aliases=_build_aliases(name),
                        source="start_apps",
                    )
                )

    def refresh_async(self) -> None:
        """Populate full Windows Start Menu + Store AppID index on a background thread."""
        if sys.platform != "win32":
            return

        def _worker() -> None:
            try:
                creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
                proc = subprocess.run(
                    [
                        "powershell",
                        "-NoProfile",
                        "-Command",
                        "Get-StartApps | Select-Object Name,AppID | ConvertTo-Json -Compress",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=10.0,
                    creationflags=creationflags,
                )
                if proc.returncode != 0 or not proc.stdout.strip():
                    return
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if isinstance(parsed, list):
                    self._merge_start_apps(parsed)
                    self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                    self._cache_path.write_text(json.dumps(parsed), encoding="utf-8")
                    logger.info("Indexed %d Start Menu apps for Voice OS.", len(self._entries))
            except Exception as exc:
                logger.debug("App index background scan skipped: %s", exc)

        threading.Thread(target=_worker, name="AppIndexerThread", daemon=True).start()

    def top_app_names(self, limit: int = 20) -> list[str]:
        with self._lock:
            names: list[str] = []
            seen: set[str] = set()
            for e in self._entries:
                if e.name not in seen:
                    seen.add(e.name)
                    names.append(e.name)
                if len(names) >= limit:
                    break
            return names

    def find_app(self, query: str, min_score: float = 0.62) -> AppEntry | None:
        q_norm = _normalize(query)
        if not q_norm:
            return None
        with self._lock:
            candidates = list(self._entries)

        best_entry: AppEntry | None = None
        best_score = 0.0
        for entry in candidates:
            s = _score_name(q_norm, entry.aliases or (_normalize(entry.name),))
            # Slightly prefer explicit shortcuts/system commands on exact ties
            if entry.source == "shortcut":
                s += 0.02
            elif entry.source == "system":
                s += 0.01
            if s > best_score:
                best_score = s
                best_entry = entry

        if best_score < min_score:
            return None
        return best_entry

    def find_app_candidates(
        self,
        query: str,
        min_score: float = 0.62,
        margin: float = 0.12,
        limit: int = 4,
    ) -> list[AppEntry]:
        """Return close-tie installed/shortcut app matches sorted by score for disambiguation."""
        q_norm = _normalize(query)
        if not q_norm:
            return []
        with self._lock:
            candidates = list(self._entries)

        scored: list[tuple[float, AppEntry]] = []
        for entry in candidates:
            aliases = entry.aliases or (_normalize(entry.name),)
            s = _score_name(q_norm, aliases)
            if entry.source == "shortcut":
                s += 0.02
            elif entry.source == "system":
                s += 0.01
            if s >= min_score:
                scored.append((s, entry))
        if not scored:
            return []
        scored.sort(key=lambda pair: -pair[0])
        top_score = scored[0][0]
        # Exact single user shortcut overrides generic ties
        if scored[0][1].source == "shortcut" and top_score >= 1.01 and (len(scored) == 1 or scored[1][1].source != "shortcut"):
            return [scored[0][1]]
        tied = [entry for score, entry in scored if (top_score - score) <= margin]
        return tied[: max(1, int(limit))]

    def launch(self, entry: AppEntry) -> bool:
        try:
            target = entry.app_id
            if sys.platform == "win32":
                if target.endswith(":"):
                    os.startfile(target)  # e.g. ms-settings:
                    return True
                creationflags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                if entry.source == "start_apps" and not Path(target).exists():
                    subprocess.Popen(
                        ["explorer.exe", f"shell:AppsFolder\\{target}"],
                        shell=False,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=creationflags,
                    )
                    return True
                subprocess.Popen(
                    [target],
                    shell=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
                return True
        except Exception as exc:
            logger.warning("Failed launching %s (%s): %s", entry.name, entry.app_id, exc)
        return False

    def list_running_windows(self) -> list[WindowInfo]:
        if sys.platform != "win32":
            return []
        windows: list[WindowInfo] = []
        user32 = ctypes.windll.user32
        WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if title and title not in {"Program Manager", "Hands-Free HUD"}:
                windows.append(WindowInfo(hwnd=int(hwnd), title=title))
            return True

        try:
            user32.EnumWindows(WNDENUMPROC(_enum_cb), 0)
        except Exception:
            pass
        return windows

    def find_running_window(self, query: str, min_score: float = 0.56) -> WindowInfo | None:
        q_norm = _normalize(query)
        if not q_norm:
            return None
        best_win: WindowInfo | None = None
        best_score = 0.0
        for win in self.list_running_windows():
            title_norm = _normalize(win.title)
            s = _score_name(q_norm, (title_norm,))
            if q_norm in title_norm:
                s = max(s, 0.90)
            if s > best_score:
                best_score = s
                best_win = win
        return best_win if best_score >= min_score else None

    def focus_window(self, win: WindowInfo) -> bool:
        if sys.platform != "win32":
            return False
        try:
            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            if user32.IsIconic(win.hwnd):
                user32.ShowWindow(win.hwnd, 9)  # SW_RESTORE
            fg = int(user32.GetForegroundWindow() or 0)
            if fg == win.hwnd:
                return True
            fg_tid = int(user32.GetWindowThreadProcessId(fg, None)) if fg else 0
            cur_tid = int(kernel32.GetCurrentThreadId())
            attached = False
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
            try:
                user32.BringWindowToTop(win.hwnd)
                ok = bool(user32.SetForegroundWindow(win.hwnd))
                if not ok:
                    user32.ShowWindow(win.hwnd, 5)  # SW_SHOW
                    ok = bool(user32.SetForegroundWindow(win.hwnd))
                return ok or int(user32.GetForegroundWindow() or 0) == win.hwnd
            finally:
                if attached:
                    user32.AttachThreadInput(fg_tid, cur_tid, False)
        except Exception as exc:
            logger.debug("Could not focus window %s: %s", win.title, exc)
            return False
