"""Windows UI Automation (UIA) foreground window reader for Voice OS.

Walks the active foreground window's control tree with strict depth, count,
and latency budgets so voice grounding sees live interactive controls without
blocking the desktop or failing on closed transient windows.
"""

from __future__ import annotations

from collections import deque
import ctypes
from dataclasses import dataclass
import sys
import threading
import time
from typing import Any, Protocol

from handsfree.platform.input_injector import InputBackend


# UIA ControlTypeId constants (Win32 UIAutomationClient.h)
UIA_BUTTON = 50000
UIA_CALENDAR = 50001
UIA_CHECKBOX = 50002
UIA_COMBOBOX = 50003
UIA_EDIT = 50004
UIA_HYPERLINK = 50005
UIA_IMAGE = 50006
UIA_LISTITEM = 50007
UIA_LIST = 50008
UIA_MENU = 50009
UIA_MENUBAR = 50010
UIA_MENUITEM = 50011
UIA_PROGRESSBAR = 50012
UIA_RADIOBUTTON = 50013
UIA_SCROLLBAR = 50014
UIA_SLIDER = 50015
UIA_SPINNER = 50016
UIA_STATUSBAR = 50017
UIA_TAB = 50018
UIA_TABITEM = 50019
UIA_TEXT = 50020
UIA_TOOLBAR = 50021
UIA_TOOLTIP = 50022
UIA_TREE = 50023
UIA_TREEITEM = 50024
UIA_CUSTOM = 50025
UIA_GROUP = 50026
UIA_THUMB = 50027
UIA_DATAGRID = 50028
UIA_DATAITEM = 50029
UIA_DOCUMENT = 50030
UIA_SPLITBUTTON = 50031
UIA_WINDOW = 50032
UIA_PANE = 50033
UIA_HEADER = 50034
UIA_HEADERITEM = 50035
UIA_TABLE = 50036

CONTROL_TYPE_NAMES: dict[int, str] = {
    UIA_BUTTON: "Button",
    UIA_CALENDAR: "Calendar",
    UIA_CHECKBOX: "CheckBox",
    UIA_COMBOBOX: "ComboBox",
    UIA_EDIT: "Edit",
    UIA_HYPERLINK: "Hyperlink",
    UIA_IMAGE: "Image",
    UIA_LISTITEM: "ListItem",
    UIA_LIST: "List",
    UIA_MENU: "Menu",
    UIA_MENUBAR: "MenuBar",
    UIA_MENUITEM: "MenuItem",
    UIA_RADIOBUTTON: "RadioButton",
    UIA_SLIDER: "Slider",
    UIA_SPINNER: "Spinner",
    UIA_TABITEM: "TabItem",
    UIA_TEXT: "Text",
    UIA_TREEITEM: "TreeItem",
    UIA_CUSTOM: "Custom",
    UIA_DATAITEM: "DataItem",
    UIA_SPLITBUTTON: "SplitButton",
    UIA_HEADERITEM: "HeaderItem",
}

INTERACTIVE_CONTROL_TYPES: frozenset[int] = frozenset(
    {
        UIA_BUTTON,
        UIA_CHECKBOX,
        UIA_COMBOBOX,
        UIA_EDIT,
        UIA_HYPERLINK,
        UIA_LISTITEM,
        UIA_MENUITEM,
        UIA_RADIOBUTTON,
        UIA_SLIDER,
        UIA_SPINNER,
        UIA_TABITEM,
        UIA_TREEITEM,
        UIA_DATAITEM,
        UIA_SPLITBUTTON,
        UIA_HEADERITEM,
        UIA_CUSTOM,
    }
)

INTERACTIVE_TYPE_NAMES: frozenset[str] = frozenset(
    CONTROL_TYPE_NAMES[cid] for cid in INTERACTIVE_CONTROL_TYPES if cid in CONTROL_TYPE_NAMES
)


@dataclass(frozen=True, slots=True)
class UIElement:
    """Normalized clickable/interactive UI element on screen."""

    element_id: str
    name: str
    control_type: str
    rect: tuple[int, int, int, int]
    center: tuple[int, int]
    enabled: bool = True
    offscreen: bool = False
    has_focus: bool = False
    is_password: bool = False

    @property
    def width(self) -> int:
        return max(0, self.rect[2] - self.rect[0])

    @property
    def height(self) -> int:
        return max(0, self.rect[3] - self.rect[1])


class ScreenElementProviderProtocol(Protocol):
    """Protocol for foreground UI element discovery and invocation."""

    def get_foreground_title(self) -> str:
        ...

    def read_foreground_elements(self, force_refresh: bool = False) -> list[UIElement]:
        ...

    def invoke_or_click(
        self,
        element: UIElement,
        input_backend: InputBackend | None = None,
        button: str = "left",
        count: int = 1,
    ) -> bool:
        ...


def _normalize_label(text: str) -> str:
    cleaned = " ".join((text or "").replace("\r", " ").replace("\n", " ").split())
    if len(cleaned) > 96:
        cleaned = cleaned[:96].rstrip()
    return cleaned


def _get_foreground_hwnd_win32() -> int:
    if sys.platform != "win32":
        return 0
    try:
        return int(ctypes.windll.user32.GetForegroundWindow())
    except Exception:
        return 0


def _get_window_title_win32(hwnd: int) -> str:
    if sys.platform != "win32" or hwnd <= 0:
        return ""
    try:
        user32 = ctypes.windll.user32
        length = int(user32.GetWindowTextLengthW(hwnd))
        if length <= 0:
            return ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return " ".join(buf.value.split())
    except Exception:
        return ""


_SENSITIVE_PROCESSES: frozenset[str] = frozenset({
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "windowsterminal.exe",
    "wt.exe",
    "conhost.exe",
    "mintty.exe",
    "bash.exe",
    "wsl.exe",
    "taskmgr.exe",
    "regedit.exe",
    "consent.exe",
    "credentialuibroker.exe",
})

_SENSITIVE_TITLE_SUBSTRS: tuple[str, ...] = (
    "command prompt",
    "windows powershell",
    "powershell",
    "windows terminal",
    "git bash",
    "anaconda prompt",
    "user account control",
    "windows security",
    "task manager",
    "registry editor",
)


def _get_window_process_info_win32(hwnd: int) -> tuple[str, bool]:
    """Return (lowercase_process_basename, is_elevated_or_protected) for a Win32 HWND."""
    if sys.platform != "win32" or hwnd <= 0:
        return ("", False)
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        advapi32 = ctypes.windll.advapi32
        pid = wintypes.DWORD(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == 0:
            return ("", False)

        process_query_limited = 0x1000
        handle = kernel32.OpenProcess(process_query_limited, False, pid.value)
        if not handle:
            # Error 5 (ERROR_ACCESS_DENIED) indicates an elevated / UIPI-protected target process.
            err = int(ctypes.get_last_error() or kernel32.GetLastError())
            return ("", err == 5)
        try:
            buf_len = wintypes.DWORD(512)
            buf = ctypes.create_unicode_buffer(512)
            proc_name = ""
            if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(buf_len)):
                full_path = buf.value
                proc_name = full_path.rsplit("\\", 1)[-1].lower()

            elevated = False
            token = wintypes.HANDLE()
            token_query = 0x0008
            if advapi32.OpenProcessToken(handle, token_query, ctypes.byref(token)):
                try:
                    elev = wintypes.DWORD(0)
                    ret_len = wintypes.DWORD(0)
                    # TokenElevation = 20
                    if advapi32.GetTokenInformation(token, 20, ctypes.byref(elev), ctypes.sizeof(elev), ctypes.byref(ret_len)):
                        elevated = bool(elev.value)
                finally:
                    kernel32.CloseHandle(token)
            return (proc_name, elevated)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return ("", False)


def _is_sensitive_window_meta(title: str, process_name: str, is_elevated: bool) -> bool:
    if is_elevated:
        return True
    p = (process_name or "").lower().strip()
    if p in _SENSITIVE_PROCESSES:
        return True
    t = (title or "").lower().strip()
    if t == "run":
        return True
    return any(sub in t for sub in _SENSITIVE_TITLE_SUBSTRS)


class WindowsUIAutomationReader:
    """Thread-safe comtypes IUIAutomation foreground element reader."""

    _CLSID_CUIAutomation = "{ff48dba4-60ef-4201-aa87-54103eef594e}"

    def __init__(
        self,
        *,
        max_depth: int = 12,
        max_elements: int = 250,
        walk_budget_ms: float = 40.0,
        cache_ttl_ms: float = 350.0,
    ) -> None:
        self.max_depth = max(1, int(max_depth))
        self.max_elements = max(10, int(max_elements))
        self.walk_budget_ms = max(5.0, float(walk_budget_ms))
        self.cache_ttl_sec = max(0.0, float(cache_ttl_ms) / 1000.0)

        self._tls = threading.local()
        self._cache_lock = threading.Lock()
        self._cache_hwnd: int = 0
        self._cache_ts: float = 0.0
        self._cache_elements: list[UIElement] = []
        self._last_walk_ms: float = 0.0

    @property
    def last_walk_ms(self) -> float:
        return self._last_walk_ms

    def _get_thread_uia(self) -> tuple[Any, Any, Any]:
        """Initialize thread-local COM apartment and IUIAutomation client."""
        if sys.platform != "win32":
            return None, None, None
        client = getattr(self._tls, "uia", None)
        walker = getattr(self._tls, "walker", None)
        uia_mod = getattr(self._tls, "uia_mod", None)
        if client is not None and walker is not None and uia_mod is not None:
            return client, walker, uia_mod

        import comtypes
        import comtypes.client

        try:
            comtypes.CoInitialize()
        except Exception:
            pass

        uia_mod = comtypes.client.GetModule("UIAutomationCore.dll")
        client = comtypes.client.CreateObject(
            self._CLSID_CUIAutomation,
            interface=uia_mod.IUIAutomation,
        )
        walker = client.ControlViewWalker
        self._tls.uia = client
        self._tls.walker = walker
        self._tls.uia_mod = uia_mod
        return client, walker, uia_mod

    def foreground_identity(self) -> tuple[int, str] | None:
        hwnd = _get_foreground_hwnd_win32()
        return (hwnd, _get_window_title_win32(hwnd)) if hwnd else None

    def foreground_security_context(self) -> dict[str, Any]:
        """Inspect active foreground HWND, process privilege, focused role, and password status."""
        hwnd = _get_foreground_hwnd_win32()
        title = _get_window_title_win32(hwnd)
        proc_name, is_elevated = _get_window_process_info_win32(hwnd)
        focused_role = ""
        focused_name = ""
        is_password: bool | None = None
        has_focus = False
        if sys.platform == "win32" and hwnd > 0:
            try:
                client, _, _ = self._get_thread_uia()
                field = client.GetFocusedElement() if client is not None else None
                if field is not None:
                    ctype_id = int(field.CurrentControlType)
                    focused_role = CONTROL_TYPE_NAMES.get(ctype_id, f"Type{ctype_id}")
                    focused_name = _normalize_label(str(field.CurrentName or ""))
                    has_focus = bool(field.CurrentHasKeyboardFocus)
                    pwd_val = field.GetCurrentPropertyValueEx(30019, True)
                    if pwd_val is True:
                        is_password = True
                    elif pwd_val is False:
                        is_password = False
            except Exception:
                pass
        sensitive = _is_sensitive_window_meta(title, proc_name, is_elevated) or (is_password is True)
        return {
            "hwnd": hwnd,
            "title": title,
            "process_name": proc_name,
            "is_elevated": is_elevated,
            "focused_role": focused_role,
            "focused_name": focused_name,
            "has_focus": has_focus,
            "is_password": is_password,
            "sensitive_surface": sensitive,
        }

    def dictation_target(self) -> tuple[int, tuple[int, ...]] | None:
        """Identify a focused non-sensitive edit/document whose provider reports IsPassword == False."""
        try:
            hwnd = _get_foreground_hwnd_win32()
            if not hwnd:
                return None
            title = _get_window_title_win32(hwnd)
            proc_name, is_elevated = _get_window_process_info_win32(hwnd)
            if _is_sensitive_window_meta(title, proc_name, is_elevated):
                return None
            client, _, _ = self._get_thread_uia()
            field = client.GetFocusedElement()
            if field.CurrentControlType not in (UIA_EDIT, UIA_DOCUMENT):
                return None
            # ignoreDefaultValue prevents unsupported properties from appearing safe.
            if field.GetCurrentPropertyValueEx(30019, True) is not False:
                return None
            runtime_id = tuple(field.GetRuntimeId())
            if runtime_id and field.CurrentHasKeyboardFocus and hwnd == _get_foreground_hwnd_win32():
                return hwnd, runtime_id
        except Exception:
            pass
        return None

    def get_foreground_title(self) -> str:
        hwnd = _get_foreground_hwnd_win32()
        return _get_window_title_win32(hwnd)

    def invalidate_cache(self) -> None:
        with self._cache_lock:
            self._cache_hwnd = 0
            self._cache_ts = 0.0
            self._cache_elements = []

    def read_foreground_elements(self, force_refresh: bool = False) -> list[UIElement]:
        """Return interactive UI elements for the active foreground window."""
        if sys.platform != "win32":
            return []

        hwnd = _get_foreground_hwnd_win32()
        if hwnd <= 0:
            return []

        now = time.perf_counter()
        if not force_refresh and self.cache_ttl_sec > 0.0:
            with self._cache_lock:
                if (
                    hwnd == self._cache_hwnd
                    and (now - self._cache_ts) <= self.cache_ttl_sec
                ):
                    return list(self._cache_elements)

        elements = self._walk_hwnd(hwnd)
        self._last_walk_ms = (time.perf_counter() - now) * 1000.0
        with self._cache_lock:
            self._cache_hwnd = hwnd
            self._cache_ts = time.perf_counter()
            self._cache_elements = list(elements)
        return elements

    def _walk_hwnd(self, hwnd: int, *, start_ts: float | None = None) -> list[UIElement]:
        try:
            client, walker, _uia_mod = self._get_thread_uia()
        except Exception:
            return []
        if not client or not walker:
            return []

        try:
            root = client.ElementFromHandle(hwnd)
        except Exception:
            return []
        if not root:
            return []

        deadline = time.perf_counter() + (self.walk_budget_ms / 1000.0)
        # Collect mutable records first so child Text nodes can bubble labels to
        # an interactive ancestor whose own Name property is empty (common in Electron/WebView).
        records: list[dict[str, Any]] = []
        seen_coords: set[tuple[str, int, int]] = set()
        # Stack items: (uia_element, depth, parent_interactive_record_idx_or_None)
        stack: deque[tuple[Any, int, int | None]] = deque([(root, 0, None)])
        visited = 0
        max_visit = max(self.max_elements * 4, 600)

        while stack and len(records) < self.max_elements and visited < max_visit:
            if (visited & 15) == 0 and time.perf_counter() >= deadline:
                break

            node, depth, interactive_parent_idx = stack.popleft()
            if not node:
                continue
            visited += 1

            try:
                ctype_id = int(node.CurrentControlType)
                raw_name = str(node.CurrentName or "")
                is_offscreen = bool(node.CurrentIsOffscreen)
                is_enabled = bool(node.CurrentIsEnabled)
                rect_raw = node.CurrentBoundingRectangle
            except Exception:
                continue

            name = _normalize_label(raw_name)
            left = int(getattr(rect_raw, "left", 0))
            top = int(getattr(rect_raw, "top", 0))
            right = int(getattr(rect_raw, "right", 0))
            bottom = int(getattr(rect_raw, "bottom", 0))
            width = right - left
            height = bottom - top
            has_rect = width >= 4 and height >= 4 and not is_offscreen

            next_parent_idx = interactive_parent_idx
            is_interactive = ctype_id in INTERACTIVE_CONTROL_TYPES

            if depth > 0 and is_interactive and has_rect and is_enabled:
                ctype_name = CONTROL_TYPE_NAMES.get(ctype_id, f"Type{ctype_id}")
                cx = left + width // 2
                cy = top + height // 2
                has_focus = False
                is_pwd = False
                try:
                    has_focus = bool(node.CurrentHasKeyboardFocus)
                except Exception:
                    pass
                if ctype_id in {UIA_EDIT, UIA_COMBOBOX, UIA_DOCUMENT}:
                    try:
                        is_pwd = node.GetCurrentPropertyValueEx(30019, True) is True
                    except Exception:
                        is_pwd = False
                rec_idx = len(records)
                records.append(
                    {
                        "name": name,
                        "control_type": ctype_name,
                        "rect": (left, top, right, bottom),
                        "center": (cx, cy),
                        "enabled": is_enabled,
                        "offscreen": is_offscreen,
                        "has_focus": has_focus,
                        "is_password": is_pwd,
                    }
                )
                next_parent_idx = rec_idx
            elif (
                depth > 0
                and ctype_id == UIA_TEXT
                and name
                and interactive_parent_idx is not None
                and not records[interactive_parent_idx]["name"]
            ):
                # Bubble child StaticText label into empty-named interactive parent.
                records[interactive_parent_idx]["name"] = name

            if depth >= self.max_depth or is_offscreen:
                continue

            try:
                child = walker.GetFirstChildElement(node)
            except Exception:
                child = None

            sibling_count = 0
            while child and sibling_count < 80:
                stack.append((child, depth + 1, next_parent_idx))
                sibling_count += 1
                try:
                    child = walker.GetNextSiblingElement(child)
                except Exception:
                    break

        results: list[UIElement] = []
        for idx, rec in enumerate(records):
            label = rec["name"]
            if not label:
                if rec["control_type"] in {"Edit", "ComboBox", "Document"}:
                    label = f"{rec['control_type']} field"
                else:
                    continue
            cx, cy = rec["center"]
            dedup_key = (label.casefold(), cx // 8, cy // 8)
            if dedup_key in seen_coords:
                continue
            seen_coords.add(dedup_key)
            results.append(
                UIElement(
                    element_id=f"uia-{idx}",
                    name=label,
                    control_type=rec["control_type"],
                    rect=rec["rect"],
                    center=(cx, cy),
                    enabled=rec["enabled"],
                    offscreen=rec["offscreen"],
                    has_focus=bool(rec.get("has_focus", False)),
                    is_password=bool(rec.get("is_password", False)),
                )
            )

        # Sort top-to-bottom in horizontal bands, then left-to-right for readable [1..N] badges.
        results.sort(key=lambda el: (el.rect[1] // 18, el.rect[0], el.name))
        return results

    def invoke_or_click(
        self,
        element: UIElement,
        input_backend: InputBackend | None = None,
        button: str = "left",
        count: int = 1,
    ) -> bool:
        """Click an element's center using InputBackend (avoids modal UIA Invoke deadlocks)."""
        if not element.enabled or element.offscreen:
            return False
        if input_backend is None:
            return False

        cx, cy = element.center
        if element.width <= 0 or element.height <= 0:
            return False

        input_backend.move_to(cx, cy)
        input_backend.click(button=button, count=max(1, int(count)))
        self.invalidate_cache()
        return True
