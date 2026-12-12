"""Hardened Capability Broker and Policy Authority Layer (Voice OS Section E).

Routes EVERY voice-triggered desktop side effect (app launch, window switch, UI element click,
chat drafting/sending, search fill/submit, hotkeys, keys, literal typing, and YAML commands)
through a single schema-validated, generation-locked, sensitive-surface-checked authority gate
with bound one-use consequential approvals and postcondition observation.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
import re
import threading
import time
from typing import Any, Callable

from handsfree.platform.app_indexer import AppEntry, AppIndexerProtocol, WindowInfo
from handsfree.platform.input_injector import InputBackend
from handsfree.platform.ui_automation import ScreenElementProviderProtocol, UIElement
from handsfree.voice_os.action_catalog import ACTION_BY_ID, ALL_DEFINED_ACTIONS_BY_ID, CATALOG_SCHEMA_VERSION

logger = logging.getLogger(__name__)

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
    "credential",
)

_SENSITIVE_FIELD_RE = re.compile(
    r"\b(?:password|passcode|passphrase|pin\s*code|secret|api\s*key|token|cvv|ssn)\b",
    flags=re.IGNORECASE,
)

# Actions strictly allowed on a sensitive/terminal surface ONLY so users can safely leave it.
_SAFE_SENSITIVE_SURFACE_ACTIONS: frozenset[str] = frozenset({
    "switch_app",
    "switch_window",
    "minimize",
    "show_desktop",
    "open_app",
    "wait_hold",
    "sleep",
    "cancel",
    "cancel_all",
    "hide_numbers",
    "repeat_question",
    "help_actions",
    "voice_mode",
    "hand_mode",
    "face_mode",
})

# Actions that require an explicit bound approval before commit.
CONSEQUENTIAL_ACTIONS: frozenset[str] = frozenset({
    "close_window",
    "press_delete",
    "chat_send",
    "send_action",
})

_SAVE_MODAL_TITLES: tuple[str, ...] = ("save", "want to save", "unsaved", "confirm close", "notepad")
_SAVE_MODAL_LABELS: frozenset[str] = frozenset({"save", "don't save", "dont save", "cancel", "discard"})

_ALLOWED_SAFE_HOTKEYS: frozenset[tuple[str, ...]] = frozenset({
    ("ctrl", "w"),
    ("ctrl", "t"),
    ("ctrl", "shift", "t"),
    ("ctrl", "tab"),
    ("ctrl", "shift", "tab"),
    ("alt", "f4"),
    ("win", "down"),
    ("win", "up"),
    ("win", "left"),
    ("win", "right"),
    ("win", "d"),
    ("alt", "tab"),
    ("ctrl", "home"),
    ("ctrl", "end"),
    ("alt", "left"),
    ("alt", "right"),
    ("ctrl", "="),
    ("ctrl", "-"),
    ("ctrl", "0"),
    ("ctrl", "c"),
    ("ctrl", "v"),
    ("ctrl", "x"),
    ("ctrl", "z"),
    ("ctrl", "y"),
    ("ctrl", "s"),
    ("ctrl", "shift", "s"),
    ("ctrl", "a"),
    ("ctrl", "l"),
    ("ctrl", "f"),
    ("ctrl", "r"),
    ("ctrl", "n"),
    ("ctrl", "e"),
    ("ctrl", "p"),
    ("ctrl", "shift", "p"),
    ("ctrl", "grave"),
    ("ctrl", "slash"),
    ("shift", "alt", "f"),
})

_ALLOWED_SAFE_KEYS: frozenset[str] = frozenset({
    "enter",
    "return",
    "esc",
    "escape",
    "backspace",
    "delete",
    "del",
    "pageup",
    "pagedown",
    "f3",
    "f5",
    "home",
    "end",
    "tab",
    "space",
    "up",
    "down",
    "left",
    "right",
})


@dataclass(frozen=True, slots=True)
class SurfaceSecurityContext:
    """Evaluated sensitivity & UI focus metadata for the active foreground window."""

    hwnd: int
    title: str
    process_name: str = ""
    is_elevated: bool = False
    focused_role: str = ""
    focused_name: str = ""
    has_focus: bool = False
    is_password: bool | None = None
    sensitive_surface: bool = False
    sensitive_reason: str = ""


def assess_foreground_surface(
    screen_reader: ScreenElementProviderProtocol | None,
    *,
    fallback_title: str = "",
) -> SurfaceSecurityContext:
    """Assess whether the current foreground surface permits typing, pasting, or shortcuts."""
    if screen_reader is not None:
        fn = getattr(screen_reader, "foreground_security_context", None)
        if callable(fn):
            ctx = dict(fn() or {})
            title = str(ctx.get("title", "") or fallback_title)
            proc = str(ctx.get("process_name", ""))
            elevated = bool(ctx.get("is_elevated", False))
            f_role = str(ctx.get("focused_role", ""))
            f_name = str(ctx.get("focused_name", ""))
            is_pwd = ctx.get("is_password")
            sensitive = bool(ctx.get("sensitive_surface", False))
            reason = ""
            if elevated:
                sensitive = True
                reason = "elevated_window"
            elif is_pwd is True or _SENSITIVE_FIELD_RE.search(f_name):
                sensitive = True
                reason = "password_field"
            elif _is_title_or_proc_sensitive(title, proc):
                sensitive = True
                reason = "terminal_or_protected_surface"
            return SurfaceSecurityContext(
                hwnd=int(ctx.get("hwnd", 0) or 0),
                title=title,
                process_name=proc,
                is_elevated=elevated,
                focused_role=f_role,
                focused_name=f_name,
                has_focus=bool(ctx.get("has_focus", False)),
                is_password=is_pwd,
                sensitive_surface=sensitive,
                sensitive_reason=reason,
            )

        id_fn = getattr(screen_reader, "foreground_identity", None)
        if callable(id_fn):
            ident = id_fn()
            hwnd = int(ident[0]) if ident else 0
            title = str(ident[1]) if ident else fallback_title
        else:
            hwnd = 0
            title = str(screen_reader.get_foreground_title() or fallback_title)
    else:
        hwnd = 0
        title = fallback_title

    sensitive = _is_title_or_proc_sensitive(title, "")
    return SurfaceSecurityContext(
        hwnd=hwnd,
        title=title,
        sensitive_surface=sensitive,
        sensitive_reason="terminal_or_protected_surface" if sensitive else "",
    )


def _is_title_or_proc_sensitive(title: str, process_name: str) -> bool:
    p = (process_name or "").lower().strip()
    if p in {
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
    }:
        return True
    t = (title or "").lower().strip()
    if t == "run":
        return True
    return any(sub in t for sub in _SENSITIVE_TITLE_SUBSTRS)


@dataclass(slots=True)
class ConsequentialApproval:
    """Single-use, tightly bound approval for external sends, overwrites, closes, or deletes."""

    approval_id: str
    action_id: str
    target_identity: str
    foreground_identity: tuple[int, str] | None
    draft_revision: int
    generation: int
    expires_at: float
    require_trusted_ui: bool = False
    trusted_ui_verified: bool = False
    consumed: bool = False


@dataclass(frozen=True, slots=True)
class ActionProposal:
    """Schema-validated, strictly typed executable intent proposal sent to CapabilityBroker."""

    action_id: str
    operation: str  # launch_app | focus_window | ui_click | hotkey | key | type_text | search_submit | chat_draft | scroll | mouse_click | mouse_down | mouse_up | yaml_spec | no_op
    target_identity: str = ""
    payload_text: str = ""
    object_role: str = ""
    destination: str = ""
    submit: bool = False
    keys: tuple[str, ...] = ()
    key_name: str = ""
    scroll_dx: int = 0
    scroll_dy: int = 0
    mouse_button: str = "left"
    click_count: int = 1
    generation: int = 0
    utterance_id: str | None = None
    step_index: int = 0
    source: str = "voice"
    trusted_origin: bool = True
    context_revision: int = 0
    foreground_identity: tuple[int, str] | None = None
    ui_element: UIElement | None = None
    app_entry: AppEntry | None = None
    window_info: WindowInfo | None = None
    shortcut_cmd: tuple[str, ...] = ()
    draft_revision: int = 0
    schema_version: str = CATALOG_SCHEMA_VERSION
    raw_command_spec: dict[str, Any] | None = None
    approval_id: str | None = None
    trusted_ui_origin: bool = False


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Observed outcome returned by the CapabilityBroker."""

    ok: bool
    outcome: str  # "verified" | "sent_unverified" | "rejected" | "cancelled" | "blocked" | "unknown"
    reason: str
    detail: str
    surface_title: str = ""
    modal_detected: bool = False


@dataclass(slots=True)
class BrokerStats:
    verified: int = 0
    sent_unverified: int = 0
    rejected: int = 0
    cancelled: int = 0
    blocked: int = 0
    unknown: int = 0
    sensitive_blocked: int = 0
    stale_generation_blocked: int = 0
    duplicate_blocked: int = 0
    untrusted_blocked: int = 0
    approval_blocked: int = 0


class CapabilityBroker:
    """Single hardened authorization & execution gate for desktop OS actions."""

    MAX_PAYLOAD_CHARS = 500
    MAX_SCROLL_TICKS = 30
    MAX_CLICKS = 3

    def __init__(
        self,
        *,
        input_backend: InputBackend,
        app_indexer: AppIndexerProtocol | None = None,
        screen_reader: ScreenElementProviderProtocol | None = None,
        get_generation: Callable[[], int] | None = None,
        is_gate_closed: Callable[[], bool] | None = None,
        allowed_yaml_commands: Iterable[str] | Callable[[], Iterable[str]] = (),
        allowed_shortcuts: Callable[[], dict[str, list[str]]] | None = None,
        allowed_launch_cmds: Callable[[], set[tuple[str, ...]]] | None = None,
        require_trusted_ui_for_external_send: bool = False,
    ) -> None:
        self.input = input_backend
        self.app_indexer = app_indexer
        self.screen_reader = screen_reader
        self._get_generation = get_generation or (lambda: 0)
        self._is_gate_closed = is_gate_closed or (lambda: False)
        self._allowed_yaml_commands = allowed_yaml_commands
        self._allowed_shortcuts = allowed_shortcuts or (lambda: {})
        self._allowed_launch_cmds = allowed_launch_cmds or (lambda: set())
        self.require_trusted_ui_for_external_send = bool(require_trusted_ui_for_external_send)

        self._lock = threading.RLock()
        self._seen_steps: deque[tuple[str, int]] = deque(maxlen=256)
        self._approvals: dict[str, ConsequentialApproval] = {}
        self._approval_seq: int = 0
        self.stats = BrokerStats()
        self.audit_log: deque[tuple[str, str, str]] = deque(maxlen=64)  # (action_id, outcome, reason)

    def _fg_identity(self) -> tuple[int, str] | None:
        if self.screen_reader is None:
            return None
        fn = getattr(self.screen_reader, "foreground_identity", None)
        if callable(fn):
            return fn()
        return (0, str(self.screen_reader.get_foreground_title() or ""))

    def _allowed_yaml_set(self) -> set[str]:
        raw = self._allowed_yaml_commands() if callable(self._allowed_yaml_commands) else self._allowed_yaml_commands
        return {" ".join(str(x).lower().split()) for x in raw}

    def issue_approval(
        self,
        *,
        action_id: str,
        target_identity: str,
        foreground_identity: tuple[int, str] | None,
        draft_revision: int,
        generation: int,
        ttl_sec: float,
        now: float,
        require_trusted_ui: bool = False,
    ) -> ConsequentialApproval:
        with self._lock:
            self._approval_seq += 1
            aid = f"apr_{self._approval_seq}_{generation}"
            appr = ConsequentialApproval(
                approval_id=aid,
                action_id=action_id,
                target_identity=target_identity,
                foreground_identity=foreground_identity,
                draft_revision=int(draft_revision),
                generation=int(generation),
                expires_at=float(now) + max(0.5, float(ttl_sec)),
                require_trusted_ui=bool(require_trusted_ui),
            )
            self._approvals[aid] = appr
            if len(self._approvals) > 32:
                oldest = next(iter(self._approvals))
                if oldest != aid:
                    self._approvals.pop(oldest, None)
            return appr

    def invalidate_all_approvals(self) -> None:
        with self._lock:
            self._approvals.clear()

    def _validate_proposal(
        self,
        proposal: ActionProposal,
        surface: SurfaceSecurityContext,
        now: float,
    ) -> ExecutionResult | None:
        if not proposal.trusted_origin:
            self.stats.rejected += 1
            self.stats.untrusted_blocked += 1
            return ExecutionResult(False, "rejected", "untrusted_origin", "Retrieved or page text cannot authorize an action")

        if proposal.schema_version != CATALOG_SCHEMA_VERSION:
            self.stats.rejected += 1
            return ExecutionResult(False, "rejected", "invalid_schema_version", f"Unsupported schema {proposal.schema_version!r}")

        if proposal.action_id != "yaml_command":
            spec = ACTION_BY_ID.get(proposal.action_id)
            if spec is None:
                defined = ALL_DEFINED_ACTIONS_BY_ID.get(proposal.action_id)
                reason = f"unsupported_status_{defined.status}" if defined is not None else "unknown_action_id"
                self.stats.blocked += 1
                return ExecutionResult(False, "blocked", reason, f"Action '{proposal.action_id}' is not enabled", surface.title)
            if spec.status not in {"supported", "adapter_specific"}:
                self.stats.blocked += 1
                return ExecutionResult(False, "blocked", f"action_{spec.status}", f"Action '{proposal.action_id}' is {spec.status}", surface.title)
        else:
            if proposal.target_identity.lower() not in self._allowed_yaml_set():
                self.stats.rejected += 1
                return ExecutionResult(False, "rejected", "unknown_yaml_command", "Unlisted YAML command rejected", surface.title)

        if len(proposal.payload_text) > self.MAX_PAYLOAD_CHARS:
            self.stats.rejected += 1
            return ExecutionResult(False, "rejected", "payload_too_long", "Text payload exceeds 500-character limit", surface.title)

        if any((ord(ch) < 32 and ch not in "\t\n\r") for ch in proposal.payload_text):
            self.stats.rejected += 1
            return ExecutionResult(False, "rejected", "control_chars_rejected", "Control characters are not allowed in typed payloads", surface.title)

        if not (1 <= int(proposal.click_count) <= self.MAX_CLICKS):
            self.stats.rejected += 1
            return ExecutionResult(False, "rejected", "invalid_click_count", "Click count out of range", surface.title)

        if abs(int(proposal.scroll_dx)) > self.MAX_SCROLL_TICKS or abs(int(proposal.scroll_dy)) > self.MAX_SCROLL_TICKS:
            self.stats.rejected += 1
            return ExecutionResult(False, "rejected", "scroll_out_of_range", "Scroll magnitude exceeds safety cap", surface.title)

        if proposal.operation == "hotkey":
            norm_keys = tuple(k.lower().strip() for k in proposal.keys)
            if norm_keys not in _ALLOWED_SAFE_HOTKEYS:
                self.stats.blocked += 1
                return ExecutionResult(False, "blocked", "hotkey_not_allowlisted", f"Hotkey {norm_keys!r} not in allowlist", surface.title)

        if proposal.operation == "key":
            k_low = proposal.key_name.lower().strip()
            if k_low not in _ALLOWED_SAFE_KEYS:
                self.stats.blocked += 1
                return ExecutionResult(False, "blocked", "key_not_allowlisted", f"Key {k_low!r} not in allowlist", surface.title)

        # Validate sensitive / protected surfaces cleanly!
        needs_surface_check = proposal.operation in {"type_text", "search_submit", "chat_draft", "paste", "key"} or (
            proposal.operation == "hotkey" and tuple(k.lower() for k in proposal.keys) in {("ctrl", "v"), ("ctrl", "a"), ("ctrl", "f")}
        )
        if needs_surface_check and surface.sensitive_surface and proposal.action_id not in _SAFE_SENSITIVE_SURFACE_ACTIONS:
            self.stats.blocked += 1
            self.stats.sensitive_blocked += 1
            return ExecutionResult(
                False,
                "blocked",
                surface.sensitive_reason or "blocked_sensitive_surface",
                f"Blocked typing/editing on sensitive surface ({surface.sensitive_reason or surface.title[:28]})",
                surface.title,
            )

        # External send with trusted UI requirement check
        if proposal.action_id in {"chat_send", "send_action"}:
            if not proposal.destination or not proposal.payload_text:
                self.stats.rejected += 1
                return ExecutionResult(False, "rejected", "missing_send_slots", "Recipient and draft required before send", surface.title)
            if not proposal.approval_id:
                self.stats.blocked += 1
                self.stats.approval_blocked += 1
                return ExecutionResult(False, "blocked", "missing_bound_approval", "Separate confirmation required before external send", surface.title)

        if proposal.approval_id is not None:
            appr = self._approvals.get(proposal.approval_id)
            fg_now = self._fg_identity()
            if appr is None or appr.consumed:
                self.stats.blocked += 1
                self.stats.approval_blocked += 1
                return ExecutionResult(False, "blocked", "approval_missing_or_used", "Approval invalid or already consumed", surface.title)
            if (
                appr.action_id != proposal.action_id
                or appr.target_identity != proposal.target_identity
                or appr.draft_revision != proposal.draft_revision
                or appr.generation != self._get_generation()
                or now > appr.expires_at
                or (appr.foreground_identity is not None and fg_now is not None and appr.foreground_identity != fg_now)
            ):
                self.stats.blocked += 1
                self.stats.approval_blocked += 1
                return ExecutionResult(False, "blocked", "stale_or_mismatched_approval", "Target, foreground, draft, or session changed — approval revoked", surface.title)
            need_trusted_ui = bool(
                appr.require_trusted_ui
                or (
                    self.require_trusted_ui_for_external_send
                    and proposal.action_id in {"chat_send", "send_action"}
                )
            )
            if need_trusted_ui and not (appr.trusted_ui_verified or proposal.trusted_ui_origin):
                self.stats.blocked += 1
                self.stats.approval_blocked += 1
                return ExecutionResult(False, "blocked", "trusted_ui_required", "Use the on-screen Confirm button or physical switch for this action", surface.title)

        return None

    def _detect_save_modal(self, pre_title: str) -> bool:
        if self.screen_reader is None:
            return False
        try:
            post_title = str(self.screen_reader.get_foreground_title() or "")
            if post_title and post_title != pre_title and any(t in post_title.lower() for t in _SAVE_MODAL_TITLES):
                return True
            elems = self.screen_reader.read_foreground_elements(force_refresh=True)
            names = {el.name.strip().lower() for el in elems}
            if "save" in names and ("don't save" in names or "dont save" in names):
                return True
        except Exception:
            pass
        return False

    def execute(
        self,
        proposal: ActionProposal,
        *,
        now: float | None = None,
        skip_dedup: bool = False,
    ) -> ExecutionResult:
        """Validate, atomically re-check generation & approvals, execute, and observe outcome."""
        ts = time.perf_counter() if now is None else float(now)
        surface = assess_foreground_surface(
            self.screen_reader,
            fallback_title=proposal.foreground_identity[1] if proposal.foreground_identity else "",
        )

        with self._lock:
            # 1. Immediate generation & gate check BEFORE any side effect
            current_gen = int(self._get_generation())
            if proposal.generation != current_gen:
                self.stats.cancelled += 1
                self.stats.stale_generation_blocked += 1
                res = ExecutionResult(False, "cancelled", "stale_generation", "Action cancelled by hold, pause, or new session generation", surface.title)
                self.audit_log.append((proposal.action_id, res.outcome, res.reason))
                return res

            if self._is_gate_closed() and proposal.action_id not in {"wait_hold", "sleep", "cancel", "cancel_all", "wake", "resume_hold"}:
                self.stats.cancelled += 1
                res = ExecutionResult(False, "cancelled", "dispatch_gate_closed", "Dispatch gate is closed (HELD/PAUSED)", surface.title)
                self.audit_log.append((proposal.action_id, res.outcome, res.reason))
                return res

            # 2. Deduplicate repeated ASR finals
            if proposal.utterance_id and not skip_dedup:
                dedup_key = (proposal.utterance_id, int(proposal.step_index))
                if dedup_key in self._seen_steps:
                    self.stats.rejected += 1
                    self.stats.duplicate_blocked += 1
                    res = ExecutionResult(False, "rejected", "duplicate_step", "Duplicate utterance step ignored", surface.title)
                    self.audit_log.append((proposal.action_id, res.outcome, res.reason))
                    return res

            # 3. Run schema, surface, slot, and approval checks
            denied = self._validate_proposal(proposal, surface, ts)
            if denied is not None:
                self.audit_log.append((proposal.action_id, denied.outcome, denied.reason))
                return denied

            # Record dedup key & consume one-use approval right at commit point
            if proposal.utterance_id and not skip_dedup:
                self._seen_steps.append((proposal.utterance_id, int(proposal.step_index)))
            if proposal.approval_id is not None and proposal.approval_id in self._approvals:
                self._approvals[proposal.approval_id].consumed = True

            # Re-verify generation synchronously right before OS call
            if int(self._get_generation()) != proposal.generation:
                self.stats.cancelled += 1
                self.stats.stale_generation_blocked += 1
                res = ExecutionResult(False, "cancelled", "cancelled_at_commit", "Cancelled right before OS dispatch", surface.title)
                self.audit_log.append((proposal.action_id, res.outcome, res.reason))
                return res

            res = self._dispatch_atomic(proposal, surface)
            if res.outcome == "verified":
                self.stats.verified += 1
            elif res.outcome == "sent_unverified":
                self.stats.sent_unverified += 1
            elif res.outcome == "cancelled":
                self.stats.cancelled += 1
            elif res.outcome == "blocked":
                self.stats.blocked += 1
            elif res.outcome == "rejected":
                self.stats.rejected += 1
            else:
                self.stats.unknown += 1
            self.audit_log.append((proposal.action_id, res.outcome, res.reason))
            return res

    def _dispatch_atomic(
        self,
        proposal: ActionProposal,
        surface: SurfaceSecurityContext,
    ) -> ExecutionResult:
        op = proposal.operation
        pre_fg = self._fg_identity()
        pre_title = surface.title or (pre_fg[1] if pre_fg else "")

        if op == "ui_click" and proposal.ui_element is not None:
            el = proposal.ui_element
            if el.is_password:
                self.stats.sensitive_blocked += 1
                return ExecutionResult(False, "blocked", "password_element", "Blocked clicking password input", pre_title)
            if self.screen_reader is not None:
                ok = self.screen_reader.invoke_or_click(
                    el,
                    input_backend=self.input,
                    button=proposal.mouse_button,
                    count=proposal.click_count,
                )
            else:
                cx, cy = el.center
                self.input.move_to(cx, cy)
                self.input.click(button=proposal.mouse_button, count=proposal.click_count)
                ok = True
            return ExecutionResult(ok, "verified" if ok else "unknown", "clicked" if ok else "click_failed", f"Selected '{el.name[:28]}'", pre_title)

        if op == "launch_app":
            if proposal.app_entry is not None and self.app_indexer is not None:
                ok = self.app_indexer.launch(proposal.app_entry)
                return ExecutionResult(ok, "sent_unverified" if ok else "unknown", "launched" if ok else "launch_failed", f"Launch dispatched: {proposal.app_entry.name}", pre_title)
            if proposal.shortcut_cmd:
                # Validate shortcut command comes from configured profile shortcuts or trusted YAML commands
                allowed = {tuple(str(x) for x in v) for v in self._allowed_shortcuts().values()} | set(self._allowed_launch_cmds())
                if proposal.shortcut_cmd not in allowed:
                    return ExecutionResult(False, "blocked", "unlisted_shortcut_cmd", "Shortcut launch command not in profile config", pre_title)
                ok = self.input.launch_app(list(proposal.shortcut_cmd))
                return ExecutionResult(ok, "sent_unverified" if ok else "unknown", "launched_shortcut" if ok else "launch_failed", f"Launched {proposal.target_identity}", pre_title)
            return ExecutionResult(False, "rejected", "missing_app_entry", "No allowlisted application target", pre_title)

        if op == "focus_window" and proposal.window_info is not None and self.app_indexer is not None:
            ok = self.app_indexer.focus_window(proposal.window_info)
            post_fg = self._fg_identity()
            observed = bool(post_fg and proposal.window_info.title.lower() in post_fg[1].lower())
            outcome = "verified" if (ok and observed) else ("sent_unverified" if ok else "unknown")
            return ExecutionResult(ok, outcome, "focused" if ok else "focus_failed", f"Switched to '{proposal.window_info.title[:28]}'", pre_title)

        if op == "hotkey":
            self.input.hotkey([str(k) for k in proposal.keys])
            if proposal.action_id == "close_window" and self._detect_save_modal(pre_title):
                return ExecutionResult(
                    True,
                    "verified",
                    "unsaved_modal_opened",
                    "Unsaved changes dialog opened — choose Save or Don't Save",
                    pre_title,
                    modal_detected=True,
                )
            post_fg = self._fg_identity()
            changed = bool(post_fg != pre_fg)
            outcome = "verified" if changed else "sent_unverified"
            return ExecutionResult(True, outcome, "hotkey_sent", f"Hotkey {list(proposal.keys)}", pre_title)

        if op == "key":
            self.input.press_key(proposal.key_name)
            return ExecutionResult(True, "sent_unverified", "key_sent", f"Pressed {proposal.key_name}", pre_title)

        if op == "type_text":
            if not proposal.payload_text:
                return ExecutionResult(False, "rejected", "empty_payload", "Nothing to type", pre_title)
            if proposal.ui_element is not None:
                if self.screen_reader is not None:
                    self.screen_reader.invoke_or_click(proposal.ui_element, input_backend=self.input, button="left", count=1)
                else:
                    cx, cy = proposal.ui_element.center
                    self.input.move_to(cx, cy)
                    self.input.click("left", 1)
                if int(self._get_generation()) != proposal.generation:
                    return ExecutionResult(False, "cancelled", "cancelled_before_type", "Cancelled before typing", pre_title)
            self.input.type_text(proposal.payload_text)
            if proposal.submit:
                if int(self._get_generation()) != proposal.generation:
                    return ExecutionResult(False, "cancelled", "cancelled_before_submit", "Text typed; submission cancelled", pre_title)
                self.input.press_key("enter")
                post_fg = self._fg_identity()
                outcome = "verified" if (post_fg and post_fg != pre_fg) else "sent_unverified"
                return ExecutionResult(True, outcome, "submitted", f"Submitted '{proposal.payload_text[:24]}'", pre_title)
            return ExecutionResult(True, "sent_unverified", "typed_no_submit", f"Typed '{proposal.payload_text[:28]}'", pre_title)

        if op == "scroll":
            self.input.scroll(int(proposal.scroll_dx), int(proposal.scroll_dy))
            return ExecutionResult(True, "sent_unverified", "scrolled", "Scrolled view", pre_title)

        if op == "mouse_click":
            self.input.click(proposal.mouse_button, int(proposal.click_count))
            return ExecutionResult(True, "sent_unverified", "clicked", f"{proposal.mouse_button} click x{proposal.click_count}", pre_title)

        if op == "mouse_down":
            self.input.mouse_down(proposal.mouse_button)
            return ExecutionResult(True, "verified", "mouse_down", f"Mouse down ({proposal.mouse_button})", pre_title)

        if op == "mouse_up":
            self.input.mouse_up(proposal.mouse_button)
            return ExecutionResult(True, "verified", "mouse_up", f"Mouse up ({proposal.mouse_button})", pre_title)

        return ExecutionResult(False, "rejected", "unknown_operation", f"Unsupported operation {op!r}", pre_title)
