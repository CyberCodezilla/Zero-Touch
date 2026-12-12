"""Stage 4: Linear Staged Voice OS Orchestrator & Active App/Tab Context Tracker.

Clean 4-stage execution flow:
  1. Capture & Transcribe: receive spoken utterance text / ASR metadata.
  2. Classify Action: match against explicit ACTION_CATALOG.
  3. Search System / Active Window Target: resolve app, running window, tab, or UI element.
  4. Execute & Sync Opened Context: run action safely, track opened app/tab, and pre-warm UIA.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import math
import sys
import threading
import time
from typing import TYPE_CHECKING, Any, Callable

from handsfree.arbiter.state import OperatingMode
from handsfree.config import AppConfig
from handsfree.platform.app_indexer import AppEntry, AppIndexerProtocol, WindowInfo
from handsfree.platform.input_injector import InputBackend
from handsfree.platform.screen_grounder import ElementGrounder, is_destructive_label
from handsfree.platform.ui_automation import ScreenElementProviderProtocol, UIElement
from handsfree.voice_os.action_catalog import (
    ActionClassifier,
    CATALOG_SCHEMA_VERSION,
    ClassifiedAction,
    normalize_utterance,
)
from handsfree.voice_os.capability_broker import (
    ActionProposal,
    CapabilityBroker,
    ExecutionResult,
)
from handsfree.voice_os.personalization import LocalPersonalizationStore
from handsfree.voice_os.target_resolver import ResolvedTarget, SystemTargetResolver

if TYPE_CHECKING:
    from handsfree.audio.intent_parser import VoiceIntent

logger = logging.getLogger(__name__)


_TAB_WINDOW_HOTKEYS: dict[str, tuple[str, ...]] = {
    "close_tab": ("ctrl", "w"),
    "reopen_tab": ("ctrl", "shift", "t"),
    "new_tab": ("ctrl", "t"),
    "next_tab": ("ctrl", "tab"),
    "prev_tab": ("ctrl", "shift", "tab"),
    "minimize": ("win", "down"),
    "maximize": ("win", "up"),
    "restore": ("win", "down"),
    "snap_left": ("win", "left"),
    "snap_right": ("win", "right"),
    "show_desktop": ("win", "d"),
    "switch_window": ("alt", "tab"),
}

_NAV_HOTKEYS: dict[str, tuple[str, ...]] = {
    "top_of_page": ("ctrl", "home"),
    "bottom_of_page": ("ctrl", "end"),
    "go_back": ("alt", "left"),
    "go_forward": ("alt", "right"),
    "zoom_in": ("ctrl", "="),
    "zoom_out": ("ctrl", "-"),
    "zoom_reset": ("ctrl", "0"),
    "copy": ("ctrl", "c"),
    "paste": ("ctrl", "v"),
    "cut": ("ctrl", "x"),
    "undo": ("ctrl", "z"),
    "redo": ("ctrl", "y"),
    "save": ("ctrl", "s"),
    "save_as": ("ctrl", "shift", "s"),
    "select_all": ("ctrl", "a"),
    "address_bar": ("ctrl", "l"),
}

_NAV_KEYS: dict[str, str] = {
    "page_down": "pagedown",
    "page_up": "pageup",
    "refresh": "f5",
    "press_enter": "enter",
    "press_escape": "esc",
    "press_backspace": "backspace",
}


@dataclass(frozen=True, slots=True)
class ClarificationOption:
    label: str
    kind: str  # "app" | "hotkey" | "command" | "ui_element"
    action_id: str
    payload: Any = None
    is_destructive: bool = False


@dataclass(slots=True)
class PendingClarification:
    question_id: str
    question_text: str
    options: tuple[ClarificationOption, ...]
    foreground: tuple[int, str] | None = None
    generation: int = 0
    expires_at: float = 0.0
    attempts: int = 0
    max_retries: int = 2
    exhausted_show_options: bool = False
    previous_choice_idx: int | None = None


@dataclass(frozen=True, slots=True)
class VoiceDecision:
    """Typed voice decision contract with confidence separation, target binding, and expiry."""

    utterance_id: str | None
    session_generation: int
    foreground_identity: tuple[int, str] | None
    context_version: int
    candidate_action: str
    target_identity: str
    risk: str  # "low" | "medium" | "destructive"
    outcome: str  # "execute" | "clarify" | "confirm" | "abstain"
    evidence: str
    confidence: float | None
    source: str
    runner_up_margin: float
    expires_at: float


@dataclass(frozen=True, slots=True)
class ReversibleActionRecord:
    action_id: str
    app_identity: tuple[int, str] | None
    target: str
    undo_hotkey: tuple[str, ...] | None
    undo_description: str
    ts: float


@dataclass(slots=True)
class PendingActionConfirmation:
    phrase: str
    command_spec: dict[str, Any] | None = None
    expires_at: float = 0.0
    ui_element: UIElement | None = None
    ui_button: str = "left"
    ui_count: int = 1
    foreground: tuple[int, str] | None = None
    action_id: str = "confirm"
    target_identity: str = ""
    draft_revision: int = 0
    approval_id: str | None = None


@dataclass(slots=True)
class PendingDraft:
    text: str
    destination: str = "chat box"
    object_role: str = "message_composer"
    recipient: str = ""
    revision: int = 1
    foreground_identity: tuple[int, str] | None = None
    ui_element: UIElement | None = None


@dataclass(slots=True)
class ActiveNumberSelection:
    candidates: tuple[UIElement, ...]
    button: str = "left"
    count: int = 1
    query: str = ""
    expires_at: float = 0.0
    context_version: int = 0


@dataclass(frozen=True, slots=True)
class VoicePipelineTrace:
    """Inspectable audit record for one voice command passing Stages 1 -> 4."""

    stage1_transcript: str
    stage1_source: str
    stage2_action_id: str
    stage2_category: str
    stage3_target_kind: str
    stage3_resolved_name: str
    stage4_outcome: str
    active_app: str
    latency_ms: float


@dataclass(slots=True)
class ActiveDesktopContext:
    """Tracks the currently opened/focused app, window, badges, and follow-up state."""

    foreground_app: str = ""
    last_opened_app: str = ""
    last_opened_ts: float = 0.0
    last_transcript: str = ""
    last_event: str = "Ready"
    pending_confirmation: PendingActionConfirmation | None = None
    pending_clarification: PendingClarification | None = None
    pending_numbers: ActiveNumberSelection | None = None
    cursor_xy: tuple[int, int] = (0, 0)
    last_click_ts: float = 0.0
    flash_rect: tuple[int, int, int, int] | None = None
    flash_until: float = 0.0
    context_version: int = 0
    deictic_anchor_xy: tuple[int, int] | None = None
    deictic_anchor_fg: tuple[int, str] | None = None
    deictic_anchor_ts: float = 0.0
    deictic_stale: bool = False
    last_reversible: ReversibleActionRecord | None = None
    pending_draft: PendingDraft | None = None
    pending_hold_summary: str = ""


class VoiceOSOrchestrator:
    """Executes the clean 4-stage Voice OS desktop flow with active-window continuity."""

    def __init__(
        self,
        *,
        cfg: AppConfig,
        input_backend: InputBackend,
        app_indexer: AppIndexerProtocol | None = None,
        screen_reader: ScreenElementProviderProtocol | None = None,
        element_grounder: ElementGrounder | None = None,
        context: ActiveDesktopContext | None = None,
        classifier: ActionClassifier | None = None,
        speak: Callable[[str, int], None] | None = None,
        personalization: LocalPersonalizationStore | None = None,
        broker: CapabilityBroker | None = None,
        on_hold: Callable[[str, float], None] | None = None,
        on_resume_hold: Callable[[float], bool] | None = None,
        on_cancel_hold: Callable[[float], None] | None = None,
        is_held: Callable[[], bool] | None = None,
    ) -> None:
        self.cfg = cfg
        self.input = input_backend
        self.app_indexer = app_indexer
        self.screen_reader = screen_reader
        self.element_grounder = element_grounder or ElementGrounder(
            accept_threshold=cfg.voice_os.grounding_accept_threshold,
            reject_threshold=cfg.voice_os.grounding_reject_threshold,
            ambiguity_margin=cfg.voice_os.grounding_ambiguity_margin,
        )
        self.classifier = classifier or ActionClassifier()
        self.resolver = SystemTargetResolver(
            app_indexer=app_indexer,
            screen_reader=screen_reader,
            element_grounder=self.element_grounder,
            app_shortcuts=cfg.audio.app_shortcuts,
        )
        self.context = context or ActiveDesktopContext()
        self.personalization = personalization
        self.broker = broker or CapabilityBroker(
            input_backend=input_backend,
            app_indexer=app_indexer,
            screen_reader=screen_reader,
            allowed_yaml_commands=lambda: self.cfg.audio.commands.keys(),
            allowed_shortcuts=lambda: self.cfg.audio.app_shortcuts,
            require_trusted_ui_for_external_send=self.cfg.voice_os.require_trusted_ui_for_external_send,
        )
        self._on_hold = on_hold
        self._on_resume_hold = on_resume_hold
        self._on_cancel_hold = on_cancel_hold
        self._is_held_cb = is_held
        self.last_trace: VoicePipelineTrace | None = None
        self.last_decision: VoiceDecision | None = None
        self._speak_cb = speak
        self._seen_utterance_ids: deque[str] = deque(maxlen=128)
        self._clarify_seq: int = 0
        self._watch_gen: int = 0
        self._last_execution: ExecutionResult | None = None
        self.async_focus_sync: bool = bool(
            app_indexer is not None and type(app_indexer).__name__ == "WindowsAppIndexer"
        )

    def update_config(
        self,
        cfg: AppConfig,
        *,
        element_grounder: ElementGrounder | None = None,
    ) -> None:
        self.cfg = cfg
        if element_grounder is not None:
            self.element_grounder = element_grounder
        self.resolver.element_grounder = self.element_grounder
        self.resolver.app_shortcuts = {
            k.lower().strip(): list(v) for k, v in cfg.audio.app_shortcuts.items()
        }

    def foreground_identity(self) -> tuple[int, str] | None:
        if self.screen_reader is None:
            return (0, self.context.foreground_app)
        identity = getattr(self.screen_reader, "foreground_identity", None)
        if identity is not None:
            return identity()
        return (0, self.screen_reader.get_foreground_title())

    def confirmation_target_matches(self, pending: PendingActionConfirmation) -> bool:
        if pending.foreground is None or pending.foreground != self.foreground_identity():
            return False
        if pending.ui_element is not None and self.screen_reader is not None:
            current = self.screen_reader.read_foreground_elements(force_refresh=True)
            return pending.ui_element in current and pending.foreground == self.foreground_identity()
        return True

    def expire_stale(self, now: float) -> None:
        fg_now = self.foreground_identity()
        if self.context.pending_confirmation and (
            now > self.context.pending_confirmation.expires_at
            or (self.context.pending_confirmation.foreground is not None and self.context.pending_confirmation.foreground != fg_now)
        ):
            self.context.pending_confirmation = None
        if self.context.pending_clarification and (
            now > self.context.pending_clarification.expires_at
            or (self.context.pending_clarification.foreground is not None and self.context.pending_clarification.foreground != fg_now)
        ):
            self.context.pending_clarification = None
        if self.context.pending_numbers and now > self.context.pending_numbers.expires_at:
            self.context.pending_numbers = None

    def notify_focus_changed(self, new_title: str | None = None) -> None:
        """Invalidate pending clarifications, badges, and deictic references on foreground switch."""
        if new_title is not None:
            self.context.foreground_app = new_title
        self.context.context_version += 1
        self.context.pending_confirmation = None
        self.context.pending_clarification = None
        self.context.pending_numbers = None
        self.context.deictic_stale = True

    def anchor_deictic_pointer(self, x: int, y: int, ts: float) -> None:
        self.context.deictic_anchor_xy = (int(x), int(y))
        self.context.deictic_anchor_fg = self.foreground_identity()
        self.context.deictic_anchor_ts = float(ts)
        self.context.deictic_stale = False

    def notify_pointer_moved(self, x: int, y: int, ts: float) -> None:
        del ts
        self.context.cursor_xy = (int(x), int(y))
        if self.context.deictic_anchor_xy is not None:
            ax, ay = self.context.deictic_anchor_xy
            if math.hypot(x - ax, y - ay) > 24.0:
                self.context.deictic_stale = True

    def clear_pending_dialogue(self) -> None:
        self.context.pending_confirmation = None
        self.context.pending_clarification = None
        self.context.pending_numbers = None
        self.broker.invalidate_all_approvals()

    def hold_active_work(self, reason: str, ts: float) -> None:
        """Invalidate pending approvals & choices while preserving pending draft across HELD."""
        del ts
        if self.context.pending_clarification is not None:
            self.context.pending_hold_summary = self.context.pending_clarification.question_text
        elif self.context.pending_confirmation is not None:
            self.context.pending_hold_summary = self.context.pending_confirmation.phrase
        self.clear_pending_dialogue()
        self.context.last_event = reason

    def resume_from_hold(self, ts: float) -> str:
        """Revalidate focus and restate preserved draft or paused question after leaving HELD."""
        del ts
        fg_now = self.foreground_identity()
        draft = self.context.pending_draft
        if draft is not None:
            if draft.foreground_identity is not None and fg_now is not None and draft.foreground_identity != fg_now:
                draft.recipient = ""
                draft.ui_element = None
                msg = f"Ready — focus changed; review draft '{draft.text[:32]}' before typing/sending"
            else:
                msg = f"Ready — draft '{draft.text[:32]}' in {draft.destination}. What would you like to do?"
            self.context.last_event = msg
            return msg
        if self.context.pending_hold_summary:
            summary = self.context.pending_hold_summary
            self.context.pending_hold_summary = ""
            msg = f"Ready — paused task cleared ({summary[:36]}). Give next command."
            self.context.last_event = msg
            return msg
        self.context.last_event = "Listening -> POINT"
        return self.context.last_event

    def _emit_prompt(self, text: str, generation: int = 0) -> None:
        if self._speak_cb is not None and text:
            try:
                self._speak_cb(text, generation)
            except Exception:
                pass

    def classify_text(self, raw_text: str, *, number_mode: bool = False) -> ClassifiedAction | None:
        return self.classifier.classify(
            raw_text,
            yaml_commands=self.cfg.audio.commands.keys(),
            number_mode=number_mode,
            clarify_mode=(self.context.pending_clarification is not None),
        )

    @staticmethod
    def from_legacy_intent(intent: VoiceIntent) -> ClassifiedAction:
        return ClassifiedAction(
            action_id=intent.action if intent.kind != "open_app" else "open_app",
            kind=intent.kind,
            category=intent.category or intent.kind,
            action_canon=intent.action,
            target=intent.target,
            target_hint=getattr(intent, "target_hint", "auto"),
            count=intent.count,
            is_destructive=intent.is_destructive,
            raw_text=intent.raw_text,
        )

    def execute_staged(
        self,
        action: ClassifiedAction,
        *,
        ts: float,
        source: str = "voice",
        prefetched_elements: list[UIElement] | None = None,
        stats_hooks: dict[str, Callable[[], None]] | None = None,
        set_warning: Callable[[str, float, float], None] | None = None,
        execute_raw_command: Callable[[str, float], bool] | None = None,
        execute_command_spec: Callable[[str, dict[str, Any], float], bool] | None = None,
        utterance_id: str | None = None,
        generation: int = 0,
        asr_confidence: float | None = None,
    ) -> bool:
        """Run Stage 3 target resolution and Stage 4 execution + context tracking."""
        t0 = time.perf_counter()
        self.expire_stale(ts)
        fg_now = self.foreground_identity()
        if action.raw_text:
            self.context.last_transcript = " ".join(action.raw_text.split())

        def _bump(key: str) -> None:
            if stats_hooks and key in stats_hooks:
                stats_hooks[key]()

        def _warn(msg: str, dur: float = 2.5, *, speak: bool = False) -> None:
            if set_warning is not None:
                set_warning(msg, dur, ts)
            if speak:
                self._emit_prompt(msg, generation)

        def _record_decision(
            outcome: str,
            target_id: str,
            evidence: str,
            risk: str = "low",
        ) -> None:
            self.last_decision = VoiceDecision(
                utterance_id=utterance_id,
                session_generation=generation,
                foreground_identity=fg_now,
                context_version=self.context.context_version,
                candidate_action=action.action_canon,
                target_identity=target_id,
                risk=risk,
                outcome=outcome,
                evidence=evidence,
                confidence=asr_confidence,
                source=source,
                runner_up_margin=action.runner_up_margin,
                expires_at=ts + float(self.cfg.voice_os.clarification_timeout_sec),
            )

        def _finish(ok: bool, t_kind: str, t_name: str, outcome: str, risk: str = "low") -> bool:
            dec_outcome = (
                "confirm"
                if outcome == "confirm_prompted"
                else ("clarify" if outcome in {"clarify_prompted", "badges_shown", "missing_parameters"} else ("execute" if ok else "abstain"))
            )
            _record_decision(dec_outcome, t_name, outcome, risk=risk)
            self.last_trace = VoicePipelineTrace(
                stage1_transcript=action.raw_text,
                stage1_source=source,
                stage2_action_id=action.action_canon,
                stage2_category=action.category,
                stage3_target_kind=t_kind,
                stage3_resolved_name=t_name,
                stage4_outcome=outcome,
                active_app=self.context.foreground_app or self.context.last_opened_app,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            logger.debug("Voice action outcome=%s latency_ms=%.1f", outcome, self.last_trace.latency_ms)
            return ok

        # Deduplicate repeated utterance IDs cleanly
        if utterance_id:
            if utterance_id in self._seen_utterance_ids:
                return _finish(False, "dedup", utterance_id, "duplicate_utterance")
            self._seen_utterance_ids.append(utterance_id)

        # Priority 0: Immediate Hold ("wait wait wait"), Cancel-All, and HELD-state gating
        if action.action_canon == "wait_hold":
            msg = "HELD — Say 'I'm ready' to continue or 'cancel the whole thing'"
            if self._on_hold is not None:
                self._on_hold(msg, ts)
            else:
                self.hold_active_work(msg, ts)
            _warn(msg, 6.0, speak=False)
            return _finish(True, "safety", "wait_hold", "held")

        if action.action_canon == "cancel_all":
            self.context.pending_draft = None
            self.context.pending_hold_summary = ""
            self.clear_pending_dialogue()
            if self._on_cancel_hold is not None:
                self._on_cancel_hold(ts)
            self.context.last_event = "Cancelled task & cleared draft"
            _warn(self.context.last_event, 2.2)
            return _finish(True, "safety", "cancel_all", "cancelled_all")

        is_held_now = bool(self._is_held_cb()) if self._is_held_cb is not None else False
        if is_held_now:
            if action.action_canon in {"resume_hold", "wake"}:
                if self._on_resume_hold is not None:
                    self._on_resume_hold(ts)
                summary = self.resume_from_hold(ts)
                _warn(summary, 3.5, speak=True)
                return _finish(True, "safety", "resume_hold", "resumed_from_hold")
            if action.action_canon == "edit_draft" and action.target:
                prev = self.context.pending_draft
                rev = (prev.revision + 1) if prev is not None else 1
                self.context.pending_draft = PendingDraft(
                    text=action.target,
                    destination=prev.destination if prev else (action.destination or "chat box"),
                    object_role=prev.object_role if prev else "message_composer",
                    recipient=prev.recipient if prev else "",
                    revision=rev,
                    foreground_identity=fg_now,
                    ui_element=prev.ui_element if prev else None,
                )
                msg = f"HELD draft updated: '{action.target[:30]}'. Say 'I'm ready' to continue"
                self.context.last_event = msg
                _warn(msg, 4.0)
                return _finish(True, "draft", action.target, "draft_updated_while_held")
            return _finish(False, "safety", action.action_canon, "blocked_while_held")

        if action.action_canon == "resume_hold":
            _warn("Not paused/held — continuing", 1.5)
            return _finish(False, "safety", "resume_hold", "nothing_held")

        if action.action_canon == "edit_draft" and action.target:
            prev = self.context.pending_draft
            rev = (prev.revision + 1) if prev is not None else 1
            self.context.pending_draft = PendingDraft(
                text=action.target,
                destination=prev.destination if prev else (action.destination or "chat box"),
                object_role=prev.object_role if prev else "message_composer",
                recipient=prev.recipient if prev else "",
                revision=rev,
                foreground_identity=fg_now,
                ui_element=prev.ui_element if prev else None,
            )
            self.broker.invalidate_all_approvals()
            msg = f"Updated draft: '{action.target[:36]}' (not sent)"
            self.context.last_event = msg
            _warn(msg, 2.8)
            return _finish(True, "chat", action.target, "draft_edited")

        if action.kind == "clarify_meta":
            if action.action_canon == "repeat_question":
                if self.context.pending_clarification is not None:
                    q = self.context.pending_clarification.question_text
                    _warn(q, float(self.cfg.voice_os.clarification_timeout_sec), speak=True)
                    return _finish(True, "clarify_meta", "repeat_question", "repeated")
                if self.context.pending_confirmation is not None:
                    q = f"Confirm '{self.context.pending_confirmation.phrase}'?"
                    _warn(q, float(self.cfg.audio.confirmation_timeout_sec), speak=True)
                    return _finish(True, "clarify_meta", "repeat_question", "repeated")
                _warn("Nothing waiting to repeat", 1.8)
                return _finish(False, "clarify_meta", "repeat_question", "nothing_pending")
            self.context.last_event = "Open app, click, draft chat, search bar, close, wait"
            _warn(self.context.last_event, 3.5)
            return _finish(True, "clarify_meta", "help", "listed")

        # Explicit negation blocks execution and handles correction inside live clarification only
        if action.negated or action.kind == "negated":
            if self.personalization is not None and self.personalization.pending_proposal is not None:
                self.personalization.reject_pending_proposal()
            _warn("Blocked (negated / cancelled)", 2.0)
            return _finish(False, "safety", action.action_canon, "blocked_by_negation", risk="destructive" if action.is_destructive else "low")

        # Handle pending local alias remember confirmation ("Remember this on this PC?")
        if self.personalization is not None and self.personalization.pending_proposal is not None:
            if action.kind == "confirmation":
                if action.action_canon == "confirm":
                    saved = self.personalization.confirm_pending_proposal()
                    if saved is not None:
                        _warn(f"Saved alias '{saved.phrase}'", 2.5, speak=True)
                        return _finish(True, "personalization", saved.phrase, "alias_saved")
                    return _finish(False, "personalization", "", "alias_save_failed")
                self.personalization.reject_pending_proposal()
                _warn("Alias cancelled", 2.0)
                return _finish(True, "personalization", "cancel", "alias_cancelled")

        # Explicit alias teaching ("When I say 'my notes', open Notepad")
        if action.kind == "personalize_teach" and self.personalization is not None:
            fg_title = (self.screen_reader.get_foreground_title() if self.screen_reader else self.context.foreground_app) or ""
            prop = self.personalization.propose_explicit_alias(
                action.raw_text,
                action_classifier=self.classifier,
                scope="global",
            )
            if prop is None:
                _warn("Could not parse alias phrase", 2.2)
                return _finish(False, "personalization", action.raw_text, "parse_failed")
            if prop.rejected_reason:
                _warn(prop.question_text, 3.0, speak=True)
                return _finish(False, "personalization", prop.phrase, prop.rejected_reason, risk="destructive")
            self.context.last_event = prop.question_text
            _warn(prop.question_text, 6.0, speak=True)
            return _finish(True, "personalization", prop.phrase, "alias_confirm_prompted")

        # Scoped alias lookup (approved exact matches resolve deterministically before ambiguity checks)
        if self.personalization is not None and action.kind not in {"clarify_reply", "confirmation", "negated"}:
            fg_title = (self.screen_reader.get_foreground_title() if self.screen_reader else self.context.foreground_app) or ""
            alias_hit = self.personalization.lookup(action.raw_text, foreground_app=fg_title)
            if alias_hit is not None:
                action = ClassifiedAction(
                    action_id=alias_hit.action_id,
                    kind="open_app" if alias_hit.action_id == "open_app" else ("switch_app" if alias_hit.action_id == "switch_app" else "select_element"),
                    category="personalization",
                    action_canon=alias_hit.action_id,
                    target=alias_hit.target,
                    target_hint="app" if alias_hit.action_id == "open_app" else "auto",
                    confidence=1.0,
                    matched_trigger=alias_hit.phrase,
                    raw_text=action.raw_text,
                )

        # Handle active single-slot clarification dialogue first
        if self.context.pending_clarification is not None:
            pending_c = self.context.pending_clarification
            if action.kind in {"clarify_reply", "confirmation", "pick_number", "open_app", "switch_app", "tab_window"} or action.raw_text:
                handled, c_ok, c_name, c_outcome = self._handle_pending_clarification(
                    pending_c,
                    action,
                    ts=ts,
                    generation=generation,
                    _bump=_bump,
                    _warn=_warn,
                    execute_command_spec=execute_command_spec,
                )
                if handled:
                    return _finish(c_ok, "clarification", c_name, c_outcome, risk="destructive" if "confirm" in c_outcome else "medium")

        # Handle multi-step utterances safely ("open chrome and send this")
        if not action.quoted_literal and action.raw_text:
            norm_info = normalize_utterance(action.raw_text)
            if len(norm_info.clauses) >= 2:
                m_ok, m_name, m_outcome = self._execute_compound_clauses(
                    norm_info.clauses,
                    ts=ts,
                    source=source,
                    generation=generation,
                    _bump=_bump,
                    _warn=_warn,
                    execute_command_spec=execute_command_spec,
                )
                return _finish(m_ok, "compound", m_name, m_outcome, risk="medium")

        if action.kind == "raw_command":
            if execute_raw_command is not None:
                ok = execute_raw_command(action.target, ts)
                return _finish(ok, "yaml_command", action.target, "executed" if ok else "failed")
            return _finish(False, "yaml_command", action.target, "unhandled")

        # Handle active confirmation prompt (reject bare 'yes' outside valid active confirmation)
        if self.context.pending_confirmation is not None:
            pending = self.context.pending_confirmation
            self.context.pending_confirmation = None
            if action.kind == "confirmation" and action.action_canon == "confirm":
                if not self.confirmation_target_matches(pending):
                    self.broker.invalidate_all_approvals()
                    _warn("Target or focus changed — cancelled", 2.0, speak=True)
                    return _finish(False, "confirmation", "", "target_changed", risk="destructive")
                _bump("confirmations_executed")
                if pending.ui_element is not None:
                    ok = self._invoke_ui_element(
                        pending.ui_element,
                        button=pending.ui_button,
                        count=pending.ui_count,
                        _bump=_bump,
                        action_id=pending.action_id or "select_left",
                        generation=generation,
                        approval_id=pending.approval_id,
                        target_identity=pending.target_identity or pending.ui_element.name,
                        draft_revision=pending.draft_revision,
                        now=ts,
                    )
                    return _finish(ok, "ui_element", pending.ui_element.name, "confirmed_click", risk="destructive")
                if pending.action_id == "send_action":
                    send_spec = pending.command_spec or {}
                    send_res = self.broker.execute(
                        ActionProposal(
                            action_id="send_action",
                            operation="key",
                            key_name="enter",
                            target_identity=pending.target_identity,
                            payload_text=str(send_spec.get("text", "")),
                            destination=str(send_spec.get("recipient", pending.target_identity)),
                            object_role="message_composer",
                            submit=True,
                            generation=generation,
                            utterance_id=utterance_id,
                            source=source,
                            context_revision=self.context.context_version,
                            foreground_identity=fg_now,
                            draft_revision=pending.draft_revision,
                            approval_id=pending.approval_id,
                        ),
                        now=ts,
                        skip_dedup=True,
                    )
                    if send_res.ok:
                        self.context.pending_draft = None
                        self._last_execution = send_res
                        self.context.last_reversible = ReversibleActionRecord(
                            action_id="send_action",
                            app_identity=fg_now,
                            target=pending.target_identity,
                            undo_hotkey=None,
                            undo_description=f"Sent to {pending.target_identity} — external send cannot be automatically undone",
                            ts=ts,
                        )
                        self.context.last_event = f"Sent to {pending.target_identity}"
                        return _finish(True, "chat_send", pending.target_identity, send_res.outcome, risk="destructive")
                    _warn(send_res.detail, 2.5, speak=True)
                    return _finish(False, "chat_send", pending.target_identity, send_res.reason, risk="destructive")
                if pending.command_spec is not None:
                    cmd_type = pending.command_spec.get("type", "")
                    if cmd_type == "hotkey":
                        res = self.broker.execute(
                            ActionProposal(
                                action_id=pending.action_id or "close_window",
                                operation="hotkey",
                                keys=tuple(str(k) for k in pending.command_spec.get("keys", ())),
                                target_identity=pending.target_identity or pending.phrase,
                                generation=generation,
                                utterance_id=utterance_id,
                                source=source,
                                context_revision=self.context.context_version,
                                foreground_identity=fg_now,
                                draft_revision=pending.draft_revision,
                                approval_id=pending.approval_id,
                            ),
                            now=ts,
                            skip_dedup=True,
                        )
                        self._last_execution = res
                        if res.modal_detected:
                            self.context.last_event = res.detail
                            _warn(res.detail, 3.5, speak=True)
                            return _finish(True, "modal_guard", pending.phrase, "unsaved_modal_opened", risk="destructive")
                        if res.ok:
                            self.context.last_event = f"Executed: {pending.phrase}"
                            return _finish(True, "shortcut", pending.phrase, "confirmed_hotkey", risk="destructive")
                        _warn(res.detail, 2.5)
                        return _finish(False, "shortcut", pending.phrase, res.reason, risk="destructive")
                    if cmd_type == "key":
                        res = self.broker.execute(
                            ActionProposal(
                                action_id=pending.action_id or "press_delete",
                                operation="key",
                                key_name=str(pending.command_spec.get("key", "")),
                                target_identity=pending.target_identity or pending.phrase,
                                generation=generation,
                                utterance_id=utterance_id,
                                source=source,
                                context_revision=self.context.context_version,
                                foreground_identity=fg_now,
                                draft_revision=pending.draft_revision,
                                approval_id=pending.approval_id,
                            ),
                            now=ts,
                            skip_dedup=True,
                        )
                        return _finish(res.ok, "key", pending.phrase, "confirmed_key" if res.ok else res.reason, risk="destructive")
                    if execute_command_spec is not None:
                        ok = execute_command_spec(pending.phrase, pending.command_spec, ts)
                        return _finish(ok, "shortcut", pending.phrase, "confirmed_hotkey", risk="destructive")
                return _finish(False, "confirmation", pending.phrase, "missing_target", risk="destructive")
            self.broker.invalidate_all_approvals()
            self.context.last_event = "Cancelled"
            _warn(f"Cancelled '{pending.phrase}'", 2.0)
            ok = action.kind == "confirmation" and action.action_canon == "cancel"
            return _finish(ok, "confirmation", pending.phrase, "cancelled")

        if action.kind == "confirmation":
            if action.action_canon == "cancel" and self.context.pending_numbers is not None:
                self.context.pending_numbers = None
                self.context.last_event = "Badges hidden"
                return _finish(True, "overlay", "badges", "hidden")
            _warn("Nothing waiting to confirm", 1.8)
            return _finish(False, "confirmation", action.action_canon, "nothing_pending")

        # Uncalibrated confidence / acoustic boundary protection (e.g. "save" vs "save as")
        if self.cfg.voice_os.uncalibrated_confidence_gate and (
            action.uncertain_boundary
            or (asr_confidence is not None and asr_confidence < float(self.cfg.voice_os.calibrated_threshold_fast) and action.kind not in {"mode"})
        ):
            if action.action_canon in {"save", "save_as"}:
                self._start_clarification(
                    question_text="Save current file or Save as?",
                    options=(
                        ClarificationOption("Save", "hotkey", "save", payload=_NAV_HOTKEYS["save"]),
                        ClarificationOption("Save as", "hotkey", "save_as", payload=_NAV_HOTKEYS["save_as"]),
                    ),
                    ts=ts,
                    generation=generation,
                    _warn=_warn,
                )
                return _finish(True, "clarification", "save_vs_save_as", "clarify_prompted")
            _warn(f"Low confidence for '{action.action_canon}' — please repeat clearly", 2.0, speak=True)
            return _finish(False, "confidence", action.action_canon, "abstain_low_confidence")

        if action.kind == "clarify_close":
            title = (self.screen_reader.get_foreground_title() if self.screen_reader else self.context.foreground_app) or "current window"
            self._start_clarification(
                question_text=f"Close this tab or the whole '{title[:24]}' window?",
                options=(
                    ClarificationOption("This tab", "hotkey", "close_tab", payload=("ctrl", "w"), is_destructive=False),
                    ClarificationOption(f"Whole window ({title[:20]})", "hotkey", "close_window", payload=("alt", "f4"), is_destructive=True),
                ),
                ts=ts,
                generation=generation,
                _warn=_warn,
            )
            return _finish(True, "clarification", title, "clarify_prompted", risk="destructive")

        if action.kind == "select_deictic":
            return self._handle_deictic_click(ts, generation, utterance_id, _bump, _warn, _finish)

        if action.kind == "send_action":
            ok, t_name, outcome = self._handle_send_action(
                action,
                ts=ts,
                generation=generation,
                prefetched_elements=prefetched_elements,
                _bump=_bump,
                _warn=_warn,
            )
            return _finish(ok, "chat_send", t_name, outcome, risk="destructive")

        # Stage 3 & Stage 4 dispatch per action family
        if action.kind == "overlay":
            ok = self._handle_overlay(action, ts, generation, prefetched_elements, _bump, _warn)
            return _finish(ok, "overlay", action.action_canon, "shown" if ok else "empty")

        if action.kind == "pick_number":
            ok, t_name, outcome = self._handle_pick_number(action, ts, generation, _bump, _warn)
            return _finish(ok, "ui_element", t_name, outcome)

        if action.kind == "tab_window":
            ok, outcome = self._handle_tab_window(action, ts, generation, utterance_id, _bump, _warn)
            return _finish(ok, "tab_window", action.action_canon, outcome)

        if action.kind == "focus_field":
            resolved = self.resolver.resolve_focus_field(action.raw_text, prefetched_elements=prefetched_elements)
            ok, outcome = self._execute_resolved_ui(
                resolved, action.action_canon, action.raw_text, ts, generation, utterance_id, _bump, _warn
            )
            return _finish(ok, resolved.kind, resolved.name or action.raw_text, outcome)

        if action.kind == "search":
            ok, t_name, outcome = self._handle_search(
                action,
                ts=ts,
                generation=generation,
                utterance_id=utterance_id,
                prefetched_elements=prefetched_elements,
                _bump=_bump,
                _warn=_warn,
            )
            return _finish(ok, "search", t_name, outcome)

        if action.kind == "chat":
            ok, t_name, outcome = self._handle_chat_draft(
                action,
                ts=ts,
                generation=generation,
                utterance_id=utterance_id,
                prefetched_elements=prefetched_elements,
                _bump=_bump,
                _warn=_warn,
            )
            return _finish(ok, "chat", t_name, outcome)

        if action.kind == "nav_edit":
            ok, outcome = self._handle_nav_edit(action, ts, generation, utterance_id, _bump, _warn)
            return _finish(ok, "nav_edit", action.action_canon, outcome)

        if action.kind == "open_app":
            resolved = self.resolver.resolve_open(
                action.target,
                target_hint=action.target_hint,
                prefetched_elements=prefetched_elements,
            )
            if resolved.kind == "ambiguous_app" and len(resolved.app_candidates) >= 2:
                opts = tuple(
                    ClarificationOption(entry.name, "app", "open_app", payload=entry)
                    for entry in resolved.app_candidates[:3]
                )
                names_q = " or ".join(o.label for o in opts[:2])
                self._start_clarification(
                    question_text=f"Open {names_q}?",
                    options=opts,
                    ts=ts,
                    generation=generation,
                    _warn=_warn,
                )
                return _finish(True, "ambiguous_app", names_q, "clarify_prompted")
            ok, outcome = self._execute_resolved_open_or_switch(
                resolved, action, ts, generation, utterance_id, _bump, _warn, follow_app=True
            )
            return _finish(ok, resolved.kind, resolved.name or action.target, outcome)

        if action.kind == "switch_app":
            resolved = self.resolver.resolve_switch(
                action.target,
                target_hint=action.target_hint,
                prefetched_elements=prefetched_elements,
            )
            ok, outcome = self._execute_resolved_open_or_switch(
                resolved, action, ts, generation, utterance_id, _bump, _warn, follow_app=True
            )
            return _finish(ok, resolved.kind, resolved.name or action.target, outcome)

        if action.kind == "select_element":
            btn = "right" if action.action_canon == "select_right" else "left"
            cnt = 2 if action.action_canon == "select_double" else 1
            resolved = self.resolver.resolve_screen_element(
                action.target,
                button=btn,
                count=cnt,
                prefetched_elements=prefetched_elements,
            )
            ok, outcome = self._execute_resolved_ui(
                resolved, action.action_canon, action.target, ts, generation, utterance_id, _bump, _warn
            )
            return _finish(ok, resolved.kind, resolved.name or action.target, outcome)

        return _finish(False, "unknown", action.target, "unhandled_kind")

    def _invoke_ui_element(
        self,
        element: UIElement,
        *,
        button: str = "left",
        count: int = 1,
        _bump: Callable[[str], None] | None = None,
        action_id: str = "select_left",
        generation: int = 0,
        utterance_id: str | None = None,
        approval_id: str | None = None,
        target_identity: str = "",
        draft_revision: int = 0,
        now: float | None = None,
    ) -> bool:
        res = self.broker.execute(
            ActionProposal(
                action_id=action_id,
                operation="ui_click",
                target_identity=target_identity or element.name,
                mouse_button=button,
                click_count=count,
                ui_element=element,
                generation=generation,
                utterance_id=utterance_id,
                context_revision=self.context.context_version,
                foreground_identity=self.foreground_identity(),
                approval_id=approval_id,
                draft_revision=draft_revision,
            ),
            now=now,
            skip_dedup=(approval_id is not None),
        )
        self._last_execution = res
        ok = res.ok
        if ok:
            perf_now = time.perf_counter()
            self.context.cursor_xy = element.center
            self.context.last_click_ts = perf_now
            self.context.flash_rect = element.rect
            self.context.flash_until = perf_now + 0.15
            self.context.pending_numbers = None
            self.context.last_event = f"Selected: {element.name[:28]}"
            if _bump:
                _bump("clicks_executed")
                _bump("voice_elements_clicked")
        return ok

    def _prompt_confirmation(
        self,
        *,
        phrase: str,
        ts: float,
        warning_text: str,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
        action_id: str = "close_window",
        target_identity: str = "",
        draft_revision: int = 0,
        command_spec: dict[str, Any] | None = None,
        ui_element: UIElement | None = None,
        ui_button: str = "left",
        ui_count: int = 1,
        generation: int | None = None,
        require_trusted_ui: bool = False,
    ) -> None:
        fg_now = self.foreground_identity()
        gen_val = int(self.broker._get_generation()) if generation is None else int(generation)
        t_id = target_identity or (ui_element.name if ui_element is not None else phrase)
        appr = self.broker.issue_approval(
            action_id=action_id,
            target_identity=t_id,
            foreground_identity=fg_now,
            draft_revision=draft_revision,
            generation=gen_val,
            ttl_sec=self.cfg.audio.confirmation_timeout_sec,
            now=ts,
            require_trusted_ui=require_trusted_ui,
        )
        self.context.pending_confirmation = PendingActionConfirmation(
            phrase=phrase,
            command_spec=command_spec,
            expires_at=ts + self.cfg.audio.confirmation_timeout_sec,
            foreground=fg_now,
            ui_element=ui_element,
            ui_button=ui_button,
            ui_count=ui_count,
            action_id=action_id,
            target_identity=t_id,
            draft_revision=draft_revision,
            approval_id=appr.approval_id,
        )
        _bump("confirmations_prompted")
        self.context.last_event = f"Confirm '{phrase}'?"
        _warn(warning_text, self.cfg.audio.confirmation_timeout_sec)

    def _handle_overlay(
        self,
        action: ClassifiedAction,
        ts: float,
        generation: int,
        prefetched_elements: list[UIElement] | None,
        _bump: Callable[[str], None],
        _warn: Callable[[str, float], None],
    ) -> bool:
        del generation
        if action.action_canon == "hide_numbers":
            self.context.pending_numbers = None
            self.context.last_event = "Numbers hidden"
            return True

        elems = prefetched_elements if prefetched_elements is not None else self.resolver.read_active_elements(force_refresh=True)
        if not elems:
            _warn("No clickable elements found", 2.0)
            return False

        capped = tuple(elems[:15])
        self.context.pending_numbers = ActiveNumberSelection(
            candidates=capped,
            button="left",
            count=1,
            query="show numbers",
            expires_at=ts + self.cfg.voice_os.number_pick_timeout_sec,
            context_version=self.context.context_version,
        )
        _bump("voice_number_badges_shown")
        self.context.last_event = f"Showing {len(capped)} numbers"
        _warn(f'Say "pick 1".."pick {len(capped)}" or "hide numbers"', 4.0)
        return True

    def _handle_pick_number(
        self,
        action: ClassifiedAction,
        ts: float,
        generation: int,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
    ) -> tuple[bool, str, str]:
        if self.context.pending_numbers is None:
            _warn("No numbered items active", 2.0)
            return False, "", "no_badges"
        if self.context.pending_numbers.context_version != self.context.context_version:
            self.context.pending_numbers = None
            _warn("List or focus changed — say 'show numbers' again", 2.5, speak=True)
            return False, "", "stale_context_numbers"
        candidates = self.context.pending_numbers.candidates
        if self.screen_reader is not None:
            live_els = self.resolver.read_active_elements(force_refresh=True)
            cand_sigs = [(c.element_id, c.name, c.rect) for c in candidates]
            live_sigs = [(e.element_id, e.name, e.rect) for e in live_els]
            same_list = True
            if self.context.pending_numbers.query == "show numbers":
                same_list = len(live_sigs) >= len(cand_sigs) and live_sigs[: len(cand_sigs)] == cand_sigs
            else:
                scan = 0
                for sig in cand_sigs:
                    try:
                        found = live_sigs.index(sig, scan)
                    except ValueError:
                        same_list = False
                        break
                    scan = found + 1
            if not same_list:
                self.context.pending_numbers = None
                _warn("List or screen changed — say 'show numbers' again", 2.5, speak=True)
                return False, "", "list_reordered"
        idx = action.count - 1
        if idx < 0 or idx >= len(candidates):
            _warn(f"Pick 1 to {len(candidates)}", 2.0)
            return False, "", "out_of_range"
        elem = candidates[idx]
        btn = self.context.pending_numbers.button
        cnt = self.context.pending_numbers.count
        self.context.pending_numbers = None
        if is_destructive_label(elem.name):
            self._prompt_confirmation(
                phrase=f"click {elem.name}",
                ts=ts,
                warning_text=f"Say 'confirm' or 'yes' to click '{elem.name}' (or 'cancel')",
                _bump=_bump,
                _warn=_warn,
                action_id="select_left",
                target_identity=elem.name,
                ui_element=elem,
                ui_button=btn,
                ui_count=cnt,
                generation=generation,
            )
            return True, elem.name, "confirm_prompted"
        ok = self._invoke_ui_element(
            elem,
            button=btn,
            count=cnt,
            _bump=_bump,
            action_id="select_left",
            generation=generation,
            target_identity=elem.name,
            now=ts,
        )
        return ok, elem.name, "clicked" if ok else "click_failed"

    def _handle_tab_window(
        self,
        action: ClassifiedAction,
        ts: float,
        generation: int,
        utterance_id: str | None,
        _bump: Callable[[str], None],
        _warn: Callable[[str, float], None],
    ) -> tuple[bool, str]:
        act = action.action_canon
        if act == "list_apps":
            wins = self.app_indexer.list_running_windows() if self.app_indexer is not None else []
            summary = ", ".join(w.title[:22] for w in wins[:5]) or "None"
            self.context.last_event = f"Windows: {summary}"
            _warn(self.context.last_event, 4.0)
            return True, "listed_windows"

        if act == "close_window":
            self._prompt_confirmation(
                phrase="close window",
                ts=ts,
                warning_text="Say 'confirm' or 'yes' to close window (or 'cancel')",
                _bump=_bump,
                _warn=_warn,
                action_id="close_window",
                target_identity="close window",
                command_spec={"type": "hotkey", "keys": ["alt", "f4"]},
                generation=generation,
            )
            return True, "confirm_prompted"

        keys = _TAB_WINDOW_HOTKEYS.get(act)
        if not keys:
            return False, "unknown_tab_action"

        self.context.pending_numbers = None
        res = self.broker.execute(
            ActionProposal(
                action_id=act,
                operation="hotkey",
                keys=keys,
                target_identity=act,
                generation=generation,
                utterance_id=utterance_id,
                context_revision=self.context.context_version,
                foreground_identity=self.foreground_identity(),
            ),
            now=ts,
        )
        self._last_execution = res
        if not res.ok:
            _warn(res.detail, 2.2)
            return False, res.reason
        if act == "close_tab":
            _bump("voice_tabs_closed")
            self.context.last_reversible = ReversibleActionRecord(
                action_id="close_tab",
                app_identity=self.foreground_identity(),
                target="closed tab",
                undo_hotkey=("ctrl", "shift", "t"),
                undo_description="reopen closed tab",
                ts=ts,
            )
        self.context.last_event = f"Command sent: {act.replace('_', ' ')}"
        self._schedule_opened_context_sync(expected_name="", delay_sec=0.12)
        return True, res.outcome

    def _start_clarification(
        self,
        *,
        question_text: str,
        options: tuple[ClarificationOption, ...],
        ts: float,
        generation: int,
        _warn: Callable[..., None],
    ) -> PendingClarification:
        self._clarify_seq += 1
        q = PendingClarification(
            question_id=f"clarify_{self._clarify_seq}",
            question_text=question_text,
            options=options,
            foreground=self.foreground_identity(),
            generation=generation,
            expires_at=ts + float(self.cfg.voice_os.clarification_timeout_sec),
            max_retries=int(self.cfg.voice_os.clarification_max_retries),
        )
        self.context.pending_clarification = q
        self.context.last_event = question_text
        _warn(question_text, float(self.cfg.voice_os.clarification_timeout_sec), speak=True)
        return q

    def resolve_clarification_choice(
        self,
        choice_index_1based: int,
        *,
        ts: float,
        _bump: Callable[[str], None] | None = None,
        _warn: Callable[..., None] | None = None,
        execute_command_spec: Callable[[str, dict[str, Any], float], bool] | None = None,
    ) -> tuple[bool, str, str]:
        """Execute chosen option by 1-based index (from voice, gesture, or keyboard click)."""
        pending = self.context.pending_clarification
        if pending is None:
            return False, "", "no_pending_clarification"
        if pending.foreground is not None and pending.foreground != self.foreground_identity():
            self.context.pending_clarification = None
            return False, "", "focus_changed"
        idx = int(choice_index_1based) - 1
        if idx < 0 or idx >= len(pending.options):
            return False, "", "out_of_range"
        opt = pending.options[idx]
        self.context.pending_clarification = None
        if opt.is_destructive:
            self._prompt_confirmation(
                phrase=opt.label,
                ts=ts,
                warning_text=f"Confirm {opt.label}? Say 'confirm' or 'cancel'",
                _bump=_bump or (lambda _k: None),
                _warn=_warn or (lambda _m, _d: None),
                action_id=opt.action_id or "close_window",
                target_identity=opt.label,
                command_spec={"type": "hotkey", "keys": list(opt.payload or ("alt", "f4"))},
                generation=pending.generation,
            )
            return True, opt.label, "confirm_prompted"
        if opt.kind == "recipient" and self.context.pending_draft is not None:
            d = self.context.pending_draft
            d.recipient = opt.label
            self._prompt_confirmation(
                phrase=f"send '{d.text[:24]}' to {opt.label}",
                ts=ts,
                warning_text=f"Confirm send '{d.text[:24]}' to {opt.label}? Say 'confirm' or 'cancel'",
                _bump=_bump or (lambda _k: None),
                _warn=_warn or (lambda _m, _d: None),
                action_id="send_action",
                target_identity=opt.label,
                draft_revision=d.revision,
                command_spec={"type": "send_draft", "recipient": opt.label, "text": d.text},
                generation=pending.generation,
                require_trusted_ui=self.cfg.voice_os.require_trusted_ui_for_external_send,
            )
            return True, opt.label, "confirm_prompted"
        if opt.kind == "app" and isinstance(opt.payload, AppEntry) and self.app_indexer is not None:
            res = self.broker.execute(
                ActionProposal(
                    action_id="open_app",
                    operation="launch_app",
                    target_identity=opt.payload.name,
                    app_entry=opt.payload,
                    generation=pending.generation,
                    foreground_identity=self.foreground_identity(),
                ),
                now=ts,
                skip_dedup=True,
            )
            if res.ok:
                if _bump:
                    _bump("voice_apps_opened")
                self.context.last_opened_app = opt.payload.name
                self.context.last_opened_ts = ts
                obs_ok = self.sync_opened_context_now(expected_name=opt.payload.name)
                msg = f"Opened: {opt.payload.name}" if obs_ok else f"Command sent: open {opt.payload.name}"
                self.context.last_event = msg
                return True, opt.payload.name, "launched_app"
            return False, opt.payload.name, "launch_failed"
        if opt.kind == "ui_element" and isinstance(opt.payload, UIElement):
            ok = self._invoke_ui_element(
                opt.payload,
                _bump=_bump,
                action_id=opt.action_id or "select_left",
                generation=pending.generation,
                now=ts,
            )
            return ok, opt.label, "clicked" if ok else "click_failed"
        if opt.kind == "hotkey" and opt.payload:
            res = self.broker.execute(
                ActionProposal(
                    action_id=opt.action_id or "close_tab",
                    operation="hotkey",
                    keys=tuple(str(k) for k in opt.payload),
                    target_identity=opt.label,
                    generation=pending.generation,
                    foreground_identity=self.foreground_identity(),
                ),
                now=ts,
                skip_dedup=True,
            )
            if res.ok:
                if opt.action_id == "close_tab" and _bump:
                    _bump("voice_tabs_closed")
                self.context.last_event = f"Command sent: {opt.label}"
                return True, opt.label, "executed"
            return False, opt.label, res.reason
        if opt.kind == "command" and execute_command_spec is not None and isinstance(opt.payload, dict):
            ok = execute_command_spec(opt.label, opt.payload, ts)
            return ok, opt.label, "executed" if ok else "failed"
        return False, opt.label, "unhandled_option"

    def _handle_pending_clarification(
        self,
        pending: PendingClarification,
        action: ClassifiedAction,
        *,
        ts: float,
        generation: int,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
        execute_command_spec: Callable[[str, dict[str, Any], float], bool] | None,
    ) -> tuple[bool, bool, str, str]:
        del generation
        if pending.foreground is not None and pending.foreground != self.foreground_identity():
            self.context.pending_clarification = None
            return False, False, "", "focus_changed"
        if action.kind == "confirmation" and action.action_canon == "cancel":
            self.context.pending_clarification = None
            _warn("Cancelled", 1.8)
            return True, True, "cancel", "cancelled"

        raw_low = " ".join((action.raw_text or "").lower().split())
        chosen_idx: int | None = None
        if action.action_canon == "clarify_other":
            chosen_idx = 2 if pending.previous_choice_idx in (None, 1) and len(pending.options) >= 2 else 1
        elif action.action_canon == "clarify_pick" and action.count >= 1:
            chosen_idx = action.count
        elif action.kind == "pick_number" and action.count >= 1:
            chosen_idx = action.count
        else:
            for i, opt in enumerate(pending.options, start=1):
                olow = opt.label.lower()
                if olow == raw_low or (raw_low and len(raw_low) >= 3 and (raw_low in olow or olow in raw_low)):
                    chosen_idx = i
                    break

        if chosen_idx is not None:
            ok, label, outcome = self.resolve_clarification_choice(
                chosen_idx, ts=ts, _bump=_bump, _warn=_warn, execute_command_spec=execute_command_spec
            )
            return True, ok, label, outcome

        # Unrelated explicit intent expires pending clarification and passes through cleanly
        if action.kind in {"open_app", "switch_app", "mode", "tab_window", "overlay", "search", "chat", "focus_field"} and action.action_canon not in {"clarify_pick", "clarify_other"}:
            self.context.pending_clarification = None
            return False, False, "", "preempted_by_new_intent"

        pending.attempts += 1
        if pending.attempts >= pending.max_retries:
            pending.exhausted_show_options = True
            summary = " | ".join(f"{i}. {opt.label}" for i, opt in enumerate(pending.options, start=1))
            _warn(f"Select visually: {summary}", 4.5, speak=False)
            return True, False, pending.question_id, "clarification_exhausted_visual_only"
        _warn(pending.question_text, float(self.cfg.voice_os.clarification_timeout_sec), speak=True)
        return True, False, pending.question_id, "clarify_retry"

    def _handle_deictic_click(
        self,
        ts: float,
        generation: int,
        utterance_id: str | None,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
        _finish: Callable[..., bool],
    ) -> bool:
        fg_now = self.foreground_identity()
        ax_ay = self.context.deictic_anchor_xy
        moved_far = False
        if ax_ay is not None:
            cx, cy = self.context.cursor_xy
            moved_far = math.hypot(cx - ax_ay[0], cy - ax_ay[1]) > 24.0
        stale = (
            self.context.deictic_stale
            or moved_far
            or (self.context.deictic_anchor_fg is not None and self.context.deictic_anchor_fg != fg_now)
            or (self.context.deictic_anchor_ts > 0.0 and (ts - self.context.deictic_anchor_ts) > 4.0)
        )
        if stale:
            _warn("Focus or pointer moved — point again or say 'show numbers'", 2.5, speak=True)
            return _finish(False, "deictic", "click_that", "rejected_stale_reference")
        res = self.broker.execute(
            ActionProposal(
                action_id="click_deictic",
                operation="mouse_click",
                mouse_button="left",
                click_count=1,
                target_identity="deictic_pointer",
                generation=generation,
                utterance_id=utterance_id,
                foreground_identity=fg_now,
            ),
            now=ts,
        )
        if not res.ok:
            _warn(res.detail, 2.0)
            return _finish(False, "deictic", "click_that", res.reason)
        _bump("clicks_executed")
        self.context.last_event = "Clicked current pointer"
        return _finish(True, "deictic", "click_that", "clicked")

    def _execute_compound_clauses(
        self,
        clauses: tuple[str, ...],
        *,
        ts: float,
        source: str,
        generation: int,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
        execute_command_spec: Callable[[str, dict[str, Any], float], bool] | None,
    ) -> tuple[bool, str, str]:
        executed_names: list[str] = []
        fg_start = self.foreground_identity()
        for idx, clause in enumerate(clauses):
            if int(self.broker._get_generation()) != generation:
                return False, clause, "cancelled_mid_compound"
            sub_act = self.classifier.classify(clause, yaml_commands=self.cfg.audio.commands.keys())
            if sub_act is None or sub_act.negated:
                msg = (
                    f"{' and '.join(executed_names)} done; unclear step: '{clause}'"
                    if executed_names
                    else f"Unclear step: '{clause}'"
                )
                _warn(msg, 2.5, speak=True)
                return False, clause, "incomplete_compound_step"
            if (
                sub_act.action_canon == "press_enter"
                and any(prev in {"paste", "type_text", "chat_draft"} for prev in executed_names)
            ):
                _warn("Confirmation required before pressing Enter after paste/draft", 3.0, speak=True)
                return bool(executed_names), clause, "blocked_compound_submit"
            if sub_act.kind == "send_action" or sub_act.is_destructive:
                prefix = f"Done: {', '.join(executed_names)}. " if executed_names else ""
                _warn(f"{prefix}Specify recipient/details and confirm before '{clause}'", 3.5, speak=True)
                return bool(executed_names), clause, "missing_parameters"
            if sub_act.kind == "open_app":
                resolved = self.resolver.resolve_open(sub_act.target, target_hint=sub_act.target_hint)
                if resolved.kind == "ambiguous_app" or resolved.kind == "none":
                    _warn(f"Cannot resolve '{sub_act.target}' clearly before continuing", 2.5, speak=True)
                    return False, sub_act.target, "not_found"
                ok, _ = self._execute_resolved_open_or_switch(
                    resolved, sub_act, ts, generation, None, _bump, _warn, follow_app=True
                )
                if ok:
                    executed_names.append(resolved.name or sub_act.target)
                    continue
                return False, sub_act.target, "failed"
            if idx > 0 and fg_start != self.foreground_identity() and sub_act.action_canon in {"paste", "type_text", "press_enter"}:
                _warn("Foreground changed during sequence — stopped safely", 2.5, speak=True)
                return bool(executed_names), clause, "focus_changed_mid_compound"
            ok = self.execute_staged(
                sub_act, ts=ts + idx * 0.001, source=source, stats_hooks=None,
                set_warning=lambda m, d, _t: _warn(m, d, speak=False),
                execute_command_spec=execute_command_spec,
                generation=generation,
            )
            if not ok:
                return False, clause, "step_failed"
            executed_names.append(sub_act.action_canon)
        return True, ", ".join(executed_names), "executed_compound"

    def _handle_search(
        self,
        action: ClassifiedAction,
        *,
        ts: float,
        generation: int,
        utterance_id: str | None,
        prefetched_elements: list[UIElement] | None,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
    ) -> tuple[bool, str, str]:
        self.context.pending_numbers = None
        query = action.target
        fg_now = self.foreground_identity()

        if action.action_canon == "clear_search":
            res_box = self.resolver.resolve_search_box(prefetched_elements=prefetched_elements) if self.screen_reader is not None else ResolvedTarget(kind="none")
            el = res_box.ui_element if res_box.kind == "ui_element" else None
            if el is not None:
                self._invoke_ui_element(el, _bump=_bump, action_id="clear_search", generation=generation, now=ts)
            r1 = self.broker.execute(
                ActionProposal(action_id="select_all", operation="hotkey", keys=("ctrl", "a"), generation=generation, foreground_identity=fg_now),
                now=ts,
            )
            if r1.ok:
                self.broker.execute(
                    ActionProposal(action_id="press_backspace", operation="key", key_name="backspace", generation=generation, foreground_identity=fg_now),
                    now=ts,
                )
            self.context.last_event = "Cleared search"
            return r1.ok, "search bar", r1.outcome

        if self.screen_reader is not None:
            resolved = self.resolver.resolve_search_box(prefetched_elements=prefetched_elements)
            if resolved.kind == "ambiguous_ui" and resolved.candidates:
                self.context.pending_numbers = ActiveNumberSelection(
                    candidates=resolved.candidates,
                    button="left",
                    count=1,
                    query="search bar",
                    expires_at=ts + self.cfg.voice_os.number_pick_timeout_sec,
                    context_version=self.context.context_version,
                )
                _bump("voice_number_badges_shown")
                self.context.last_event = "Multiple search fields — pick number"
                _warn(f'Say "pick 1".."pick {len(resolved.candidates)}" for search field', 4.0)
                return True, "search bar", "badges_shown"
            target_el = resolved.ui_element if resolved.kind == "ui_element" else None
            if target_el is None and query:
                msg = "No search bar found on active window — say 'find ...' to search the page"
                _warn(msg, 3.0, speak=True)
                self.context.last_event = msg
                return False, "search bar", "no_search_box"
        else:
            target_el = None

        if not query and action.submit:
            res = self.broker.execute(
                ActionProposal(
                    action_id="search_submit",
                    operation="key",
                    key_name="enter",
                    target_identity=target_el.name if target_el else "search bar",
                    object_role="search_box",
                    submit=True,
                    ui_element=target_el,
                    generation=generation,
                    utterance_id=utterance_id,
                    context_revision=self.context.context_version,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )
            self._last_execution = res
            if res.ok:
                self.context.last_event = "Search submitted"
            else:
                _warn(res.detail, 2.5, speak=True)
            return res.ok, "search bar", res.outcome

        if target_el is not None:
            self.broker.execute(
                ActionProposal(
                    action_id="select_left",
                    operation="ui_click",
                    target_identity=target_el.name,
                    ui_element=target_el,
                    generation=generation,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )

        res = self.broker.execute(
            ActionProposal(
                action_id=action.action_canon,
                operation="type_text",
                target_identity=target_el.name if target_el else "search bar",
                payload_text=query,
                object_role="search_box",
                destination="search bar",
                submit=action.submit,
                ui_element=None,
                generation=generation,
                utterance_id=utterance_id,
                context_revision=self.context.context_version,
                foreground_identity=fg_now,
            ),
            now=ts,
        )
        self._last_execution = res
        if res.ok:
            self.context.last_event = (
                f"Searched: '{query[:28]}'" if action.submit else f"Filled search: '{query[:28]}'"
            )
            if action.submit:
                self._schedule_opened_context_sync(expected_name="", delay_sec=0.15)
            return True, query, res.outcome
        _warn(res.detail, 2.5, speak=True)
        return False, query, res.reason

    def _handle_chat_draft(
        self,
        action: ClassifiedAction,
        *,
        ts: float,
        generation: int,
        utterance_id: str | None,
        prefetched_elements: list[UIElement] | None,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
    ) -> tuple[bool, str, str]:
        self.context.pending_numbers = None
        draft_text = action.target
        fg_now = self.foreground_identity()
        target_el: UIElement | None = None

        if self.screen_reader is not None:
            resolved = self.resolver.resolve_chat_composer(
                action.destination or "chat box",
                prefetched_elements=prefetched_elements,
            )
            if resolved.kind == "ambiguous_ui" and resolved.candidates:
                self.context.pending_numbers = ActiveNumberSelection(
                    candidates=resolved.candidates,
                    button="left",
                    count=1,
                    query=action.destination or "chat box",
                    expires_at=ts + self.cfg.voice_os.number_pick_timeout_sec,
                    context_version=self.context.context_version,
                )
                _bump("voice_number_badges_shown")
                _warn("Multiple chat fields found — pick a number", 3.5)
                return True, action.destination or "chat box", "badges_shown"
            if resolved.kind == "ui_element" and resolved.ui_element is not None:
                target_el = resolved.ui_element
            else:
                dt_fn = getattr(self.screen_reader, "dictation_target", None)
                if callable(dt_fn) and dt_fn() is None:
                    msg = f"No chat box found to draft into in {fg_now[1] if fg_now else 'active window'}"
                    _warn(msg, 2.8, speak=True)
                    self.context.last_event = msg
                    return False, action.destination or "chat box", "no_chat_composer"

        res = self.broker.execute(
            ActionProposal(
                action_id="chat_draft",
                operation="type_text",
                target_identity=target_el.name if target_el else (action.destination or "chat box"),
                payload_text=draft_text,
                object_role="message_composer",
                destination=action.destination or "chat box",
                submit=False,
                ui_element=target_el,
                generation=generation,
                utterance_id=utterance_id,
                context_revision=self.context.context_version,
                foreground_identity=fg_now,
            ),
            now=ts,
        )
        self._last_execution = res
        if not res.ok:
            _warn(res.detail, 2.5, speak=True)
            return False, action.destination or "chat box", res.reason

        _bump("dictations_typed")
        prev = self.context.pending_draft
        rev = (prev.revision + 1) if prev is not None else 1
        self.context.pending_draft = PendingDraft(
            text=draft_text,
            destination=action.destination or "chat box",
            object_role="message_composer",
            recipient=prev.recipient if (prev and prev.foreground_identity == fg_now) else "",
            revision=rev,
            foreground_identity=fg_now,
            ui_element=target_el,
        )
        self.context.last_event = f"Draft '{draft_text[:32]}' in chat (not sent)"
        return True, draft_text, "drafted_not_sent"

    def _handle_send_action(
        self,
        action: ClassifiedAction,
        *,
        ts: float,
        generation: int,
        prefetched_elements: list[UIElement] | None,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
    ) -> tuple[bool, str, str]:
        draft = self.context.pending_draft
        recipient = action.destination or (draft.recipient if draft else "")
        generic_refs = {"", "it", "this", "that", "message", "a message", "the file", "file"}
        draft_text = action.target if (action.target and action.target.lower() not in generic_refs) else (draft.text if draft else "")

        if not recipient or not draft_text:
            _warn("Specify recipient and message draft before sending", 2.5, speak=True)
            return False, recipient or "send_action", "missing_parameters"

        elements = prefetched_elements if prefetched_elements is not None else self.resolver.read_active_elements(force_refresh=True)
        if elements:
            ground = self.element_grounder.ground(recipient, elements)
            if ground.status == "ambiguous" and len(ground.candidates) >= 2:
                opts = tuple(
                    ClarificationOption(c.element.name, "recipient", "send_action", payload=c.element)
                    for c in ground.candidates[:3]
                )
                if draft is None:
                    self.context.pending_draft = PendingDraft(
                        text=draft_text,
                        recipient="",
                        foreground_identity=self.foreground_identity(),
                    )
                names_q = " or ".join(o.label for o in opts[:2])
                self._start_clarification(
                    question_text=f"Send to {names_q}?",
                    options=opts,
                    ts=ts,
                    generation=generation,
                    _warn=_warn,
                )
                return True, recipient, "clarify_recipient"

        rev = draft.revision if draft else 1
        self._prompt_confirmation(
            phrase=f"send '{draft_text[:24]}' to {recipient}",
            ts=ts,
            warning_text=f"Confirm sending '{draft_text[:24]}' to {recipient}? Say 'confirm' or 'cancel'",
            _bump=_bump,
            _warn=_warn,
            action_id="send_action",
            target_identity=recipient,
            draft_revision=rev,
            command_spec={"type": "send_draft", "recipient": recipient, "text": draft_text},
            generation=generation,
            require_trusted_ui=self.cfg.voice_os.require_trusted_ui_for_external_send,
        )
        return True, recipient, "confirm_prompted"

    def _handle_nav_edit(
        self,
        action: ClassifiedAction,
        ts: float,
        generation: int,
        utterance_id: str | None,
        _bump: Callable[[str], None],
        _warn: Callable[..., None],
    ) -> tuple[bool, str]:
        act = action.action_canon
        self.context.pending_numbers = None
        fg_now = self.foreground_identity()
        if act == "press_delete":
            self._prompt_confirmation(
                phrase="delete",
                ts=ts,
                warning_text="Say 'confirm' or 'yes' to press delete",
                _bump=_bump,
                _warn=_warn,
                action_id="press_delete",
                target_identity="delete",
                command_spec={"type": "key", "key": "delete"},
                generation=generation,
            )
            return True, "confirm_prompted"

        if act == "undo":
            rev = self.context.last_reversible
            if rev is not None and rev.undo_hotkey is None and rev.app_identity == fg_now:
                self.context.last_event = rev.undo_description
                _warn(rev.undo_description, 3.0, speak=True)
                return False, "irreversible_send"
            if rev is not None and rev.undo_hotkey is not None and rev.app_identity == fg_now:
                res = self.broker.execute(
                    ActionProposal(
                        action_id="undo",
                        operation="hotkey",
                        keys=rev.undo_hotkey,
                        target_identity=rev.target,
                        generation=generation,
                        utterance_id=utterance_id,
                        foreground_identity=fg_now,
                    ),
                    now=ts,
                )
                if res.ok:
                    self.context.last_reversible = None
                    self.context.last_event = f"Undid: {rev.undo_description}"
                    _warn(self.context.last_event, 2.0, speak=True)
                    return True, "verified_undo"
            _warn("No verified undo for this window — use Undo menu or Ctrl+Z manually", 2.8, speak=True)
            return False, "unverified_undo"

        if act == "scroll_down":
            res = self.broker.execute(
                ActionProposal(action_id=act, operation="scroll", scroll_dy=-5 * max(1, action.count), generation=generation, utterance_id=utterance_id, foreground_identity=fg_now),
                now=ts,
            )
        elif act == "scroll_up":
            res = self.broker.execute(
                ActionProposal(action_id=act, operation="scroll", scroll_dy=5 * max(1, action.count), generation=generation, utterance_id=utterance_id, foreground_identity=fg_now),
                now=ts,
            )
        elif act == "scroll_left":
            res = self.broker.execute(
                ActionProposal(action_id=act, operation="scroll", scroll_dx=-5 * max(1, action.count), generation=generation, utterance_id=utterance_id, foreground_identity=fg_now),
                now=ts,
            )
        elif act == "scroll_right":
            res = self.broker.execute(
                ActionProposal(action_id=act, operation="scroll", scroll_dx=5 * max(1, action.count), generation=generation, utterance_id=utterance_id, foreground_identity=fg_now),
                now=ts,
            )
        elif act in _NAV_HOTKEYS:
            res = self.broker.execute(
                ActionProposal(
                    action_id=act,
                    operation="hotkey",
                    keys=_NAV_HOTKEYS[act],
                    target_identity=act,
                    generation=generation,
                    utterance_id=utterance_id,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )
            if res.ok and act in {"paste", "cut"}:
                self.context.last_reversible = ReversibleActionRecord(
                    action_id=act,
                    app_identity=fg_now,
                    target=act,
                    undo_hotkey=("ctrl", "z"),
                    undo_description=act,
                    ts=ts,
                )
        elif act in _NAV_KEYS:
            res = self.broker.execute(
                ActionProposal(
                    action_id=act,
                    operation="key",
                    key_name=_NAV_KEYS[act],
                    target_identity=act,
                    generation=generation,
                    utterance_id=utterance_id,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )
        elif act == "raw_left_click":
            res = self.broker.execute(
                ActionProposal(action_id=act, operation="mouse_click", mouse_button="left", click_count=1, generation=generation, utterance_id=utterance_id, foreground_identity=fg_now),
                now=ts,
            )
            if res.ok:
                _bump("clicks_executed")
        elif act == "raw_right_click":
            res = self.broker.execute(
                ActionProposal(action_id=act, operation="mouse_click", mouse_button="right", click_count=1, generation=generation, utterance_id=utterance_id, foreground_identity=fg_now),
                now=ts,
            )
            if res.ok:
                _bump("clicks_executed")
        elif act == "raw_double_click":
            res = self.broker.execute(
                ActionProposal(action_id=act, operation="mouse_click", mouse_button="left", click_count=2, generation=generation, utterance_id=utterance_id, foreground_identity=fg_now),
                now=ts,
            )
            if res.ok:
                _bump("clicks_executed")
        elif act == "find_text":
            r_hk = self.broker.execute(
                ActionProposal(action_id="find_text", operation="hotkey", keys=("ctrl", "f"), target_identity="find_bar", generation=generation, utterance_id=utterance_id, step_index=0, foreground_identity=fg_now),
                now=ts,
            )
            res = r_hk
            if r_hk.ok and action.target:
                res = self.broker.execute(
                    ActionProposal(action_id="find_text", operation="type_text", payload_text=action.target, submit=False, target_identity="find_bar", generation=generation, utterance_id=utterance_id, step_index=1, foreground_identity=fg_now),
                    now=ts,
                )
        elif act == "type_text":
            if not action.target:
                return False, "empty_text"
            dt_fn = getattr(self.screen_reader, "dictation_target", None) if self.screen_reader else None
            if callable(dt_fn):
                initial_target = dt_fn()
                if initial_target is None:
                    _warn("Select a non-sensitive text field before typing", 2.2, speak=True)
                    return False, "no_editable_target"
            res = self.broker.execute(
                ActionProposal(
                    action_id="type_text",
                    operation="type_text",
                    payload_text=action.target + " ",
                    submit=False,
                    target_identity="focused_field",
                    generation=generation,
                    utterance_id=utterance_id,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )
            if res.ok:
                _bump("dictations_typed")
                self.context.last_reversible = ReversibleActionRecord(
                    action_id="type_text",
                    app_identity=fg_now,
                    target=action.target,
                    undo_hotkey=("ctrl", "z"),
                    undo_description=f"typed '{action.target[:16]}'",
                    ts=ts,
                )
        else:
            return False, "unknown_nav_action"

        self._last_execution = res
        if not res.ok:
            _warn(res.detail, 2.5, speak=True)
            return False, res.reason
        self.context.last_event = f"Command sent: {act.replace('_', ' ')}"
        return True, res.outcome

    def _execute_resolved_open_or_switch(
        self,
        resolved: ResolvedTarget,
        action: ClassifiedAction,
        ts: float,
        generation: int,
        utterance_id: str | None,
        _bump: Callable[[str], None],
        _warn: Callable[[str, float], None],
        *,
        follow_app: bool,
    ) -> tuple[bool, str]:
        self.context.pending_numbers = None
        fg_now = self.foreground_identity()

        if resolved.kind == "app" and resolved.app_entry is not None and self.app_indexer is not None:
            res = self.broker.execute(
                ActionProposal(
                    action_id="open_app",
                    operation="launch_app",
                    target_identity=resolved.app_entry.name,
                    app_entry=resolved.app_entry,
                    generation=generation,
                    utterance_id=utterance_id,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )
            self._last_execution = res
            if res.ok:
                _bump("voice_apps_opened")
                self.context.last_opened_app = resolved.app_entry.name
                self.context.last_opened_ts = time.perf_counter()
                obs_ok = False
                if follow_app:
                    if self.async_focus_sync:
                        self._schedule_opened_context_sync(expected_name=resolved.app_entry.name)
                    else:
                        obs_ok = self.sync_opened_context_now(expected_name=resolved.app_entry.name)
                self.context.last_event = (
                    f"Opened: {resolved.app_entry.name}"
                    if obs_ok
                    else f"Command sent: open {resolved.app_entry.name}"
                )
                return True, "launched_app"

        if resolved.kind == "shortcut" and resolved.shortcut_cmd:
            res = self.broker.execute(
                ActionProposal(
                    action_id="open_app",
                    operation="launch_app",
                    target_identity=resolved.name,
                    shortcut_cmd=tuple(resolved.shortcut_cmd),
                    generation=generation,
                    utterance_id=utterance_id,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )
            self._last_execution = res
            if res.ok:
                _bump("voice_apps_opened")
                self.context.last_opened_app = resolved.name
                self.context.last_opened_ts = time.perf_counter()
                obs_ok = False
                if follow_app:
                    if self.async_focus_sync:
                        self._schedule_opened_context_sync(expected_name=resolved.name)
                    else:
                        obs_ok = self.sync_opened_context_now(expected_name=resolved.name)
                self.context.last_event = f"Opened: {resolved.name}" if obs_ok else f"Command sent: {resolved.name}"
                return True, "launched_shortcut"

        if resolved.kind == "window" and resolved.window_info is not None and self.app_indexer is not None:
            res = self.broker.execute(
                ActionProposal(
                    action_id="switch_app",
                    operation="focus_window",
                    target_identity=resolved.window_info.title,
                    window_info=resolved.window_info,
                    generation=generation,
                    utterance_id=utterance_id,
                    foreground_identity=fg_now,
                ),
                now=ts,
            )
            self._last_execution = res
            if res.ok:
                _bump("voice_windows_switched")
                self.context.foreground_app = resolved.window_info.title
                self.context.last_opened_app = resolved.window_info.title
                self.context.last_opened_ts = time.perf_counter()
                self.context.last_event = f"Switched: {resolved.window_info.title[:28]}"
                if follow_app:
                    self._schedule_opened_context_sync(expected_name=resolved.window_info.title, delay_sec=0.08)
                return True, "focused_window"

        if resolved.kind in {"ui_element", "ambiguous_ui"}:
            return self._execute_resolved_ui(
                resolved,
                action.action_canon,
                action.target,
                ts,
                generation,
                utterance_id,
                _bump,
                _warn,
            )

        _warn(resolved.search_notes or f'Not found: "{action.target}"', 2.5)
        return False, "not_found"

    def _execute_resolved_ui(
        self,
        resolved: ResolvedTarget,
        action_name: str,
        raw_query: str,
        ts: float,
        generation: int,
        utterance_id: str | None,
        _bump: Callable[[str], None],
        _warn: Callable[[str, float], None],
    ) -> tuple[bool, str]:
        if resolved.kind == "ui_element" and resolved.ui_element is not None:
            elem = resolved.ui_element
            if is_destructive_label(elem.name):
                self._prompt_confirmation(
                    phrase=f"{action_name} {elem.name}",
                    ts=ts,
                    warning_text=f"Say 'confirm' or 'yes' to click '{elem.name}' (or 'cancel')",
                    _bump=_bump,
                    _warn=_warn,
                    action_id=action_name if action_name in {"select_left", "select_double", "select_right"} else "select_left",
                    target_identity=elem.name,
                    ui_element=elem,
                    ui_button=resolved.button,
                    ui_count=resolved.count,
                    generation=generation,
                )
                return True, "confirm_prompted"
            ok = self._invoke_ui_element(
                elem,
                button=resolved.button,
                count=resolved.count,
                _bump=_bump,
                action_id=action_name if action_name in {"select_left", "select_double", "select_right", "focus_field"} else "select_left",
                generation=generation,
                utterance_id=utterance_id,
                target_identity=elem.name,
                now=ts,
            )
            if ok and elem.control_type == "TabItem":
                self._schedule_opened_context_sync(expected_name="", delay_sec=0.10)
            return ok, "clicked" if ok else "click_failed"

        if resolved.kind == "ambiguous_ui" and resolved.candidates:
            self.context.pending_numbers = ActiveNumberSelection(
                candidates=resolved.candidates,
                button=resolved.button,
                count=resolved.count,
                query=raw_query,
                expires_at=ts + self.cfg.voice_os.number_pick_timeout_sec,
                context_version=self.context.context_version,
            )
            _bump("voice_number_badges_shown")
            self.context.last_event = f"Disambiguate '{raw_query}'"
            _warn(f'Say "pick 1".."pick {len(resolved.candidates)}" for "{raw_query}"', 4.0)
            return True, "badges_shown"

        _warn(f'Not found on screen: "{raw_query}"', 2.2)
        return False, "not_found"

    def sync_opened_context_now(self, expected_name: str = "") -> bool:
        """Synchronously focus expected newly-opened window and refresh foreground UIA cache."""
        focused = False
        if expected_name and self.app_indexer is not None:
            win = self.app_indexer.find_running_window(expected_name)
            if win is not None:
                cur_title = self.screen_reader.get_foreground_title() if self.screen_reader else ""
                if expected_name.lower() not in (cur_title or "").lower():
                    focused = self.app_indexer.focus_window(win)
                else:
                    focused = True
        if self.screen_reader is not None:
            title = self.screen_reader.get_foreground_title()
            if title:
                self.context.foreground_app = title
            self.screen_reader.read_foreground_elements(force_refresh=True)
        return focused

    def _schedule_opened_context_sync(self, *, expected_name: str, delay_sec: float = 0.25) -> None:
        """Invalidate stale cache and ensure newly opened app/tab is focused & UIA-prewarmed."""
        if self.screen_reader is not None and hasattr(self.screen_reader, "invalidate_cache"):
            self.screen_reader.invalidate_cache()
        if sys.platform != "win32" or not self.async_focus_sync:
            return

        self._watch_gen += 1
        gen = self._watch_gen

        def _worker() -> None:
            time.sleep(max(0.05, delay_sec))
            if gen != self._watch_gen:
                return
            if expected_name and self.app_indexer is not None:
                for _ in range(10):
                    if gen != self._watch_gen:
                        return
                    win = self.app_indexer.find_running_window(expected_name)
                    if win is not None:
                        cur_title = self.screen_reader.get_foreground_title() if self.screen_reader else ""
                        if expected_name.lower() not in (cur_title or "").lower():
                            self.app_indexer.focus_window(win)
                        break
                    time.sleep(0.15)
            if self.screen_reader is not None:
                title = self.screen_reader.get_foreground_title()
                if title:
                    self.context.foreground_app = title
                self.screen_reader.read_foreground_elements(force_refresh=True)

        threading.Thread(target=_worker, name="VoiceOSContextSync", daemon=True).start()
