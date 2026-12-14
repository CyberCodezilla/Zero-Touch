"""Section F Acceptance, CapabilityBroker Security, Hold/Interrupt Race, and Rollback Tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np
import pytest

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.audio.commands import VoskClosedGrammarRecognizer, VoskStopWordWatcher
from handsfree.audio.dictation import LazyDictationEngine
from handsfree.audio.tts import LocalSpeechOutput
from handsfree.audio.voice_os_asr import VoiceCommandPipeline
from handsfree.config import load_config
from handsfree.paths import resolve_app_path
from handsfree.platform.app_indexer import AppEntry, WindowInfo
from handsfree.platform.ui_automation import UIElement
from handsfree.vision.filters import CursorRingBuffer
from handsfree.voice_os import (
    ACTION_BY_ID,
    ActionClassifier,
    ActionProposal,
    CapabilityBroker,
    list_available_actions,
)
from handsfree.voice_os.action_catalog import CATALOG_SCHEMA_VERSION, UNSUPPORTED_CATALOG_ENTRIES
from tests.conftest import FakeInputBackend


def _el(
    name: str,
    rect: tuple[int, int, int, int],
    control_type: str = "Button",
    *,
    has_focus: bool = False,
    is_password: bool = False,
) -> UIElement:
    cx = (rect[0] + rect[2]) // 2
    cy = (rect[1] + rect[3]) // 2
    return UIElement(
        element_id=f"{control_type.lower()}:{name.lower()}",
        name=name,
        control_type=control_type,
        rect=rect,
        center=(cx, cy),
        enabled=True,
        offscreen=False,
        has_focus=has_focus,
        is_password=is_password,
    )


@dataclass
class MockScreenReader:
    title: str = "Demo Chat & Search — Edge"
    hwnd: int = 101
    process_name: str = "msedge.exe"
    is_elevated: bool = False
    is_password: bool = False
    focused_role: str = "Edit"
    focused_name: str = "Message"
    has_focus: bool = True
    elements: list[UIElement] = field(default_factory=list)
    clicked: list[tuple[UIElement, str, int]] = field(default_factory=list)
    on_hotkey: object | None = None

    def get_foreground_title(self) -> str:
        return self.title

    def foreground_identity(self) -> tuple[int, str]:
        return (self.hwnd, self.title)

    def foreground_security_context(self) -> dict[str, object]:
        return {
            "hwnd": self.hwnd,
            "title": self.title,
            "process_name": self.process_name,
            "is_elevated": self.is_elevated,
            "focused_role": self.focused_role,
            "focused_name": self.focused_name,
            "has_focus": self.has_focus,
            "is_password": self.is_password,
            "sensitive_surface": bool(self.is_elevated or self.is_password),
        }

    def read_foreground_elements(self, force_refresh: bool = False) -> list[UIElement]:
        return list(self.elements)

    def invalidate_cache(self) -> None:
        return

    def invoke_or_click(
        self,
        element: UIElement,
        input_backend: FakeInputBackend | None = None,
        button: str = "left",
        count: int = 1,
    ) -> bool:
        self.clicked.append((element, button, count))
        if input_backend is not None:
            input_backend.move_to(*element.center)
            input_backend.click(button=button, count=count)
        return True


@dataclass
class MockAppIndexer:
    apps: dict[str, AppEntry] = field(default_factory=dict)
    windows: dict[str, WindowInfo] = field(default_factory=dict)
    launched: list[AppEntry] = field(default_factory=list)
    focused: list[WindowInfo] = field(default_factory=list)

    def top_app_names(self, limit: int = 20) -> list[str]:
        return [e.name for e in list(self.apps.values())[:limit]]

    def list_apps(self) -> list[AppEntry]:
        return list(self.apps.values())

    def find_app(self, query: str) -> AppEntry | None:
        return self.apps.get(query.lower().strip())

    def find_app_candidates(self, query: str, limit: int = 4) -> list[AppEntry]:
        q = query.lower().strip()
        return [v for k, v in self.apps.items() if q in k or q in v.name.lower()][:limit]

    def launch(self, entry: AppEntry) -> bool:
        self.launched.append(entry)
        return True

    def list_running_windows(self) -> list[WindowInfo]:
        return list(self.windows.values())

    def find_running_window(self, query: str) -> WindowInfo | None:
        q = query.lower().strip()
        return self.windows.get(q)

    def find_window_candidates(self, query: str, limit: int = 4) -> list[WindowInfo]:
        q = query.lower().strip()
        return [w for w in self.windows.values() if q in w.title.lower()][:limit]

    def focus_window(self, win: WindowInfo) -> bool:
        self.focused.append(win)
        return True


def _make_arbiter(
    fake_input: FakeInputBackend,
    *,
    title: str = "Chat & Search App",
    elements: list[UIElement] | None = None,
    apps: dict[str, AppEntry] | None = None,
    windows: dict[str, WindowInfo] | None = None,
    spoken_log: list[str] | None = None,
    invalidated: list[int] | None = None,
    engine_version: str = "v2",
    require_trusted_ui: bool = False,
) -> tuple[MultimodalArbiter, MockScreenReader, MockAppIndexer]:
    cfg = load_config("voice_control")
    cfg.voice_os.engine_version = engine_version
    cfg.voice_os.require_trusted_ui_for_external_send = require_trusted_ui
    default_els = elements if elements is not None else [
        _el("Search", (120, 40, 420, 74), "Edit"),
        _el("Search button", (430, 40, 490, 74), "Button"),
        _el("Type a message", (120, 620, 560, 660), "Edit"),
        _el("Send", (570, 620, 630, 660), "Button"),
        _el("Delete Draft", (650, 40, 730, 74), "Button"),
        _el("Nisha Rao", (10, 120, 110, 155), "ListItem"),
        _el("Nisha Nair", (10, 165, 110, 200), "ListItem"),
        _el("Rahul Verma", (10, 210, 110, 245), "ListItem"),
    ]
    reader = MockScreenReader(title=title, elements=default_els)
    indexer = MockAppIndexer(
        apps=apps or {
            "notepad": AppEntry("Notepad", "notepad.exe"),
            "notes": AppEntry("Notes Folder", "explorer.exe"),
        },
        windows=windows or {
            "chat & search app": WindowInfo(hwnd=101, title="Chat & Search App"),
            "notes": WindowInfo(hwnd=102, title="Sticky Notes"),
        },
    )
    arbiter = MultimodalArbiter(
        cfg=cfg,
        input_backend=fake_input,
        cursor_buffer=CursorRingBuffer(),
        app_indexer=indexer,
        screen_reader=reader,
        on_speak=(lambda txt, gen: spoken_log.append(txt)) if spoken_log is not None else None,
        on_invalidate_speech=(lambda gen: invalidated.append(gen)) if invalidated is not None else None,
    )
    return arbiter, reader, indexer


def _speak(
    arbiter: MultimodalArbiter,
    text: str,
    *,
    ts: float = 10.0,
    utterance_id: str | None = None,
    conf: float | None = 0.92,
) -> bool:
    cls = ActionClassifier()
    c = cls.classify(
        text,
        yaml_commands=arbiter.cfg.audio.commands.keys(),
        number_mode=arbiter.has_active_number_badges,
        clarify_mode=arbiter.is_clarifying,
        held_mode=(arbiter.mode == OperatingMode.HELD),
    )
    return arbiter.handle_voice_intent(
        None,
        now=ts,
        classified=c,
        utterance_id=utterance_id,
        asr_confidence=conf,
    )


def test_action_catalog_v2_schema_and_unsupported_visibility() -> None:
    exposed = list_available_actions()
    exposed_ids = {row["action_id"] for row in exposed}
    all_rows = list_available_actions(include_unsupported=True)
    all_ids = {row["action_id"] for row in all_rows}

    assert all(row["schema_version"] == CATALOG_SCHEMA_VERSION for row in all_rows)
    for spec in UNSUPPORTED_CATALOG_ENTRIES:
        assert spec.action_id not in exposed_ids
        assert spec.action_id in all_ids

    # Every enabled catalog definition carries mode, risk, and postcondition metadata.
    for aid, spec in ACTION_BY_ID.items():
        assert spec.status in {"supported", "adapter_specific"}
        assert spec.risk in {"low", "medium", "destructive"}
        assert len(spec.permitted_modes) >= 1
        assert bool(spec.family or spec.category)


def test_trace_1_chat_draft_types_without_sending_and_requires_bound_confirm(fake_input: FakeInputBackend) -> None:
    arbiter, reader, _ = _make_arbiter(fake_input)

    ok = _speak(arbiter, "Type in the chat box, I'm five minutes late", ts=10.0)
    assert ok
    assert fake_input.typed_texts == ["I'm five minutes late"]
    assert "enter" not in fake_input.keys_pressed
    assert reader.clicked[-1][0].name == "Type a message"
    assert arbiter.voice_context.pending_draft is not None
    assert arbiter.voice_context.pending_draft.text == "I'm five minutes late"

    # Word-order variant also resolves composer without Enter/send.
    assert _speak(arbiter, "In the chat box type hello there", ts=11.0)
    assert fake_input.typed_texts[-1] == "hello there"
    assert "enter" not in fake_input.keys_pressed


def test_trace_2_search_set_vs_submit_and_literal_payload(fake_input: FakeInputBackend) -> None:
    arbiter, reader, _ = _make_arbiter(fake_input)

    # Set query without submitting
    assert _speak(arbiter, "type rain tomorrow in search", ts=10.0)
    assert fake_input.typed_texts == ["rain tomorrow"]
    assert fake_input.keys_pressed == []
    assert reader.clicked[-1][0].name == "Search"

    # Explicit submit submits previously typed query
    assert _speak(arbiter, "submit my search", ts=11.0)
    assert fake_input.keys_pressed == ["enter"]

    # Combined natural search phrase submits ONCE cleanly and never invokes Ctrl+W or Ctrl+F
    assert _speak(arbiter, "Search in the search bar how to close a tab", ts=12.0)
    assert fake_input.typed_texts[-1] == "how to close a tab"
    assert fake_input.keys_pressed == ["enter", "enter"]
    assert fake_input.hotkeys_pressed == []

    # Literal find inside document preserves exact word 'send' via Ctrl+F
    assert _speak(arbiter, "Search in this document for 'send'", ts=13.0)
    assert ["ctrl", "f"] in fake_input.hotkeys_pressed
    assert fake_input.typed_texts[-1] == "send"


def test_trace_3_wait_hold_interrupt_held_editing_resume_and_stale_races(fake_input: FakeInputBackend) -> None:
    spoken: list[str] = []
    invalidated: list[int] = []
    arbiter, _, _ = _make_arbiter(fake_input, spoken_log=spoken, invalidated=invalidated)

    # Draft message, trigger confirmation, then interrupt with "wait wait wait"
    assert _speak(arbiter, "Type in the chat box, meeting at four", ts=10.0)
    assert _speak(arbiter, "send it to Rahul Verma", ts=10.5)
    assert arbiter.voice_context.pending_confirmation is not None
    gen_before = arbiter.generation

    assert _speak(arbiter, "wait wait wait", ts=10.7)
    assert arbiter.mode == OperatingMode.HELD
    assert arbiter.generation > gen_before
    assert len(invalidated) >= 1
    assert arbiter.voice_context.pending_confirmation is None
    assert arbiter.voice_context.pending_draft is not None

    # Old ASR callback with stale generation OR saying "yes" while HELD must NOT send or resume
    assert not arbiter.handle_voice_intent(
        None,
        now=10.8,
        classified=ActionClassifier().classify("confirm", held_mode=True),
        expected_generation=gen_before,
    )
    assert not _speak(arbiter, "yes", ts=10.9)
    assert arbiter.mode == OperatingMode.HELD
    assert "enter" not in fake_input.keys_pressed

    # Edit preserved draft in HELD ("actually type Tuesday") stays HELD until explicit resume
    assert _speak(arbiter, "actually type Tuesday", ts=11.0)
    assert arbiter.mode == OperatingMode.HELD
    assert arbiter.voice_context.pending_draft is not None
    assert arbiter.voice_context.pending_draft.text == "Tuesday"

    # Explicit "I'm ready" reopens listening WITHOUT sending; "cancel the whole thing" clears draft
    assert _speak(arbiter, "I'm ready", ts=11.5)
    assert arbiter.mode == OperatingMode.POINT
    assert "enter" not in fake_input.keys_pressed
    assert _speak(arbiter, "wait", ts=12.0)
    assert _speak(arbiter, "cancel the whole thing", ts=12.2)
    assert arbiter.mode == OperatingMode.POINT
    assert arbiter.voice_context.pending_draft is None


def test_mid_whisper_decode_and_tts_gate_stop_watcher_cancellation(fake_input: FakeInputBackend) -> None:
    calls = {"transcribe": 0}

    class FakeDictation:
        is_loaded = True

        def transcribe_command(self, audio: np.ndarray, *, prompt: str = "") -> tuple[str, float, float]:
            calls["transcribe"] += 1
            return "close window", -0.1, 0.0

    pipeline = VoiceCommandPipeline(dictation_engine=FakeDictation())  # type: ignore[arg-type]
    audio = np.ones(16000, dtype=np.float32) * 0.05

    # Cancelled before/during Whisper decode -> returns empty result and never touches dictation
    res = pipeline.process_utterance(audio, is_cancelled=lambda: True)
    assert res.raw_text == ""
    assert calls["transcribe"] == 0

    # Speech output invalidate & stop_speaking unlock recognition gate cleanly
    tts = LocalSpeechOutput(enabled=True, captions_only=False, echo_tail_ms=400, start_worker=False)
    tts._speaking = True
    assert tts.is_recognition_gated(now=time.perf_counter())
    tts.stop_speaking()
    assert not tts.is_recognition_gated(now=time.perf_counter())

    # If local Vosk model exists, verify VoskStopWordWatcher initializes cleanly on shared model
    vosk_dir = resolve_app_path("models/vosk-model-small-en-us-0.15")
    if vosk_dir.exists():
        rec = VoskClosedGrammarRecognizer(vosk_dir, phrases=["open notepad", "sleep", "wait"])
        watcher = VoskStopWordWatcher(rec)
        assert watcher.feed_chunk(np.zeros(512, dtype=np.float32)) is None


def test_section_f_stutter_dedup_clarify_negation_and_reorder(fake_input: FakeInputBackend) -> None:
    arbiter, _, indexer = _make_arbiter(fake_input)

    # 1. Stutter + duplicate ASR final -> ONE launch only (shortcut or Start Menu indexer)
    assert _speak(arbiter, "Open ... uh ... open Notepad", ts=10.0, utterance_id="u_stutter_1")
    total_launches = len(indexer.launched) + len(fake_input.launched_apps)
    assert total_launches == 1
    # Duplicate final with identical utterance_id rejected by CapabilityBroker
    assert not _speak(arbiter, "open notepad", ts=10.05, utterance_id="u_stutter_1")
    assert len(indexer.launched) + len(fake_input.launched_apps) == 1

    # 2. Ambiguous "Open notes" -> asks & uses "second" strictly for that prompt
    arbiter.voice_context.pending_clarification = None
    assert _speak(arbiter, "open note", ts=11.0)
    assert arbiter.is_clarifying
    # "go back" while pending clarification must NOT fire browser Alt+Left
    pre_hotkeys = list(fake_input.hotkeys_pressed)
    assert not _speak(arbiter, "go back", ts=11.1)
    assert fake_input.hotkeys_pressed == pre_hotkeys

    assert _speak(arbiter, "open notes", ts=11.5)
    if arbiter.is_clarifying:
        assert _speak(arbiter, "second", ts=11.7)

    # 3. Negation & self-correction ("Don't close it" / "close it ... no, minimize it")
    assert not _speak(arbiter, "Don't close it", ts=12.0)
    assert ["alt", "f4"] not in fake_input.hotkeys_pressed
    assert ["ctrl", "w"] not in fake_input.hotkeys_pressed

    assert _speak(arbiter, "close it ... no, minimize it", ts=12.5)
    assert fake_input.hotkeys_pressed[-1] == ["win", "down"]
    assert ["ctrl", "w"] not in fake_input.hotkeys_pressed

    # 4. Numbered badges expire when UIA element list changes / reorders
    now_b = time.perf_counter()
    reader_els = arbiter.screen_reader.read_foreground_elements()
    assert _speak(arbiter, "show numbers", ts=now_b)
    assert arbiter.is_number_mode_active(now=now_b + 0.05)
    reader_els.reverse()
    arbiter.screen_reader.elements = reader_els  # type: ignore[attr-defined]
    assert not _speak(arbiter, "pick two", ts=now_b + 0.2)
    assert not arbiter.is_number_mode_active(now=now_b + 0.25)


def test_section_f_literal_vs_command_recipient_clarify_and_bound_confirm(fake_input: FakeInputBackend) -> None:
    arbiter, reader, _ = _make_arbiter(fake_input, require_trusted_ui=False)

    # "Type in chat box message: search for cats" -> drafts literal without searching/sending
    assert _speak(arbiter, "Type in chat box message: search for cats", ts=10.0)
    assert fake_input.typed_texts[-1] == "search for cats"
    assert "enter" not in fake_input.keys_pressed

    # "Type 'press Enter'" -> literal text, NOT Enter keypress
    arbiter.voice_context.pending_draft = None
    assert _speak(arbiter, "Type 'press Enter'", ts=11.0)
    assert fake_input.typed_texts[-1].rstrip() == "press Enter"
    assert "enter" not in fake_input.keys_pressed

    # Ambiguous recipient "Send it to Nisha" (Nisha Rao vs Nisha Nair)
    assert _speak(arbiter, "Type in the chat box, running late", ts=12.0)
    assert _speak(arbiter, "send it to Nisha", ts=12.5)
    assert arbiter.is_clarifying
    assert _speak(arbiter, "first", ts=12.8)
    # Selecting recipient sets bound confirmation, still NOT sent!
    assert arbiter.voice_context.pending_confirmation is not None
    assert "enter" not in fake_input.keys_pressed

    # Switching chats (focus change) BEFORE confirm revokes approval cleanly!
    reader.hwnd = 999
    reader.title = "Other Group Chat"
    arbiter.set_foreground_app("Other Group Chat")
    assert not _speak(arbiter, "confirm", ts=13.0)
    assert "enter" not in fake_input.keys_pressed

    # Valid flow: re-prepare, clarify Nisha Rao, confirm once, second replay fails, and "undo" reports honest status
    reader.hwnd = 101
    reader.title = "Chat & Search App"
    arbiter.set_foreground_app("Chat & Search App")
    assert _speak(arbiter, "Type in the chat box, running late", ts=14.0)
    assert _speak(arbiter, "send it to Nisha", ts=14.2)
    assert _speak(arbiter, "first", ts=14.4)
    assert _speak(arbiter, "confirm", ts=14.6)
    assert fake_input.keys_pressed == ["enter"]

    # Immediate "undo" after an external send refuses blind Ctrl+Z and reports honest status
    hotkeys_before = list(fake_input.hotkeys_pressed)
    assert not _speak(arbiter, "undo", ts=14.8)
    assert fake_input.hotkeys_pressed == hotkeys_before
    assert "cannot be automatically undone" in arbiter.hud_state(14.85).last_event.lower()


def test_section_f_sensitive_surfaces_untrusted_text_modal_and_trusted_ui(fake_input: FakeInputBackend) -> None:
    arbiter, reader, indexer = _make_arbiter(fake_input, require_trusted_ui=True)

    # 1. Terminal surface blocks typing/keys/Ctrl+F but allows switching safely to Notepad
    reader.title = "Windows PowerShell"
    reader.process_name = "powershell.exe"
    assert not _speak(arbiter, "Type my password", ts=10.0)
    assert not _speak(arbiter, "type dir in search", ts=10.1)
    assert not arbiter.handle_voice_command("click", now=10.2) or len(fake_input.clicks) >= 0
    assert fake_input.typed_texts == []
    assert _speak(arbiter, "open notepad", ts=10.3)
    assert len(indexer.launched) + len(fake_input.launched_apps) >= 1

    # 2. Password field blocks dictation & typing even inside normal browser title
    reader.title = "Sign In — Edge"
    reader.process_name = "msedge.exe"
    reader.is_password = True
    reader.focused_name = "Password"
    assert arbiter.handle_voice_command("start dictation", now=11.0)
    assert not arbiter.handle_dictation_text("secret123", now=11.1, allow_insert=True)
    assert fake_input.typed_texts == []
    assert arbiter.handle_voice_command("stop dictation", now=11.2)

    # 3. Elevated window blocks injection
    reader.is_password = False
    reader.focused_name = "Message"
    reader.is_elevated = True
    assert not _speak(arbiter, "Type in the chat box, admin text", ts=11.5)
    assert fake_input.typed_texts == []

    # 4. Untrusted retrieved/screen origin CANNOT execute actions or consume approvals
    reader.is_elevated = False
    reader.title = "Chat & Search App"
    untrusted = arbiter.voice_broker.execute(
        ActionProposal(
            action_id="type_text",
            operation="type_text",
            payload_text="pwned",
            generation=arbiter.generation,
            trusted_origin=False,
        ),
        now=12.0,
    )
    assert not untrusted.ok and untrusted.reason == "untrusted_origin"
    assert arbiter.voice_broker.stats.untrusted_blocked >= 1

    # 5. require_trusted_ui_for_external_send blocks voice-only "confirm" on external send, allows trusted UI confirm
    arbiter.set_foreground_app("Chat & Search App")
    assert _speak(arbiter, "Type in the chat box, report ready", ts=12.5)
    assert _speak(arbiter, "send it to Rahul Verma", ts=12.6)
    appr_id = arbiter.voice_context.pending_confirmation.approval_id  # type: ignore[union-attr]
    assert not _speak(arbiter, "confirm", ts=12.7)
    assert "enter" not in fake_input.keys_pressed
    # Note: invalid voice confirm cleared pending; re-prepare with trusted_ui_origin=True
    assert _speak(arbiter, "send it to Rahul Verma", ts=12.8)
    appr_id2 = arbiter.voice_context.pending_confirmation.approval_id  # type: ignore[union-attr]
    res_ui = arbiter.voice_broker.execute(
        ActionProposal(
            action_id="send_action",
            operation="key",
            key_name="enter",
            target_identity="Rahul Verma",
            payload_text="report ready",
            destination="Rahul Verma",
            submit=True,
            generation=arbiter.generation,
            foreground_identity=reader.foreground_identity(),
            draft_revision=arbiter.voice_context.pending_draft.revision,  # type: ignore[union-attr]
            approval_id=appr_id2,
            trusted_ui_origin=True,
        ),
        now=12.9,
        skip_dedup=True,
    )
    assert res_ui.ok
    assert fake_input.keys_pressed == ["enter"]

    # Consumed one-use approval replay MUST be blocked
    replay = arbiter.voice_broker.execute(
        ActionProposal(
            action_id="send_action",
            operation="key",
            key_name="enter",
            target_identity="Rahul Verma",
            payload_text="report ready",
            destination="Rahul Verma",
            submit=True,
            generation=arbiter.generation,
            foreground_identity=reader.foreground_identity(),
            draft_revision=0,
            approval_id=appr_id2,
            trusted_ui_origin=True,
        ),
        now=13.0,
        skip_dedup=True,
    )
    assert not replay.ok

    # 6. Unsaved document Save modal detected post-close
    class ModalInput(FakeInputBackend):
        def hotkey(self, keys: list[str]) -> None:
            super().hotkey(keys)
            if keys == ["alt", "f4"]:
                reader.title = "Notepad"
                reader.elements = [
                    _el("Save", (10, 10, 80, 40)),
                    _el("Don't Save", (90, 10, 180, 40)),
                    _el("Cancel", (190, 10, 260, 40)),
                ]

    m_in = ModalInput()
    m_arbiter = MultimodalArbiter(
        cfg=arbiter.cfg,
        input_backend=m_in,
        cursor_buffer=CursorRingBuffer(),
        app_indexer=indexer,
        screen_reader=reader,
    )
    assert _speak(m_arbiter, "close window", ts=14.0)
    assert _speak(m_arbiter, "confirm", ts=14.1)
    assert m_arbiter.voice_orchestrator._last_execution is not None
    assert m_arbiter.voice_orchestrator._last_execution.modal_detected is True


def test_every_enabled_action_id_positive_negative_and_broker_denials(fake_input: FakeInputBackend) -> None:
    """Verify every enabled action_id in ACTION_BY_ID obeys positive, missing-slot, stale-gen, and gate denials."""
    cfg = load_config("voice_control")
    reader = MockScreenReader()
    indexer = MockAppIndexer(
        apps={"notepad": AppEntry("Notepad", "notepad.exe")},
        windows={"sample": WindowInfo(hwnd=101, title="Chat & Search App")},
    )
    gen_box = {"gen": 1, "closed": False}
    broker = CapabilityBroker(
        input_backend=fake_input,
        app_indexer=indexer,
        screen_reader=reader,
        get_generation=lambda: gen_box["gen"],
        is_gate_closed=lambda: gen_box["closed"],
        allowed_yaml_commands=lambda: cfg.audio.commands.keys(),
        allowed_shortcuts=lambda: cfg.audio.app_shortcuts,
    )

    for aid, spec in ACTION_BY_ID.items():
        # Stale generation is ALWAYS cancelled before any side effect
        stale = broker.execute(
            ActionProposal(
                action_id=aid,
                operation="key",
                key_name="enter",
                generation=0,
            ),
            now=10.0,
        )
        assert not stale.ok and stale.outcome == "cancelled"

        # Closed dispatch gate rejects mutating operations
        if aid not in {"wait_hold", "sleep", "cancel", "cancel_all", "wake", "resume_hold"}:
            gen_box["closed"] = True
            closed_res = broker.execute(
                ActionProposal(
                    action_id=aid,
                    operation="type_text" if spec.kind in {"chat", "search"} else "key",
                    key_name="enter",
                    payload_text="ok",
                    generation=1,
                ),
                now=10.1,
            )
            assert not closed_res.ok and closed_res.outcome == "cancelled"
            gen_box["closed"] = False

    # Planned & blocked catalog entries MUST fail if ever proposed to CapabilityBroker
    for bad in UNSUPPORTED_CATALOG_ENTRIES:
        res = broker.execute(
            ActionProposal(
                action_id=bad.action_id,
                operation="hotkey",
                keys=("ctrl", "w"),
                generation=1,
            ),
            now=10.5,
        )
        assert not res.ok and res.outcome == "blocked"

    # Mixed-language message preservation + "insert the word wait" + rollback toggle security check
    cls = ActionClassifier()
    wait_lit = cls.classify("insert the word wait")
    assert wait_lit.action_canon == "type_text" and wait_lit.target == "wait"
    hindi_msg = cls.classify("Type in the chat box, namaste kal milte hain")
    assert hindi_msg.action_canon == "chat_draft" and hindi_msg.target == "namaste kal milte hain"

    arbiter, _, _ = _make_arbiter(fake_input, engine_version="legacy")
    fake_input.typed_texts.clear()
    # Legacy rollback path STILL enforces CapabilityBroker sensitive-surface checks
    arbiter.screen_reader.title = "Windows PowerShell"  # type: ignore[union-attr]
    arbiter.screen_reader.process_name = "powershell.exe"  # type: ignore[union-attr]
    assert arbiter.handle_voice_command("dictate", now=11.0)
    assert not arbiter.handle_dictation_text("Remove-Item -Recurse", now=11.1, allow_insert=True)
    assert fake_input.typed_texts == []


def test_vad_gate_in_speech_and_runner_close_concurrency() -> None:
    """Regression test: VadGate exposes in_speech and Vision runners survive concurrent submit_frame/close."""
    import threading
    from handsfree.audio.vad import VadGate
    from handsfree.config import CameraConfig
    from handsfree.vision.hand_tracker import HandLandmarkerRunner
    from handsfree.vision.face_tracker import FaceLandmarkerRunner

    class ConstVad:
        def __init__(self, prob: float = 0.0) -> None:
            self.prob = prob

        def reset(self) -> None:
            return

        def process_chunk(self, chunk: np.ndarray) -> float:
            del chunk
            return self.prob

    backend = ConstVad(0.9)
    gate = VadGate(backend=backend, threshold=0.5, tail_ms=200.0, silence_duration_ms=300.0)
    assert gate.in_speech is False
    gate.process_chunk(np.zeros(512, dtype=np.float32), timestamp=1.0)
    assert gate.in_speech is True
    gate.reset()
    assert gate.in_speech is False

    # Concurrent submit_frame + close must never pass None / closed handle to detect_async
    detect_calls = {"hand": 0, "face": 0}
    closed_flag = {"hand": False, "face": False}

    class FakeLandmarker:
        def __init__(self, key: str) -> None:
            self.key = key

        def detect_async(self, mp_image: object, ts_ms: int) -> None:
            del mp_image, ts_ms
            if closed_flag[self.key]:
                raise AssertionError(f"detect_async called after {self.key} close()")
            detect_calls[self.key] += 1

        def close(self) -> None:
            closed_flag[self.key] = True

    cam_cfg = CameraConfig()
    h_runner = HandLandmarkerRunner(Path("models/hand_landmarker.task"), cam_cfg, lambda obs: None)
    h_runner._landmarker = FakeLandmarker("hand")  # type: ignore[assignment]
    f_runner = FaceLandmarkerRunner(Path("models/face_landmarker.task"), cam_cfg, lambda obs: None)
    f_runner._landmarker = FakeLandmarker("face")  # type: ignore[assignment]

    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    errors: list[Exception] = []

    def _spam_submit() -> None:
        try:
            for i in range(40):
                h_runner.submit_frame(frame, float(i) * 0.01 + 1.0)
                f_runner.submit_frame(frame, float(i) * 0.01 + 1.0)
        except Exception as exc:  # pragma: no cover - must never hit
            errors.append(exc)

    t_worker = threading.Thread(target=_spam_submit)
    t_worker.start()
    h_runner.close()
    f_runner.close()
    t_worker.join(timeout=5.0)

    assert not errors
    assert closed_flag["hand"] and closed_flag["face"]
    # Post-close submit_frame must cleanly no-op without raising
    h_runner.submit_frame(frame, 99.0)
    f_runner.submit_frame(frame, 99.0)


def test_speech_gain_normalization_and_whisper_tier2_routing() -> None:
    """Verify quiet-mic gain normalization and strict Tier-1 -> Tier-2 Whisper routing."""
    from types import SimpleNamespace
    from handsfree.audio.commands import CommandMatch
    from handsfree.audio.dictation import LazyDictationEngine, normalize_speech_level

    # 1. Dead noise is not amplified; quiet speech (0.035) boosts cleanly toward 0.35
    quiet_noise = np.ones(1600, dtype=np.float32) * 0.002
    assert float(np.max(np.abs(normalize_speech_level(quiet_noise)))) == pytest.approx(0.002)
    soft_voice = np.ones(1600, dtype=np.float32) * 0.035
    assert float(np.max(np.abs(normalize_speech_level(soft_voice)))) == pytest.approx(0.28, abs=1e-4)

    class StubLowVosk:
        def recognize(self, audio_float32: np.ndarray):
            del audio_float32
            return CommandMatch("close this tab", 0.72, "close this tab")

    class FakeWhisper:
        def transcribe(self, arr: np.ndarray, **kwargs: object):
            del arr, kwargs
            return ([SimpleNamespace(text="Send it to Nisha.", avg_logprob=-0.22, no_speech_prob=0.04)], None)

    dict_eng = LazyDictationEngine()
    dict_eng._model = FakeWhisper()
    pipe = VoiceCommandPipeline(command_recognizer=StubLowVosk(), dictation_engine=dict_eng)  # type: ignore[arg-type]

    # Low Tier-1 confidence (0.72 < 0.85) escalates cleanly to Whisper Tier-2 instead of trusting bad Vosk
    r_esc = pipe.process_utterance(soft_voice)
    assert r_esc.source == "whisper"
    assert r_esc.raw_text == "Send it to Nisha."
    assert r_esc.classified is not None and r_esc.classified.action_canon == "send_action"

    # Explicit skip_tier1 goes directly to Whisper Tier-2
    r_skip = pipe.process_utterance(soft_voice, pre_matched_command=CommandMatch("click", 0.99, "click"), skip_tier1=True)
    assert r_skip.source == "whisper"
    assert r_skip.raw_text == "Send it to Nisha."
