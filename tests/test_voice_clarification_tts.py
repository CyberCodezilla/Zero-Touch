"""Milestone 3 tests: Voice OS clarification dialogue, SAPI speech output, safety guards, and §3 oracle cases."""

from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np
import pytest

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.audio.tts import LocalSpeechOutput, SpeechCaption
from handsfree.audio.voice_os_asr import VoiceCommandPipeline
from handsfree.config import AppConfig
from handsfree.platform.app_indexer import AppEntry, WindowInfo
from handsfree.platform.ui_automation import UIElement
from handsfree.vision.filters import CursorRingBuffer
from handsfree.vision.gestures import GestureEvent
from handsfree.voice_os.action_catalog import ActionClassifier, normalize_utterance
from tests.conftest import FakeInputBackend


@dataclass
class _OracleScreenReader:
    title: str = "Google Chrome"
    hwnd: int = 101
    elements: list[UIElement] = field(default_factory=list)
    editable_target: tuple[int, tuple[int, ...]] | None = (101, (1, 2))
    clicked: list[tuple[UIElement, str, int]] = field(default_factory=list)

    def get_foreground_title(self) -> str:
        return self.title

    def foreground_identity(self) -> tuple[int, str]:
        return (self.hwnd, self.title)

    def dictation_target(self) -> tuple[int, tuple[int, ...]] | None:
        return self.editable_target

    def read_foreground_elements(self, force_refresh: bool = False) -> list[UIElement]:
        del force_refresh
        return list(self.elements)

    def invalidate_cache(self) -> None:
        pass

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
class _OracleAppIndexer:
    entries: list[AppEntry] = field(default_factory=list)
    windows: list[WindowInfo] = field(default_factory=list)
    launched: list[AppEntry] = field(default_factory=list)
    focused: list[WindowInfo] = field(default_factory=list)
    screen_reader: _OracleScreenReader | None = None

    def top_app_names(self, limit: int = 20) -> list[str]:
        return [e.name for e in self.entries[:limit]]

    def find_app(self, query: str) -> AppEntry | None:
        cands = self.find_app_candidates(query)
        return cands[0] if cands else None

    def find_app_candidates(self, query: str, min_score: float = 0.62, margin: float = 0.12) -> list[AppEntry]:
        q = query.lower().strip()
        hits = [e for e in self.entries if q in e.name.lower() or q in e.aliases]
        return hits

    def launch(self, entry: AppEntry) -> bool:
        self.launched.append(entry)
        if self.screen_reader is not None:
            self.screen_reader.title = entry.name
            self.screen_reader.hwnd += 1
        return True

    def find_running_window(self, query: str) -> WindowInfo | None:
        q = query.lower().strip()
        return next((w for w in self.windows if q in w.title.lower()), None)

    def focus_window(self, win: WindowInfo) -> bool:
        self.focused.append(win)
        if self.screen_reader is not None:
            self.screen_reader.title = win.title
            self.screen_reader.hwnd = win.hwnd
        return True


class _FakeSynth:
    def __init__(self, *, fail_speak: bool = False) -> None:
        self.calls: list[tuple[str, int]] = []
        self.fail_speak = fail_speak

    def Speak(self, text: str, flags: int = 0) -> None:
        self.calls.append((text, flags))
        if self.fail_speak and text:
            raise RuntimeError("SAPI COM device error")


def _make_arbiter(reader: _OracleScreenReader | None = None, indexer: _OracleAppIndexer | None = None):
    cfg = AppConfig(tracking_mode="voice")
    inj = FakeInputBackend()
    sr = reader or _OracleScreenReader()
    idx = indexer or _OracleAppIndexer(screen_reader=sr)
    spoken: list[str] = []
    arb = MultimodalArbiter(
        cfg,
        inj,
        CursorRingBuffer(),
        app_indexer=idx,
        screen_reader=sr,
        on_speak=lambda msg, _gen: spoken.append(msg),
    )
    arb.set_mode(OperatingMode.POINT, "Listening")
    pipe = VoiceCommandPipeline()
    return arb, inj, sr, idx, pipe, spoken


def test_oracle_ambiguous_open_notes_and_second_selection() -> None:
    sr = _OracleScreenReader(title="Desktop")
    idx = _OracleAppIndexer(
        entries=[
            AppEntry("Notepad", "notepad.exe", ("notepad", "notes")),
            AppEntry("OneNote", "onenote.exe", ("onenote", "notes")),
        ],
        screen_reader=sr,
    )
    arb, _, _, _, pipe, spoken = _make_arbiter(sr, idx)

    res1 = pipe.classify_transcript("open notes", clarify_mode=arb.is_clarifying)
    assert res1.classified is not None
    assert arb.handle_voice_intent(res1.intent, now=1.0, classified=res1.classified) is True
    assert arb.is_clarifying is True
    assert len(idx.launched) == 0
    assert any("Notepad" in s and "OneNote" in s for s in spoken)

    # Reply "second" picks OneNote cleanly ONLY from the open question
    res2 = pipe.classify_transcript("second", clarify_mode=arb.is_clarifying)
    assert res2.classified is not None
    assert arb.handle_voice_intent(res2.intent, now=1.5, classified=res2.classified) is True
    assert len(idx.launched) == 1
    assert idx.launched[0].name == "OneNote"
    assert arb.is_clarifying is False


def test_oracle_close_it_clarifies_and_requires_destructive_confirm() -> None:
    sr = _OracleScreenReader(title="Chrome - Report")
    arb, inj, _, _, pipe, spoken = _make_arbiter(sr)

    res = pipe.classify_transcript("close it", clarify_mode=arb.is_clarifying)
    assert arb.handle_voice_intent(res.intent, now=2.0, classified=res.classified) is True
    assert arb.is_clarifying is True
    assert len(inj.hotkeys_pressed) == 0
    assert any("tab" in s.lower() and "window" in s.lower() for s in spoken)

    # Choosing Option 2 ("whole window") MUST NOT close immediately — must confirm target!
    res_pick = pipe.classify_transcript("second", clarify_mode=arb.is_clarifying)
    assert arb.handle_voice_intent(res_pick.intent, now=2.4, classified=res_pick.classified) is True
    assert arb.is_clarifying is False
    assert arb.hud_state(2.5).pending_confirm_phrase is not None
    assert len(inj.hotkeys_pressed) == 0

    # Confirming now executes Alt+F4 once
    res_conf = pipe.classify_transcript("confirm", clarify_mode=arb.is_clarifying)
    assert arb.handle_voice_intent(res_conf.intent, now=2.8, classified=res_conf.classified) is True
    assert ["alt", "f4"] in inj.hotkeys_pressed


def test_oracle_negation_correction_and_save_as_distinct() -> None:
    arb, inj, _, _, pipe, _ = _make_arbiter()

    # 1. "Don't close Chrome" blocks dispatch completely
    neg = pipe.classify_transcript("Don't close Chrome")
    assert neg.classified is not None and neg.classified.negated is True
    assert arb.handle_voice_intent(neg.intent, now=1.0, classified=neg.classified) is False
    assert len(inj.hotkeys_pressed) == 0

    # 2. "No, the other one" outside pending choice performs zero actions
    outside = pipe.classify_transcript("No, the other one", clarify_mode=False)
    assert arb.handle_voice_intent(outside.intent, now=1.2, classified=outside.classified) is False

    # 3. Inside pending choice ("close it"), "No, the other one" selects alternate safely
    arb.handle_voice_intent(None, now=1.5, classified=pipe.classify_transcript("close it").classified)
    corr = pipe.classify_transcript("No, the other one", clarify_mode=arb.is_clarifying)
    assert corr.classified is not None and corr.classified.kind == "clarify_reply"
    arb.handle_voice_intent(corr.intent, now=1.8, classified=corr.classified)
    assert arb.hud_state(1.9).pending_confirm_phrase is not None  # picked option 2 (destructive confirm)
    arb.handle_voice_intent(None, now=2.0, classified=pipe.classify_transcript("cancel").classified)

    # 4. "Save as" -> Ctrl+Shift+S distinct from "Save" -> Ctrl+S
    sa = pipe.classify_transcript("save as")
    assert sa.classified is not None and sa.classified.action_canon == "save_as"
    arb.handle_voice_intent(sa.intent, now=3.0, classified=sa.classified)
    assert inj.hotkeys_pressed[-1] == ["ctrl", "shift", "s"]

    # 5. Uncertain acoustic/low-conf "save" asks instead of auto-saving
    low_save = pipe.classify_transcript("save")
    assert arb.handle_voice_intent(low_save.intent, now=4.0, classified=low_save.classified, asr_confidence=0.45) is True
    assert arb.is_clarifying is True
    assert len(inj.hotkeys_pressed) == 1  # ctrl+s was NOT pressed blindly


def test_oracle_stale_click_that_and_literal_dictation_focus_change() -> None:
    sr = _OracleScreenReader(title="Editor", hwnd=50)
    arb, inj, _, _, pipe, _ = _make_arbiter(sr)

    # Anchor deictic target at (400, 300), then move cursor > 24 px -> reject stale "click that"
    arb.inject_pointer(400, 300, arb.generation, time.perf_counter())
    arb.anchor_deictic_pointer(ts=1.0)
    arb.inject_pointer(480, 340, arb.generation, time.perf_counter())
    stale_act = pipe.classify_transcript("click that").classified
    assert arb.handle_voice_intent(None, now=1.2, classified=stale_act) is False
    assert len(inj.clicks) == 0

    # Unmoved pointer & stable focus executes click
    arb.anchor_deictic_pointer(ts=2.0)
    assert arb.handle_voice_intent(None, now=2.1, classified=stale_act) is True
    assert len(inj.clicks) == 1

    # "Type 'close tab'" inserts literal text without Ctrl+W; discards on non-editable/missing target
    lit = pipe.classify_transcript("Type 'close tab'").classified
    assert lit is not None and lit.action_canon == "type_text" and lit.target == "close tab"
    assert arb.handle_voice_intent(None, now=3.0, classified=lit) is True
    assert inj.typed_texts[-1] == "close tab "
    assert ["ctrl", "w"] not in inj.hotkeys_pressed

    # Focus moves away from editable field -> discards literal typing safely
    sr.editable_target = None
    assert arb.handle_voice_intent(None, now=3.5, classified=lit) is False
    assert len(inj.typed_texts) == 1

    # Also test Dictation mode focus-change discard in arbiter
    arb.handle_voice_intent(None, now=4.0, classified=pipe.classify_transcript("dictate").classified)
    assert arb.mode == OperatingMode.DICTATION
    assert arb.handle_dictation_text("close tab", now=4.1, allow_insert=False) is False
    assert arb.handle_dictation_text("close tab", now=4.2, allow_insert=True) is True
    assert inj.typed_texts[-1] == "close tab "


def test_oracle_compound_send_and_undo_and_clarify_retry_limit() -> None:
    sr = _OracleScreenReader(title="Desktop", hwnd=10)
    idx = _OracleAppIndexer(
        entries=[
            AppEntry("Google Chrome", "chrome.exe", ("chrome", "google chrome")),
            AppEntry("Notepad", "notepad.exe", ("notepad",)),
        ],
        screen_reader=sr,
    )
    arb, inj, _, _, pipe, spoken = _make_arbiter(sr, idx)

    # 1. "Open Chrome and send this" opens Chrome, NEVER infers consent to send!
    comp = pipe.classify_transcript("Open Chrome and send this")
    assert comp.classified is not None
    arb.handle_voice_intent(comp.intent, now=1.0, classified=comp.classified)
    assert len(idx.launched) == 1 and idx.launched[0].name == "Google Chrome"
    assert len(inj.hotkeys_pressed) == 0
    assert any("recipient" in s.lower() or "send" in s.lower() for s in spoken)

    # 2. Verified undo: without matching prior reversible edit in active app, explain rather than blind Ctrl+Z
    sr.title = "Google Chrome"
    undo_c = pipe.classify_transcript("undo").classified
    assert arb.handle_voice_intent(None, now=2.0, classified=undo_c) is False
    assert len(inj.hotkeys_pressed) == 0

    # After closing a tab inside Chrome, verified undo triggers Ctrl+Shift+T cleanly
    close_c = pipe.classify_transcript("close this tab").classified
    assert arb.handle_voice_intent(None, now=2.2, classified=close_c) is True
    assert inj.hotkeys_pressed[-1] == ["ctrl", "w"]
    assert arb.handle_voice_intent(None, now=2.4, classified=undo_c) is True
    assert inj.hotkeys_pressed[-1] == ["ctrl", "shift", "t"]

    # 3. Bare "yes" outside confirmation performs no action; dedup utterance_id blocks duplicate
    yes_c = pipe.classify_transcript("yes").classified
    assert arb.handle_voice_intent(None, now=3.0, classified=yes_c, utterance_id="u_100") is False
    nav_c = pipe.classify_transcript("scroll down").classified
    assert arb.handle_voice_intent(None, now=3.1, classified=nav_c, utterance_id="u_200") is True
    assert arb.handle_voice_intent(None, now=3.2, classified=nav_c, utterance_id="u_200") is False

    # 4. Clarification 2-retry exhaustion stops speaking and leaves visual options
    arb.handle_voice_intent(None, now=4.0, classified=pipe.classify_transcript("close it").classified)
    assert arb.is_clarifying is True
    arb.handle_voice_intent(None, now=4.2, classified=pipe.classify_transcript("what?", clarify_mode=arb.is_clarifying).classified)
    arb.handle_voice_intent(None, now=4.4, classified=pipe.classify_transcript("huh?", clarify_mode=arb.is_clarifying).classified)
    assert arb.voice_context.pending_clarification is not None
    assert arb.voice_context.pending_clarification.exhausted_show_options is True


def test_oracle_cross_modality_single_click_and_local_sapi_tts() -> None:
    # Command & pinch select the same button within 200ms lock -> arbiter emits ONE click
    cfg = AppConfig(tracking_mode="hand")
    inj_cm = FakeInputBackend()
    arb_cm = MultimodalArbiter(cfg, inj_cm, CursorRingBuffer())
    arb_cm.set_mode(OperatingMode.POINT, "Ready")
    arb_cm.handle_gesture_event(
        GestureEvent(gesture_name="hand_index_pinch", action="left_click", channel="hand", phase="trigger", timestamp=5.0, onset_timestamp=4.95, score=0.95)
    )
    arb_cm.handle_voice_command("click", now=5.05)  # blocked inside 200ms cross-modality lock!
    assert len(inj_cm.clicks) == 1

    captions: list[SpeechCaption] = []
    fake = _FakeSynth()
    tts = LocalSpeechOutput(
        enabled=True,
        captions_only=False,
        echo_tail_ms=350.0,
        on_caption=captions.append,
        synth_factory=lambda: fake,
        start_worker=False,
    )

    cap1 = tts.speak("Close this tab or the whole window?", generation=1, coalesce_sec=2.0, now=10.0)
    assert cap1.spoken is True
    assert len(captions) == 1
    assert len([c for c in fake.calls if c[0]]) == 1
    assert tts.is_recognition_gated() is True  # echo tail active right after speaking

    # Duplicate repeat inside coalesce window still shows caption or skips duplicate audio
    cap2 = tts.speak("Close this tab or the whole window?", generation=1, coalesce_sec=2.0, now=10.5)
    assert cap2.spoken is False
    assert len([c for c in fake.calls if c[0]]) == 1

    # Captions-only mode disables audio synthesis and never gates mic
    tts.set_captions_only(True)
    cap3 = tts.speak("Listening only caption", generation=2, now=12.0)
    assert cap3.spoken is False
    assert len([c for c in fake.calls if c[0]]) == 1
    assert tts.last_caption is not None and tts.last_caption.text == "Listening only caption"
    assert tts.is_recognition_gated() is False

    # Stop control purges synthesis and reopens mic immediately
    tts.set_captions_only(False)
    tts.speak("Pick one", generation=3, now=15.0)
    tts.stop_speaking()
    assert tts.is_recognition_gated() is False
    assert fake.calls[-1][1] & 2  # _SVSF_PURGE_BEFORE_SPEAK

    # Captions STILL render immediately even if SAPI COM throws!
    failing = _FakeSynth(fail_speak=True)
    cap_err: list[SpeechCaption] = []
    tts_err = LocalSpeechOutput(
        enabled=True,
        on_caption=cap_err.append,
        synth_factory=lambda: failing,
        start_worker=False,
    )
    tts_err.speak("Fallback caption survives error", generation=1, now=1.0)
    assert len(cap_err) == 1 and cap_err[0].text == "Fallback caption survives error"
