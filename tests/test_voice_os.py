"""Comprehensive tests for Voice OS desktop control."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np
import pytest

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.audio.commands import CommandMatch, VoskClosedGrammarRecognizer
from handsfree.audio.dictation import LazyDictationEngine
from handsfree.audio.intent_parser import parse_voice_intent
from handsfree.audio.vad import VadGate
from handsfree.audio.voice_os_asr import (
    VoiceCommandPipeline,
    build_dynamic_voice_phrases,
    build_whisper_context_prompt,
)
from handsfree.config import load_config
from handsfree.platform.app_indexer import AppEntry, WindowInfo, WindowsAppIndexer
from handsfree.platform.screen_grounder import ElementGrounder, is_destructive_label
from handsfree.platform.ui_automation import UIElement
from handsfree.vision.filters import CursorRingBuffer
from handsfree.voice_os import ActionClassifier, SystemTargetResolver, list_available_actions
from tests.conftest import FakeInputBackend


@dataclass
class FakeScreenReader:
    title: str = "Sample App"
    elements: list[UIElement] | None = None
    clicked: list[tuple[UIElement, str, int]] | None = None
    invalidations: int = 0

    def __post_init__(self) -> None:
        if self.elements is None:
            self.elements = []
        if self.clicked is None:
            self.clicked = []

    def get_foreground_title(self) -> str:
        return self.title

    def read_foreground_elements(self, force_refresh: bool = False) -> list[UIElement]:
        return list(self.elements or [])

    def invalidate_cache(self) -> None:
        self.invalidations += 1

    def invoke_or_click(
        self,
        element: UIElement,
        input_backend: FakeInputBackend | None = None,
        button: str = "left",
        count: int = 1,
    ) -> bool:
        assert self.clicked is not None
        self.clicked.append((element, button, count))
        if input_backend is not None:
            input_backend.move_to(*element.center)
            input_backend.click(button=button, count=count)
        return True


@dataclass
class FakeAppIndexer:
    apps: dict[str, AppEntry]
    windows: dict[str, WindowInfo]
    launched: list[AppEntry] | None = None
    focused: list[WindowInfo] | None = None

    def __post_init__(self) -> None:
        if self.launched is None:
            self.launched = []
        if self.focused is None:
            self.focused = []

    def top_app_names(self, limit: int = 20) -> list[str]:
        return [entry.name for entry in list(self.apps.values())[:limit]]

    def find_app(self, query: str) -> AppEntry | None:
        q = query.lower().strip()
        return self.apps.get(q)

    def launch(self, entry: AppEntry) -> bool:
        assert self.launched is not None
        self.launched.append(entry)
        return True

    def find_running_window(self, query: str) -> WindowInfo | None:
        q = query.lower().strip()
        return self.windows.get(q)

    def focus_window(self, win: WindowInfo) -> bool:
        assert self.focused is not None
        self.focused.append(win)
        return True


class _StubVoskRecognizer:
    def __init__(self, match: CommandMatch | None = None) -> None:
        self.match = match
        self.calls = 0

    def recognize(self, _audio: np.ndarray) -> CommandMatch | None:
        self.calls += 1
        return self.match


class _FakeWhisperModel:
    def __init__(self, segments: list[SimpleNamespace]) -> None:
        self.segments = segments
        self.last_initial_prompt: str | None = None

    def transcribe(
        self,
        _audio: np.ndarray,
        language: str = "en",
        beam_size: int = 1,
        vad_filter: bool = False,
        initial_prompt: str | None = None,
        condition_on_previous_text: bool = True,
    ):
        self.last_initial_prompt = initial_prompt
        return iter(self.segments), None


def _el(name: str, rect: tuple[int, int, int, int], ctype: str = "Button") -> UIElement:
    l, t, r, b = rect
    return UIElement(
        element_id=name.lower().replace(" ", "-"),
        name=name,
        control_type=ctype,
        rect=rect,
        center=((l + r) // 2, (t + b) // 2),
    )


def test_parse_voice_intent_desktop_operations() -> None:
    open_it = parse_voice_intent("Please open Visual Studio Code right now")
    assert open_it is not None
    assert open_it.kind == "open_app"
    assert open_it.target == "visual studio code"

    sw_it = parse_voice_intent("switch to Chrome")
    assert sw_it is not None
    assert sw_it.kind == "switch_app"
    assert sw_it.target == "chrome"

    sel_it = parse_voice_intent("select Downloads button")
    assert sel_it is not None
    assert sel_it.kind == "select_element"
    assert sel_it.action == "select_left"
    assert sel_it.target == "downloads"

    dbl_it = parse_voice_intent("double click README")
    assert dbl_it is not None
    assert dbl_it.kind == "select_element"
    assert dbl_it.action == "select_double"
    assert dbl_it.target == "readme"

    rgt_it = parse_voice_intent("right click Settings")
    assert rgt_it is not None
    assert rgt_it.kind == "select_element"
    assert rgt_it.action == "select_right"
    assert rgt_it.target == "settings"

    close_tab = parse_voice_intent("close this tab")
    assert close_tab is not None
    assert close_tab.kind == "tab_window"
    assert close_tab.action == "close_tab"
    assert close_tab.is_destructive is False

    close_win = parse_voice_intent("close window")
    assert close_win is not None
    assert close_win.kind == "tab_window"
    assert close_win.action == "close_window"
    assert close_win.is_destructive is True

    assert parse_voice_intent("pick two").count == 2  # type: ignore[union-attr]
    assert parse_voice_intent("2", number_mode=False) is None
    assert parse_voice_intent("2", number_mode=True).count == 2  # type: ignore[union-attr]

    mode_it = parse_voice_intent("voice mode")
    assert mode_it is not None
    assert mode_it.kind == "mode"
    assert mode_it.action == "voice_mode"


def test_app_indexer_aliases_and_matching(tmp_path) -> None:
    indexer = WindowsAppIndexer(cache_path=tmp_path / "app_cache.json")
    indexer._merge_start_apps(
        [
            {"Name": "Spotify Music", "AppID": "SpotifyAB.SpotifyMusic!Spotify"},
            {"Name": "OBS Studio 64bit", "AppID": "OBS.Studio"},
        ]
    )

    assert indexer.find_app("notepad") is not None
    assert indexer.find_app("spotify").app_id == "SpotifyAB.SpotifyMusic!Spotify"  # type: ignore[union-attr]
    assert indexer.find_app("obs studio").app_id == "OBS.Studio"  # type: ignore[union-attr]
    assert indexer.find_app("totallynonexistentappxyz") is None


def test_screen_grounder_fuzzy_phonetic_ambiguity_and_destructive() -> None:
    grounder = ElementGrounder()
    elements = [
        _el("Save...", (10, 10, 90, 40)),
        _el("Send", (100, 10, 180, 40)),
        _el("1. Move Here", (20, 60, 150, 100)),
        _el("Delete Alpha", (10, 120, 120, 150)),
        _el("Delete Beta", (140, 120, 250, 150)),
    ]

    res_save = grounder.ground("save", elements)
    assert res_save.status == "matched"
    assert res_save.selected is not None and res_save.selected.name == "Save..."

    # Soundex + fuzzy recovery ("sent" -> "Send")
    res_send = grounder.ground("sent", elements)
    assert res_send.status == "matched"
    assert res_send.selected is not None and res_send.selected.name == "Send"

    # Tutorial target containment ("move here" -> "1. Move Here")
    res_move = grounder.ground("move here", elements)
    assert res_move.status == "matched"
    assert res_move.selected is not None and res_move.selected.name == "1. Move Here"

    # Ambiguous match produces candidates for [1..N] overlay
    res_del = grounder.ground("delete", elements)
    assert res_del.status == "ambiguous"
    assert len(res_del.candidates) == 2

    # Unrelated label rejected
    assert grounder.ground("banana", elements).status == "not_found"

    assert is_destructive_label("Delete Account")
    assert is_destructive_label("Format Drive")
    assert is_destructive_label("Pay Now")
    assert not is_destructive_label("Save File")


def test_whisper_prompt_biasing_and_noise_gating() -> None:
    prompt = build_whisper_context_prompt(
        screen_labels=["Test Alpha", "Save...", "Submit Order"],
        app_names=["Notepad", "Spotify"],
    )
    assert "Test Alpha" in prompt
    assert "Spotify" in prompt

    # High no_speech_prob gets gated out cleanly
    noisy_model = _FakeWhisperModel(
        [SimpleNamespace(text="thank you", avg_logprob=-0.4, no_speech_prob=0.88)]
    )
    engine = LazyDictationEngine()
    engine._model = noisy_model
    txt, _lp, nsp = engine.transcribe_with_meta(np.ones(1600, dtype=np.float32), initial_prompt=prompt)
    assert txt == ""
    assert nsp > 0.65
    assert noisy_model.last_initial_prompt == prompt

    # Low avg_logprob gets gated out cleanly
    garbled_model = _FakeWhisperModel(
        [SimpleNamespace(text="blah", avg_logprob=-1.45, no_speech_prob=0.10)]
    )
    engine._model = garbled_model
    txt2, lp2, _ = engine.transcribe_with_meta(np.ones(1600, dtype=np.float32))
    assert txt2 == ""
    assert lp2 < -1.15


def test_hybrid_asr_tier1_vosk_and_tier2_whisper_escalation() -> None:
    vosk_reflex = _StubVoskRecognizer(CommandMatch("close this tab", 0.95, "close this tab"))
    whisper_model = _FakeWhisperModel(
        [SimpleNamespace(text="select Test Alpha", avg_logprob=-0.2, no_speech_prob=0.05)]
    )
    dict_eng = LazyDictationEngine()
    dict_eng._model = whisper_model

    pipeline = VoiceCommandPipeline(command_recognizer=vosk_reflex, dictation_engine=dict_eng)
    audio = np.ones(3200, dtype=np.float32) * 0.1

    # Tier 1 hit: does NOT call Whisper
    r1 = pipeline.process_utterance(audio, screen_labels=["Test Alpha"], app_names=["Notepad"])
    assert r1.source == "vosk"
    assert r1.intent is not None and r1.intent.action == "close_tab"
    assert whisper_model.last_initial_prompt is None

    # Tier 1 miss -> Tier 2 Whisper with live screen prompt biasing
    vosk_miss = _StubVoskRecognizer(None)
    pipeline2 = VoiceCommandPipeline(command_recognizer=vosk_miss, dictation_engine=dict_eng)
    r2 = pipeline2.process_utterance(audio, screen_labels=["Test Alpha"], app_names=["Notepad"])
    assert r2.source == "whisper"
    assert r2.intent is not None and r2.intent.kind == "select_element"
    assert r2.intent.target == "test alpha"
    assert whisper_model.last_initial_prompt is not None and "Test Alpha" in whisper_model.last_initial_prompt


def test_arbiter_voice_os_end_to_end_flows(fake_input: FakeInputBackend) -> None:
    cfg = load_config("voice_control")
    assert cfg.tracking_mode == "voice"
    assert cfg.voice_os.enabled is True
    assert cfg.voice_os.keep_whisper_hot_in_voice_mode is True

    reader = FakeScreenReader(
        title="Mock Explorer",
        elements=[
            _el("Downloads", (50, 100, 170, 130)),
            _el("Open File", (200, 100, 300, 130)),
            _el("Delete Draft", (320, 100, 440, 130)),
            _el("Item Copy", (50, 200, 150, 230)),
            _el("Item Paste", (170, 200, 270, 230)),
        ],
    )
    indexer = FakeAppIndexer(
        apps={"notepad": AppEntry("Notepad", "notepad.exe")},
        windows={"explorer": WindowInfo(hwnd=1234, title="File Explorer")},
    )
    switched: list[str] = []

    arbiter = MultimodalArbiter(
        cfg=cfg,
        input_backend=fake_input,
        cursor_buffer=CursorRingBuffer(),
        app_indexer=indexer,
        screen_reader=reader,
        on_switch_profile=switched.append,
    )

    # Voice mode must never emit false FACE LOST warning
    assert "FACE LOST" not in arbiter.hud_state(now=1.0).warning

    # 1. Close this tab executes Ctrl+W immediately (reversible)
    assert arbiter.handle_voice_intent(parse_voice_intent("close this tab"), now=10.0)  # type: ignore[arg-type]
    assert fake_input.hotkeys_pressed[-1] == ["ctrl", "w"]
    assert arbiter.stats.voice_tabs_closed == 1

    # 2. Close window requires confirmation before Alt+F4
    assert arbiter.handle_voice_intent(parse_voice_intent("close window"), now=11.0)  # type: ignore[arg-type]
    assert arbiter.stats.confirmations_prompted == 1
    assert fake_input.hotkeys_pressed[-1] == ["ctrl", "w"]
    assert arbiter.handle_voice_intent(parse_voice_intent("confirm"), now=12.0)  # type: ignore[arg-type]
    assert fake_input.hotkeys_pressed[-1] == ["alt", "f4"]

    assert arbiter.handle_voice_intent(parse_voice_intent("close window"), now=12.1)
    reader.title = "Different window"
    before = list(fake_input.hotkeys_pressed)
    assert not arbiter.handle_voice_intent(parse_voice_intent("confirm"), now=12.2)
    assert fake_input.hotkeys_pressed == before

    # 3. Open app & switch running window
    assert arbiter.handle_voice_intent(parse_voice_intent("open notepad"), now=13.0)  # type: ignore[arg-type]
    assert len(indexer.launched or []) == 1 and indexer.launched[0].name == "Notepad"
    assert arbiter.handle_voice_intent(parse_voice_intent("switch to explorer"), now=14.0)  # type: ignore[arg-type]
    assert len(indexer.focused or []) == 1 and indexer.focused[0].title == "File Explorer"

    # 4. Select screen element executes real click + flash rect
    assert arbiter.handle_voice_intent(parse_voice_intent("select downloads"), now=15.0)  # type: ignore[arg-type]
    assert reader.clicked[-1][0].name == "Downloads"
    assert fake_input.clicks[-1] == ("left", 1, (110, 115))
    assert arbiter.hud_state(now=15.05).flash_rect == (50, 100, 170, 130)

    # 5. Destructive UI button prompts confirmation before click
    pre_clicks = len(fake_input.clicks)
    assert arbiter.handle_voice_intent(parse_voice_intent("select delete draft"), now=16.0)  # type: ignore[arg-type]
    assert len(fake_input.clicks) == pre_clicks
    assert arbiter.handle_voice_intent(parse_voice_intent("yes"), now=16.5)  # type: ignore[arg-type]
    assert len(fake_input.clicks) == pre_clicks + 1
    assert reader.clicked[-1][0].name == "Delete Draft"

    # 6. Ambiguous query ("item") populates [1..N] badges, then "pick 2" clicks candidate #2
    assert arbiter.handle_voice_intent(parse_voice_intent("select item"), now=17.0)  # type: ignore[arg-type]
    hud = arbiter.hud_state(now=17.1)
    assert len(hud.number_badges) == 2
    assert arbiter.is_number_mode_active(now=17.1)
    assert arbiter.handle_voice_intent(parse_voice_intent("2", number_mode=True), now=17.5)  # type: ignore[arg-type]
    assert reader.clicked[-1][0].name == "Item Paste"
    assert not arbiter.is_number_mode_active(now=17.6)

    # 7. Paused sandbox safety vs normal paused block
    arbiter.set_mode(OperatingMode.PAUSED, "Sandbox")
    assert not arbiter.handle_voice_intent(parse_voice_intent("open notepad"), now=18.0, sandbox_practice=True)
    previous_clicks = list(reader.clicked)
    assert not arbiter.handle_voice_intent(parse_voice_intent("select downloads"), now=18.5, sandbox_practice=True)
    assert arbiter.handle_voice_intent(parse_voice_intent("select Test Alpha"), now=18.6, sandbox_practice=True)
    assert reader.clicked == previous_clicks

    # 8. Profile mode switch ("hand mode")
    assert not arbiter.handle_voice_intent(parse_voice_intent("hand mode"), now=18.9)
    arbiter.toggle_pause()
    assert arbiter.handle_voice_intent(parse_voice_intent("hand mode"), now=19.0)  # type: ignore[arg-type]
    assert switched == ["hand_control"]


def test_action_catalog_listing_domain_hints_and_fuzzy_recovery() -> None:
    all_actions = list_available_actions()
    action_ids = {row["action_id"] for row in all_actions}
    assert {"open_app", "switch_app", "select_left", "close_tab", "new_tab", "show_numbers", "pick_number"}.issubset(action_ids)
    assert len(list_available_actions(category="tab_control")) >= 5

    clf = ActionClassifier()
    tab_open = clf.classify("please open youtube tab")
    assert tab_open is not None
    assert tab_open.action_canon == "open_app"
    assert tab_open.target == "youtube"
    assert tab_open.target_hint == "tab"

    app_open = clf.classify("launch spotify app right now")
    assert app_open is not None
    assert app_open.action_canon == "open_app"
    assert app_open.target == "spotify"
    assert app_open.target_hint == "app"

    # Fuzzy ASR typo recovery on action verb & phrase
    fuzzy_open = clf.classify("opn notepad")
    assert fuzzy_open is not None and fuzzy_open.action_canon == "open_app" and fuzzy_open.target == "notepad"
    fuzzy_click = clf.classify("clik downloads")
    assert fuzzy_click is not None and fuzzy_click.action_canon == "select_left" and fuzzy_click.target == "downloads"
    fuzzy_tab = clf.classify("clos this tab")
    assert fuzzy_tab is not None and fuzzy_tab.action_canon == "close_tab"


def test_system_target_resolver_cross_domain_and_active_tab_search() -> None:
    elements = [
        _el("Google", (10, 10, 120, 40), ctype="TabItem"),
        _el("YouTube", (130, 10, 240, 40), ctype="TabItem"),
        _el("Downloads", (40, 120, 160, 150), ctype="ListItem"),
    ]
    reader = FakeScreenReader(title="Google - Chrome", elements=elements)
    indexer = FakeAppIndexer(
        apps={"notepad": AppEntry("Notepad", "notepad.exe")},
        windows={"chrome": WindowInfo(hwnd=100, title="Google - Chrome")},
    )
    resolver = SystemTargetResolver(app_indexer=indexer, screen_reader=reader)

    # Installed app opens via AppIndexer
    res_app = resolver.resolve_open("notepad")
    assert res_app.kind == "app" and res_app.name == "Notepad"

    # "open downloads" (not an installed app) cleanly resolves to active screen item
    res_screen = resolver.resolve_open("downloads")
    assert res_screen.kind == "ui_element" and res_screen.name == "Downloads"

    # "switch to youtube tab" clicks the background YouTube TabItem inside open Chrome
    res_tab = resolver.resolve_switch("youtube", target_hint="tab")
    assert res_tab.kind == "ui_element" and res_tab.name == "YouTube"
    assert res_tab.ui_element is not None and res_tab.ui_element.control_type == "TabItem"


def test_staged_followup_continuity_after_opening_app_and_tab(fake_input: FakeInputBackend) -> None:
    cfg = load_config("voice_control")
    elements_initial = [_el("Desktop Shortcut", (20, 20, 120, 50))]
    reader = FakeScreenReader(title="Program Manager", elements=elements_initial)
    indexer = FakeAppIndexer(
        apps={"chrome": AppEntry("Google Chrome", "chrome.exe")},
        windows={},
    )
    arbiter = MultimodalArbiter(
        cfg=cfg,
        input_backend=fake_input,
        cursor_buffer=CursorRingBuffer(),
        app_indexer=indexer,
        screen_reader=reader,
    )

    # Stage 1 -> 2 -> 3 -> 4: Open Chrome
    assert arbiter.handle_voice_intent(parse_voice_intent("open chrome"), now=1.0, source="whisper")  # type: ignore[arg-type]
    assert arbiter.voice_context.last_opened_app == "Google Chrome"
    assert arbiter.last_voice_trace is not None
    assert arbiter.last_voice_trace.stage2_action_id == "open_app"
    assert arbiter.last_voice_trace.stage3_target_kind == "app"
    assert arbiter.last_voice_trace.stage4_outcome == "launched_app"

    # Simulate Chrome finishing startup with active tabs/buttons
    indexer.windows["google chrome"] = WindowInfo(hwnd=555, title="New Tab - Google Chrome")
    reader.title = "New Tab - Google Chrome"
    reader.elements = [
        _el("New Tab", (10, 10, 100, 40), ctype="TabItem"),
        _el("GitHub", (110, 10, 200, 40), ctype="TabItem"),
        _el("Sign In", (400, 100, 490, 130), ctype="Button"),
    ]
    arbiter.voice_orchestrator.sync_opened_context_now("Google Chrome")
    assert arbiter.hud_state(now=1.5).foreground_app == "New Tab - Google Chrome"

    # Follow-up action operates seamlessly on the opened Chrome window/tab
    assert arbiter.handle_voice_intent(parse_voice_intent("switch to github tab"), now=2.0, source="whisper")  # type: ignore[arg-type]
    assert reader.clicked[-1][0].name == "GitHub"
    assert arbiter.last_voice_trace.stage3_target_kind == "ui_element"
    assert arbiter.handle_voice_intent(parse_voice_intent("close this tab"), now=3.0, source="vosk")  # type: ignore[arg-type]
    assert fake_input.hotkeys_pressed[-1] == ["ctrl", "w"]


def test_dynamic_voice_phrases_and_vad_streaming_lifecycle() -> None:
    elems = [
        _el("1. Move Here", (10, 10, 100, 40), ctype="Button"),
        _el("YouTube", (120, 10, 200, 40), ctype="TabItem"),
        _el("Downloads (Ctrl+J)", (10, 60, 120, 90), ctype="ListItem"),
    ]
    phrases = build_dynamic_voice_phrases(
        screen_elements=elems,
        app_names=["Notepad", "Google Chrome"],
        open_windows=["Google Chrome - New Tab"],
    )
    assert "select move here" in phrases
    assert "switch to youtube tab" in phrases
    assert "open downloads" in phrases
    assert "open notepad" in phrases
    assert "switch to google chrome" in phrases

    class _SeqVadBackend:
        def __init__(self, probs: list[float]) -> None:
            self._probs = iter(probs)
        def reset(self) -> None:
            pass
        def process_chunk(self, _chunk: np.ndarray) -> float:
            return next(self._probs, 0.0)

    # Test short blip (< min_utterance_sec=0.16s) emits speech_started then speech_aborted
    vad = VadGate(_SeqVadBackend([0.0, 0.9, 0.0, 0.0]), pre_roll_ms=32, silence_duration_ms=64, min_utterance_sec=0.20)
    z = np.zeros(512, dtype=np.float32)
    r0 = vad.process_chunk(z, timestamp=0.00)
    assert not r0.speech_started and not r0.in_utterance
    r1 = vad.process_chunk(z, timestamp=0.032)
    assert r1.speech_started and r1.in_utterance and len(r1.pre_roll_audio) == 1
    _ = vad.process_chunk(z, timestamp=0.064)
    r3 = vad.process_chunk(z, timestamp=0.11)
    assert r3.speech_aborted and not r3.in_utterance and r3.completed_utterance is None


def test_vosk_lexicon_filter_and_streaming_finalize_under_50ms() -> None:
    model_dir = Path("models/vosk-model-small-en-us-0.15")
    if not model_dir.exists():
        pytest.skip("Vosk US model directory not present locally")

    rec = VoskClosedGrammarRecognizer(
        model_path=model_dir,
        phrases=["open notepad", "close this tab", "unpause tracking", "pick 1"],
    )
    # Lexicon filter removes OOV tokens ('unpause', '1') cleanly while preserving valid phrases
    assert "open notepad" in rec.phrases
    assert "close this tab" in rec.phrases
    assert "unpause tracking" not in rec.phrases
    assert "pick 1" not in rec.phrases

    # Verify incremental chunk streaming finalizes in well under 50 ms
    silence = np.zeros(512, dtype=np.float32)
    rec.start_stream(pre_roll_chunks=[silence, silence])
    assert rec.is_streaming
    for _ in range(15):
        rec.accept_stream_chunk(silence)
    t0 = time.perf_counter()
    _ = rec.finish_stream()
    finalize_ms = (time.perf_counter() - t0) * 1000.0
    assert not rec.is_streaming
    assert finalize_ms < 50.0


def test_open_vocab_continuous_streaming_and_classify() -> None:
    model_dir = Path("models/vosk-model-small-en-us-0.15")
    if not model_dir.exists():
        pytest.skip("Vosk US model directory not present locally")

    rec = VoskClosedGrammarRecognizer(model_path=model_dir, phrases=[])
    pipe = VoiceCommandPipeline(command_recognizer=rec)
    silence = np.zeros(512, dtype=np.float32)

    rec.start_open_stream(pre_roll_chunks=[silence])
    assert rec.is_streaming
    rec.accept_stream_chunk(silence)
    text = rec.finish_open_stream()
    assert not rec.is_streaming
    assert isinstance(text, str)

    classified_res = pipe.classify_transcript("open notepad", source="vosk")
    assert classified_res.raw_text == "open notepad"
    assert classified_res.intent is not None
    assert classified_res.intent.kind == "open_app"
    assert classified_res.intent.target == "notepad"
