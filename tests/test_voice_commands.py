"""Phase 3 Section 5 unit tests for voice grammar parsing, pre-roll, endpointing, confirm guard, and lazy dictation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import yaml

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.audio.command_asr import build_grammar_phrases, match_closed_phrase
from handsfree.audio.dictation_asr import LazyDictationEngine
from handsfree.audio.vad import VadGate
from handsfree.config import load_config
from handsfree.vision.cursor_buffer import CursorRingBuffer
from tests.conftest import FakeInputBackend


class _FixedVad:
    def __init__(self, probs: list[float]) -> None:
        self._it = iter(probs)

    def reset(self) -> None:
        pass

    def process_chunk(self, chunk: np.ndarray) -> float:
        del chunk
        return next(self._it, 0.0)


def test_phase3_schema_voice_commands_parsing(tmp_path: Path) -> None:
    p = tmp_path / "phase3.yaml"
    p.write_text(
        yaml.safe_dump(
            {
                "voice": {
                    "enabled": True,
                    "sample_rate": 16000,
                    "chunk_samples": 512,
                    "pre_roll_ms": 200,
                    "vad_threshold": 0.5,
                    "vad_tail_ms": 300,
                    "command_silence_ms": 400,
                    "dictation_silence_ms": 800,
                },
                "command_asr": {
                    "engine": "vosk",
                    "model_path": "models/vosk-model-small-en-in-0.4",
                    "min_confidence": 0.75,
                    "confirm_timeout_sec": 4.0,
                },
                "dictation_asr": {
                    "enabled": True,
                    "engine": "faster_whisper_int8",
                    "model_path": "tiny.en",
                    "exit_phrase": "stop dictation",
                    "unload_after_idle_sec": 60,
                },
                "voice_commands": {
                    "scroll down": {"type": "mouse", "action": "scroll_down"},
                    "open notepad": {"type": "launch", "cmd": "notepad.exe"},
                    "close window": {"type": "hotkey", "keys": ["alt", "f4"], "confirm": True},
                    "start dictation": {"type": "mode", "target": "dictation"},
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(profile=p)
    assert cfg.audio.pre_roll_ms == 200
    assert cfg.audio.command_silence_ms == 400
    assert cfg.audio.dictation_silence_ms == 800
    assert cfg.audio.command_confidence_min == pytest.approx(0.75)
    assert cfg.audio.confirmation_timeout_sec == pytest.approx(4.0)
    assert cfg.audio.command_model_path == "models/vosk-model-small-en-in-0.4"
    assert cfg.audio.dictation_idle_unload_sec == pytest.approx(60.0)

    phrases = build_grammar_phrases(cfg.audio)
    assert "yes" in phrases and "confirm" in phrases and "start dictation" in phrases
    assert match_closed_phrase("click", phrases, confidence=0.70, min_confidence=0.75) is None
    assert match_closed_phrase("click", phrases, confidence=0.80, min_confidence=0.75) is not None


def test_vad_preroll_and_separate_command_vs_dictation_endpointing() -> None:
    # 7 chunks silence (tagged with value 0.25 to identify pre-roll), 2 speech chunks (value 0.9), then silence
    gate = VadGate(
        backend=_FixedVad([0.05] * 7 + [0.95, 0.95] + [0.05] * 10),
        threshold=0.5,
        tail_ms=300.0,
        silence_duration_ms=400.0,
        pre_roll_ms=200.0,
        chunk_samples=512,
        sample_rate=16000,
        min_utterance_sec=0.05,
    )
    pre_chunk = np.full(512, 0.25, dtype=np.float32)
    speech_chunk = np.full(512, 0.90, dtype=np.float32)
    quiet_chunk = np.zeros(512, dtype=np.float32)

    t = 1.0
    for _ in range(7):
        t += 0.032
        gate.process_chunk(pre_chunk, timestamp=t)

    t += 0.032
    gate.process_chunk(speech_chunk, timestamp=t)
    t += 0.032
    gate.process_chunk(speech_chunk, timestamp=t)
    speech_end_ts = t

    # At +350ms: mouth tail (300ms) has cleared, yet command endpointing (400ms) has NOT flushed yet
    r_350 = gate.process_chunk(quiet_chunk, timestamp=speech_end_ts + 0.35)
    assert not r_350.is_speaking_or_tail
    assert r_350.completed_utterance is None

    # In Dictation mode (800ms silence_duration_ms): still waits at +500ms!
    r_500_dict = gate.process_chunk(quiet_chunk, timestamp=speech_end_ts + 0.50, silence_duration_ms=800.0)
    assert r_500_dict.completed_utterance is None

    # At +820ms: flushes utterance including 200ms pre-roll (first sample == 0.25!)
    r_820 = gate.process_chunk(quiet_chunk, timestamp=speech_end_ts + 0.82, silence_duration_ms=800.0)
    assert r_820.completed_utterance is not None
    assert r_820.completed_utterance[0] == pytest.approx(0.25)


def test_destructive_confirm_guard_yes_timeout_and_other_phrase_cancel(fake_input: FakeInputBackend) -> None:
    cfg = load_config("default")
    arbiter = MultimodalArbiter(cfg=cfg, input_backend=fake_input, cursor_buffer=CursorRingBuffer())

    # 1. Timeout after 5 seconds (> 4s confirm_timeout_sec) cancels cleanly
    assert arbiter.handle_voice_command("close window", now=10.0)
    assert fake_input.hotkeys_pressed == []
    assert not arbiter.handle_voice_command("confirm", now=15.0)
    assert fake_input.hotkeys_pressed == []

    # 2. Saying any other phrase while PENDING_CONFIRM cancels safely
    assert arbiter.handle_voice_command("close window", now=20.0)
    assert arbiter.hud_state(20.5).pending_confirm_phrase == "close window"
    arbiter.handle_voice_command("click", now=21.0)
    assert arbiter.hud_state(21.1).pending_confirm_phrase is None
    assert fake_input.hotkeys_pressed == []

    # 3. Saying "yes" within 4 seconds executes pending destructive command
    assert arbiter.handle_voice_command("close window", now=30.0)
    assert arbiter.handle_voice_command("yes", now=32.0)
    assert fake_input.hotkeys_pressed == [["alt", "f4"]]


def test_lazy_dictation_enter_exit_idle_unload_lifecycle(fake_input: FakeInputBackend) -> None:
    class _ModelStub:
        def transcribe(self, audio, language="en", beam_size=1, vad_filter=False):
            del audio, language, beam_size, vad_filter
            return "test dictation"

    cfg = load_config("default")
    dictation = LazyDictationEngine(idle_unload_sec=60.0, model_factory=lambda: _ModelStub())
    assert not dictation.is_loaded

    arbiter = MultimodalArbiter(
        cfg=cfg,
        input_backend=fake_input,
        cursor_buffer=CursorRingBuffer(),
        on_dictation_enter=lambda: dictation.ensure_loaded(now=100.0),
        on_dictation_exit=lambda: dictation.mark_idle_start(now=120.0),
    )

    assert arbiter.handle_voice_command("start dictation", now=100.0)
    assert arbiter.mode == OperatingMode.DICTATION
    assert dictation.is_loaded

    text = dictation.transcribe(np.ones(800, dtype=np.float32), now=105.0)
    arbiter.handle_dictation_text(text, now=105.0)
    assert fake_input.typed_texts == ["test dictation "]

    assert arbiter.handle_voice_command("stop dictation", now=120.0)
    assert arbiter.mode == OperatingMode.POINT
    # Still loaded before 60s idle timeout
    assert not dictation.maybe_unload(now=160.0)
    assert dictation.is_loaded
    # Unloaded cleanly past 60s idle timeout
    assert dictation.maybe_unload(now=185.0)
    assert not dictation.is_loaded
