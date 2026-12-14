"""Tests for Silero VAD ONNX, 300ms speech tail, closed-grammar ASR, and lazy dictation."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from handsfree.audio.commands import build_grammar_phrases, match_closed_phrase, VoskClosedGrammarRecognizer
from handsfree.audio.dictation import LazyDictationEngine
from handsfree.audio.vad import SileroVadONNX, VadGate
from handsfree.config import load_config


class _StubVadBackend:
    def __init__(self, probs: list[float]) -> None:
        self._probs = iter(probs)

    def reset(self) -> None:
        pass

    def process_chunk(self, chunk: np.ndarray) -> float:
        del chunk
        return next(self._probs, 0.0)


def test_vad_gate_enforces_300ms_mouth_suppression_tail() -> None:
    # 2 chunks of speech (0.9) followed by silence (0.05)
    backend = _StubVadBackend([0.05, 0.92, 0.90, 0.05, 0.05, 0.05])
    gate = VadGate(
        backend=backend,
        threshold=0.5,
        tail_ms=300.0,
        silence_duration_ms=400.0,
        min_utterance_sec=0.02,
    )

    chunk = np.zeros(512, dtype=np.float32)
    r0 = gate.process_chunk(chunk, timestamp=1.00)
    assert not r0.is_speaking_or_tail

    r1 = gate.process_chunk(chunk, timestamp=1.032)
    assert r1.is_speech_raw and r1.is_speaking_or_tail

    r2 = gate.process_chunk(chunk, timestamp=1.064)
    assert r2.is_speech_raw and r2.is_speaking_or_tail

    # 150ms after speech stopped -> still inside 300ms suppression tail!
    r3 = gate.process_chunk(chunk, timestamp=1.214)
    assert not r3.is_speech_raw
    assert r3.is_speaking_or_tail
    assert r3.completed_utterance is None

    # 350ms after speech stopped -> 300ms mouth tail expired, waiting for 400ms command endpoint
    r4 = gate.process_chunk(chunk, timestamp=1.414)
    assert not r4.is_speaking_or_tail
    assert r4.completed_utterance is None

    # 420ms after speech stopped -> 400ms command endpoint emits utterance!
    r5 = gate.process_chunk(chunk, timestamp=1.484)
    assert r5.completed_utterance is not None


def test_silero_vad_onnx_real_model_silence() -> None:
    model_path = Path("models/silero_vad.onnx")
    if not model_path.exists():
        pytest.skip("silero_vad.onnx not downloaded")
    vad = SileroVadONNX(model_path, sample_rate=16000)
    silence = np.zeros(512, dtype=np.float32)
    prob = vad.process_chunk(silence)
    assert 0.0 <= prob < 0.25


def test_closed_grammar_rejects_unk_and_low_confidence() -> None:
    cfg = load_config("default")
    phrases = build_grammar_phrases(cfg.audio)
    assert "click" in phrases
    assert "stop dictation" in phrases
    assert "sleep" in phrases

    assert match_closed_phrase("[unk]", phrases, confidence=0.99, min_confidence=0.65) is None
    assert match_closed_phrase("click", phrases, confidence=0.40, min_confidence=0.65) is None
    # Whole-utterance guard: embedded command words in longer phrases must NOT trigger
    assert match_closed_phrase("please click that right now", phrases, confidence=0.95, min_confidence=0.65) is None
    assert match_closed_phrase("scroll down click", phrases, confidence=0.95, min_confidence=0.65) is None

    ok = match_closed_phrase("open browser", phrases, confidence=0.85, min_confidence=0.65)
    assert ok is not None and ok.phrase == "open browser"


def test_vosk_closed_grammar_real_model_loads_cleanly() -> None:
    vosk_dir = Path("models/vosk-model-small-en-us-0.15")
    if not vosk_dir.exists():
        pytest.skip("Vosk model not downloaded")
    cfg = load_config("default")
    phrases = build_grammar_phrases(cfg.audio)
    rec = VoskClosedGrammarRecognizer(vosk_dir, phrases=phrases)
    # Silence yields None (no hallucinated command!)
    assert rec.recognize(np.zeros(16000, dtype=np.float32)) is None


def test_lazy_dictation_loads_on_demand_and_unloads_after_idle() -> None:
    class _FakeModel:
        def transcribe(self, audio, language="en", beam_size=1, vad_filter=False):
            del audio, language, beam_size, vad_filter
            return "hello world"

    engine = LazyDictationEngine(
        idle_unload_sec=5.0,
        model_factory=lambda: _FakeModel(),
    )
    assert not engine.is_loaded
    assert engine.load_count == 0

    text = engine.transcribe(np.ones(1600, dtype=np.float32), now=10.0)
    assert text == "hello world"
    assert engine.is_loaded
    assert engine.load_count == 1

    # Not idle yet at +2s
    assert not engine.maybe_unload(now=12.0)
    assert engine.is_loaded

    # Idle past 5s -> unloaded cleanly
    assert engine.maybe_unload(now=16.0)
    assert not engine.is_loaded
    assert engine.unload_count == 1
