"""ONNX Silero VAD wrapper (zero PyTorch) and 300ms tail-gating + dynamic endpointing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Protocol

import numpy as np
import onnxruntime as ort


class VadBackend(Protocol):
    def reset(self) -> None: ...
    def process_chunk(self, chunk: np.ndarray) -> float: ...


class SileroVadONNX:
    """Runs Silero VAD (v4 or v5) purely via ONNX Runtime on CPU (1 thread)."""

    def __init__(self, model_path: Path, sample_rate: int = 16000) -> None:
        self.model_path = Path(model_path)
        self.sample_rate = int(sample_rate)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Silero VAD ONNX model not found at {self.model_path}. "
                "Run `python scripts/download_models.py` first."
            )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        input_names = {inp.name for inp in self._session.get_inputs()}
        self._is_v5 = "state" in input_names
        self._sr = np.array(self.sample_rate, dtype=np.int64)
        self._context_samples = 64 if self.sample_rate == 16000 else 32
        self.reset()

    def reset(self) -> None:
        if self._is_v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, self._context_samples), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)

    def process_chunk(self, chunk: np.ndarray) -> float:
        audio = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        if self._is_v5:
            if audio.shape[1] != 512 and self.sample_rate == 16000:
                buf = np.zeros((1, 512), dtype=np.float32)
                n = min(512, audio.shape[1])
                buf[0, :n] = audio[0, :n]
                audio = buf
            x = np.concatenate([self._context, audio], axis=1)
            self._context = x[:, -self._context_samples :]
            out, state_n = self._session.run(
                None,
                {"input": x, "state": self._state, "sr": self._sr},
            )
            self._state = state_n
            return float(out[0][0])

        out, h_n, c_n = self._session.run(
            None,
            {"input": audio, "h": self._h, "c": self._c, "sr": self._sr},
        )
        self._h = h_n
        self._c = c_n
        return float(out[0][0])


@dataclass(frozen=True, slots=True)
class VadStepResult:
    probability: float
    is_speech_raw: bool
    is_speaking_or_tail: bool
    completed_utterance: np.ndarray | None
    timestamp: float
    in_utterance: bool = False
    speech_started: bool = False
    speech_aborted: bool = False
    pre_roll_audio: tuple[np.ndarray, ...] = ()


class VadGate:
    """Segments utterances via configurable silence endpointing and exposes 300ms tail state."""

    def __init__(
        self,
        backend: VadBackend,
        threshold: float = 0.50,
        tail_ms: float = 300.0,
        silence_duration_ms: float = 400.0,
        pre_roll_ms: float = 200.0,
        chunk_samples: int = 512,
        sample_rate: int = 16000,
        pre_roll_chunks: int | None = None,
        min_utterance_sec: float = 0.16,
        max_utterance_sec: float = 12.0,
    ) -> None:
        self._backend = backend
        self.threshold = float(threshold)
        self.tail_sec = max(0.0, float(tail_ms) / 1000.0)
        self.default_silence_sec = max(0.05, float(silence_duration_ms) / 1000.0)
        self.sample_rate = int(sample_rate)
        self.min_utterance_samples = int(min_utterance_sec * self.sample_rate)
        self.max_utterance_samples = int(max_utterance_sec * self.sample_rate)

        if pre_roll_chunks is None:
            chunk_ms = (max(1, int(chunk_samples)) / max(1, self.sample_rate)) * 1000.0
            pre_roll_chunks = max(1, int(math.ceil(float(pre_roll_ms) / chunk_ms)))
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(1, pre_roll_chunks))
        self._utterance_chunks: list[np.ndarray] = []
        self._utterance_samples: int = 0
        self._in_utterance: bool = False
        self._last_speech_ts: float | None = None

    @property
    def in_speech(self) -> bool:
        """True while inside an active utterance awaiting end-of-speech."""
        return self._in_utterance

    def reset(self) -> None:
        self._backend.reset()
        self._pre_roll.clear()
        self._utterance_chunks.clear()
        self._utterance_samples = 0
        self._in_utterance = False
        self._last_speech_ts = None

    def is_mouth_suppressed(self, now: float | None = None) -> bool:
        """True while speech is active or within `tail_ms` (300 ms) after speech stops."""
        if self._last_speech_ts is None:
            return False
        ts = time.perf_counter() if now is None else float(now)
        return (ts - self._last_speech_ts) <= self.tail_sec

    def process_chunk(
        self,
        chunk: np.ndarray,
        timestamp: float | None = None,
        silence_duration_ms: float | None = None,
    ) -> VadStepResult:
        ts = time.perf_counter() if timestamp is None else float(timestamp)
        endpoint_sec = (
            self.default_silence_sec
            if silence_duration_ms is None
            else max(0.05, float(silence_duration_ms) / 1000.0)
        )
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        prob = float(self._backend.process_chunk(audio))
        is_raw = prob >= self.threshold

        completed: np.ndarray | None = None
        speech_started = False
        speech_aborted = False
        pre_roll_audio: tuple[np.ndarray, ...] = ()

        if is_raw:
            self._last_speech_ts = ts
            if not self._in_utterance:
                self._in_utterance = True
                speech_started = True
                pre_roll_audio = tuple(self._pre_roll)
                self._utterance_chunks = list(pre_roll_audio)
                self._utterance_samples = sum(len(c) for c in self._utterance_chunks)
            self._utterance_chunks.append(audio.copy())
            self._utterance_samples += len(audio)
            if self._utterance_samples >= self.max_utterance_samples:
                completed = self._flush_utterance()
                if completed is None:
                    speech_aborted = True
        else:
            if self._in_utterance:
                self._utterance_chunks.append(audio.copy())
                self._utterance_samples += len(audio)
                silence_elapsed = (
                    (ts - self._last_speech_ts)
                    if self._last_speech_ts is not None
                    else endpoint_sec
                )
                if silence_elapsed >= endpoint_sec:
                    completed = self._flush_utterance()
                    if completed is None:
                        speech_aborted = True
            else:
                self._pre_roll.append(audio.copy())

        return VadStepResult(
            probability=prob,
            is_speech_raw=is_raw,
            is_speaking_or_tail=self.is_mouth_suppressed(ts),
            completed_utterance=completed,
            timestamp=ts,
            in_utterance=self._in_utterance,
            speech_started=speech_started,
            speech_aborted=speech_aborted,
            pre_roll_audio=pre_roll_audio,
        )

    def _flush_utterance(self) -> np.ndarray | None:
        chunks = self._utterance_chunks
        total = self._utterance_samples
        self._utterance_chunks = []
        self._utterance_samples = 0
        self._in_utterance = False
        if not chunks or total < self.min_utterance_samples:
            return None
        return np.concatenate(chunks, axis=0)
