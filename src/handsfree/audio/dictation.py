"""Lazy-loaded offline dictation engine preserving < 800 MB RAM ceiling (FR-3.5)."""

from __future__ import annotations

import gc
import logging
import threading
import time
from typing import Callable

import numpy as np

from handsfree.platform.windows_dpi import trim_working_set

logger = logging.getLogger(__name__)


def normalize_speech_level(audio_float32: np.ndarray) -> np.ndarray:
    """Boost soft speech gently toward ~0.35 peak while leaving dead room noise unamplified."""
    arr = np.asarray(audio_float32, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if 0.004 < peak < 0.25:
        gain = min(8.0, 0.35 / peak)
        return np.clip(arr * gain, -1.0, 1.0).astype(np.float32, copy=False)
    return arr


class LazyDictationEngine:
    """Loads dictation model ONLY during Dictation mode and unloads after idle timer."""

    def __init__(
        self,
        backend: str = "faster_whisper_int8",
        model_name: str = "tiny.en",
        compute_type: str = "int8",
        idle_unload_sec: float = 60.0,
        cpu_threads: int = 1,
        model_factory: Callable[[], object] | None = None,
    ) -> None:
        self.backend = backend
        self.model_name = model_name
        self.compute_type = compute_type
        self.idle_unload_sec = max(1.0, float(idle_unload_sec))
        self.cpu_threads = int(cpu_threads)
        self._model_factory = model_factory
        self._lock = threading.Lock()
        self._model: object | None = None
        self._last_used_ts: float = 0.0
        self.load_count: int = 0
        self.unload_count: int = 0

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None

    def _default_factory(self) -> object:
        if self.backend == "moonshine_tiny":
            try:
                import moonshine_onnx  # type: ignore[import-not-found]

                logger.info("Lazy-loading Moonshine tiny ONNX model=%s...", self.model_name)
                return moonshine_onnx
            except ImportError:
                logger.warning(
                    "moonshine_onnx not installed; falling back to faster-whisper (tiny.en, int8)."
                )

        from faster_whisper import WhisperModel

        target = self.model_name
        if "moonshine" in target.lower():
            target = "tiny.en"
        logger.info(
            "Lazy-loading faster-whisper model=%s compute_type=%s...",
            target,
            self.compute_type,
        )
        return WhisperModel(
            target,
            device="cpu",
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
        )

    def ensure_loaded(self, now: float | None = None) -> None:
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            if self._model is None:
                factory = self._model_factory or self._default_factory
                self._model = factory()
                self.load_count += 1
            self._last_used_ts = ts

    def mark_idle_start(self, now: float | None = None) -> None:
        """Start/refresh idle unload timer when exiting Dictation mode (FR-3.5)."""
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            if self._model is not None:
                self._last_used_ts = ts

    def transcribe(
        self,
        audio_float32: np.ndarray,
        now: float | None = None,
        initial_prompt: str | None = None,
    ) -> str:
        text, _avg_lp, _no_speech = self.transcribe_with_meta(
            audio_float32,
            now=now,
            initial_prompt=initial_prompt,
            min_avg_logprob=-1.60,
            max_no_speech_prob=0.80,
        )
        return text

    def transcribe_with_meta(
        self,
        audio_float32: np.ndarray,
        now: float | None = None,
        initial_prompt: str | None = None,
        *,
        min_avg_logprob: float = -1.15,
        max_no_speech_prob: float = 0.65,
    ) -> tuple[str, float, float]:
        """Transcribe audio and return (text, avg_logprob, no_speech_prob) with hallucination gating."""
        ts = time.perf_counter() if now is None else float(now)
        if audio_float32.size == 0:
            return "", -9.9, 1.0
        self.ensure_loaded(now=ts)
        with self._lock:
            model = self._model
            self._last_used_ts = ts

        if model is None:
            return "", -9.9, 1.0

        if hasattr(model, "transcribe"):
            arr = normalize_speech_level(np.asarray(audio_float32, dtype=np.float32))
            if model.__class__.__name__ == "module" and hasattr(model, "MoonshineOnnxModel"):
                res = model.transcribe(arr, self.model_name)
                txt = " ".join(str(x) for x in res).strip() if isinstance(res, list) else str(res).strip()
                return (" ".join(txt.split()), -0.25, 0.05) if txt else ("", -9.9, 1.0)

            kwargs: dict[str, Any] = {
                "language": "en",
                "beam_size": 1,
                "best_of": 1,
                "vad_filter": False,
                "without_timestamps": True,
            }
            if initial_prompt:
                kwargs["initial_prompt"] = initial_prompt
                kwargs["condition_on_previous_text"] = False

            try:
                res = model.transcribe(arr, **kwargs)
            except TypeError:
                try:
                    basic_kw: dict[str, Any] = {"language": "en", "beam_size": 1, "vad_filter": False}
                    if initial_prompt:
                        basic_kw["initial_prompt"] = initial_prompt
                        basic_kw["condition_on_previous_text"] = False
                    res = model.transcribe(arr, **basic_kw)
                except TypeError:
                    res = model.transcribe(arr, language="en", beam_size=1, vad_filter=False)

            if isinstance(res, str):
                txt = " ".join(res.strip().split())
                return (txt, -0.25, 0.05) if txt else ("", -9.9, 1.0)

            segments, _info = res
            seg_list = list(segments)
            if not seg_list:
                return "", -9.9, 1.0

            texts: list[str] = []
            lp_sum = 0.0
            ns_sum = 0.0
            weight_sum = 0
            for seg in seg_list:
                seg_txt = " ".join(str(getattr(seg, "text", "")).strip().split())
                if not seg_txt:
                    continue
                weight = max(1, len(seg_txt))
                lp = float(getattr(seg, "avg_logprob", -0.25))
                ns = float(getattr(seg, "no_speech_prob", 0.05))
                texts.append(seg_txt)
                lp_sum += lp * weight
                ns_sum += ns * weight
                weight_sum += weight

            if not texts or weight_sum == 0:
                return "", -9.9, 1.0

            joined = " ".join(texts)
            avg_lp = lp_sum / weight_sum
            no_speech = ns_sum / weight_sum
            if no_speech > max_no_speech_prob or avg_lp < min_avg_logprob:
                return "", avg_lp, no_speech
            return joined, avg_lp, no_speech
        return "", -9.9, 1.0

    def maybe_unload(self, now: float | None = None, force: bool = False) -> bool:
        ts = time.perf_counter() if now is None else float(now)
        unloaded = False
        with self._lock:
            if self._model is not None:
                idle_elapsed = ts - self._last_used_ts
                if force or idle_elapsed >= self.idle_unload_sec:
                    self._model = None
                    self.unload_count += 1
                    unloaded = True
        if unloaded:
            gc.collect()
            trim_working_set()
            logger.info("Unloaded lazy dictation model to reclaim RAM.")
        return unloaded
