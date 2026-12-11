"""Offline local Windows SAPI COM text-to-speech backend with single-slot coalescing and echo gating."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import sys
import threading
import time
from typing import Any, Callable

logger = logging.getLogger(__name__)

_SVSF_ASYNC = 1
_SVSF_PURGE_BEFORE_SPEAK = 2


@dataclass(frozen=True, slots=True)
class SpeechCaption:
    text: str
    generation: int
    timestamp: float
    spoken: bool


class LocalSpeechOutput:
    """Single-STA-thread Windows SAPI backend with bounded 1-slot prompt queue and echo-tail mic gating."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        captions_only: bool = False,
        echo_tail_ms: float = 350.0,
        rate: int = 1,
        on_caption: Callable[[SpeechCaption], None] | None = None,
        synth_factory: Callable[[], Any] | None = None,
        start_worker: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.captions_only = bool(captions_only)
        self.echo_tail_sec = max(0.0, float(echo_tail_ms) / 1000.0)
        self.rate = int(rate)
        self._on_caption = on_caption
        self._synth_factory = synth_factory

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop_event = threading.Event()
        self._pending: tuple[int, str, int] | None = None  # (seq, text, generation)
        self._seq: int = 0
        self._active_generation: int = 0
        self._speaking: bool = False
        self._echo_gate_until: float = 0.0
        self._last_spoken_text: str = ""
        self._last_spoken_ts: float = -1e9
        self._last_caption: SpeechCaption | None = None
        self._worker: threading.Thread | None = None
        self._synth: Any = None
        self.spoken_history: list[str] = []

        if start_worker and self.enabled:
            self._worker = threading.Thread(
                target=self._com_worker_loop,
                name="LocalSAPISpeechThread",
                daemon=True,
            )
            self._worker.start()

    @property
    def last_caption(self) -> SpeechCaption | None:
        with self._lock:
            return self._last_caption

    def set_captions_only(self, captions_only: bool) -> None:
        with self._lock:
            self.captions_only = bool(captions_only)
        if captions_only:
            self.stop_speaking()

    def is_recognition_gated(self, now: float | None = None) -> bool:
        """Return True during active TTS playback or post-speech echo tail (bypassed in captions_only)."""
        ts = time.perf_counter() if now is None else float(now)
        with self._lock:
            if not self.enabled or self.captions_only:
                return False
            return self._speaking or (ts <= self._echo_gate_until)

    def speak(
        self,
        text: str,
        *,
        generation: int = 0,
        coalesce_sec: float = 1.5,
        force: bool = False,
        now: float | None = None,
    ) -> SpeechCaption:
        """Emit caption immediately and queue single bounded SAPI prompt unless captions-only or duplicate."""
        clean = " ".join((text or "").split())
        ts = time.perf_counter() if now is None else float(now)
        if not clean:
            return SpeechCaption(text="", generation=generation, timestamp=ts, spoken=False)

        with self._lock:
            self._active_generation = max(self._active_generation, int(generation))
            is_repeat = (
                not force
                and clean.casefold() == self._last_spoken_text.casefold()
                and (ts - self._last_spoken_ts) < max(0.0, float(coalesce_sec))
            )
            will_speak = self.enabled and (not self.captions_only) and (not is_repeat)
            cap = SpeechCaption(text=clean, generation=int(generation), timestamp=ts, spoken=will_speak)
            self._last_caption = cap
            if will_speak:
                self._seq += 1
                # Overwrite the single bounded slot cleanly so obsolete prompts never queue up
                self._pending = (self._seq, clean, int(generation))
                self._last_spoken_text = clean
                self._last_spoken_ts = ts
                self._wake.set()

        if self._on_caption is not None:
            try:
                self._on_caption(cap)
            except Exception:
                pass

        if will_speak and self._worker is None and self._synth_factory is not None:
            # Synchronous deterministic execution for unit tests with start_worker=False
            self._speak_once_inline()
        return cap

    def _speak_once_inline(self) -> None:
        with self._lock:
            item = self._pending
            self._pending = None
            if item is None:
                return
            _, text, gen = item
            if gen < self._active_generation:
                return
            self._speaking = True
        try:
            synth = self._ensure_synth()
            if synth is not None:
                synth.Speak(text, 0)
                self.spoken_history.append(text)
        except Exception as exc:
            logger.debug("TTS inline playback fallback to captions only: %s", exc)
        finally:
            with self._lock:
                self._speaking = False
                self._echo_gate_until = time.perf_counter() + self.echo_tail_sec

    def invalidate(self, generation: int | None = None) -> None:
        """Cancel any queued or in-flight obsolete prompt cleanly."""
        with self._lock:
            if generation is not None:
                self._active_generation = max(self._active_generation, int(generation))
            self._pending = None
            synth = self._synth
        if synth is not None:
            try:
                synth.Speak("", _SVSF_ASYNC | _SVSF_PURGE_BEFORE_SPEAK)
            except Exception:
                pass
        with self._lock:
            self._speaking = False
            self._echo_gate_until = time.perf_counter() + min(0.10, self.echo_tail_sec)

    def stop_speaking(self) -> None:
        """Accessible manual stop control immediately silencing speech and reopening mic."""
        with self._lock:
            self._pending = None
            synth = self._synth
            self._speaking = False
            self._echo_gate_until = 0.0
        if synth is not None:
            try:
                synth.Speak("", _SVSF_ASYNC | _SVSF_PURGE_BEFORE_SPEAK)
            except Exception:
                pass

    def close(self) -> None:
        self._stop_event.set()
        self.stop_speaking()
        self._wake.set()
        if self._worker is not None:
            self._worker.join(timeout=1.5)
            if not self._worker.is_alive():
                self._worker = None

    def _ensure_synth(self) -> Any:
        if self._synth is not None:
            return self._synth
        if self._synth_factory is not None:
            self._synth = self._synth_factory()
            return self._synth
        if sys.platform != "win32":
            return None
        try:
            import comtypes.client  # type: ignore[import-untyped]

            voice = comtypes.client.CreateObject("SAPI.SpVoice")
            try:
                voice.Rate = self.rate
            except Exception:
                pass
            self._synth = voice
            return voice
        except Exception as exc:
            logger.debug("Windows SAPI SpVoice unavailable (%s); continuing with captions only.", exc)
            return None

    def _com_worker_loop(self) -> None:
        com_init = False
        if self._synth_factory is None and sys.platform == "win32":
            try:
                import comtypes  # type: ignore[import-untyped]

                comtypes.CoInitialize()
                com_init = True
            except Exception:
                pass
        try:
            while not self._stop_event.is_set():
                if not self._wake.wait(timeout=0.2):
                    continue
                self._wake.clear()
                while not self._stop_event.is_set():
                    with self._lock:
                        item = self._pending
                        self._pending = None
                        if item is None:
                            break
                        _, text, gen = item
                        if gen < self._active_generation or self.captions_only or not self.enabled:
                            continue
                        self._speaking = True
                    try:
                        synth = self._ensure_synth()
                        if synth is not None:
                            synth.Speak(text, _SVSF_ASYNC | _SVSF_PURGE_BEFORE_SPEAK)
                            # Poll WaitUntilDone cleanly in short slices so stop_speaking interrupts promptly
                            wait_done = getattr(synth, "WaitUntilDone", None)
                            if callable(wait_done):
                                while not self._stop_event.is_set():
                                    with self._lock:
                                        pending_interrupt = self._pending is not None or not self._speaking
                                    if pending_interrupt or wait_done(80):
                                        break
                            self.spoken_history.append(text)
                    except Exception as exc:
                        logger.debug("Windows SAPI synthesis error (captions remain active): %s", exc)
                    finally:
                        with self._lock:
                            self._speaking = False
                            if not self.captions_only and self.enabled:
                                self._echo_gate_until = time.perf_counter() + self.echo_tail_sec
        finally:
            self._synth = None
            if com_init:
                try:
                    import comtypes  # type: ignore[import-untyped]

                    comtypes.CoUninitialize()
                except Exception:
                    pass
