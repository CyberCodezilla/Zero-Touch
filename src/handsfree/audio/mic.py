"""Threaded non-blocking 16 kHz mono microphone stream via sounddevice."""

from __future__ import annotations

import logging
import queue
import time
from typing import Callable

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


class MicrophoneStream:
    """Streams 16 kHz mono float32 audio chunks into a bounded queue."""

    def __init__(
        self,
        sample_rate: int = 16000,
        chunk_samples: int = 512,
        device: int | str | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.chunk_samples = int(chunk_samples)
        self.device = device
        self._on_error = on_error
        self._queue: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(maxsize=128)
        self._stream: sd.InputStream | None = None

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: object, status: sd.CallbackFlags) -> None:
        del frames, time_info
        if status:
            logger.debug("Microphone stream status: %s", status)
        ts = time.perf_counter()
        chunk = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            self._queue.put_nowait((ts, chunk))
        except queue.Full:
            # Drop oldest chunk if consumer lagged momentarily
            try:
                self._queue.get_nowait()
                self._queue.put_nowait((ts, chunk))
            except queue.Empty:
                pass

    def start(self) -> bool:
        if self._stream is not None:
            return True
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_samples,
                device=self.device,
                callback=self._audio_callback,
            )
            self._stream.start()
            return True
        except Exception as exc:
            msg = f"Failed to start microphone stream: {exc}"
            logger.warning(msg)
            if self._on_error:
                self._on_error(msg)
            self._stream = None
            return False

    def read_chunk(self, timeout: float = 0.05) -> tuple[float, np.ndarray] | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
