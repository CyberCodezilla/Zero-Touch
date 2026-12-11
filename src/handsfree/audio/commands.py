"""Closed-grammar offline voice command recognizer (Vosk & optional Sherpa-ONNX)."""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import re
import threading
from typing import Iterable, Protocol

import numpy as np

from handsfree.config import AudioConfig, ModelsConfig
from handsfree.paths import resolve_app_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CommandMatch:
    phrase: str
    confidence: float
    raw_text: str


class CommandRecognizerBackend(Protocol):
    def recognize(self, audio_float32: np.ndarray) -> CommandMatch | None: ...


def build_grammar_phrases(audio_cfg: AudioConfig) -> list[str]:
    """Build normalized unique closed-vocabulary command list from YAML config."""
    phrases: set[str] = set()
    for p in audio_cfg.commands.keys():
        clean = " ".join(p.lower().strip().split())
        if clean:
            phrases.add(clean)
    for special in (
        audio_cfg.wake_phrase,
        audio_cfg.sleep_phrase,
        audio_cfg.exit_dictation_phrase,
        audio_cfg.confirm_phrase,
        "yes",
        audio_cfg.cancel_phrase,
    ):
        clean = " ".join(special.lower().strip().split())
        if clean:
            phrases.add(clean)
    return sorted(phrases)


def match_closed_phrase(
    text: str,
    phrases: Iterable[str],
    confidence: float,
    min_confidence: float = 0.65,
    whole_utterance_only: bool = True,
) -> CommandMatch | None:
    """Match recognized text against closed grammar phrases, rejecting `[unk]` and low-conf matches.

    When `whole_utterance_only=True` (default), embedded command words inside longer
    sentences (e.g. 'please click that') are rejected to prevent conversational misfires.
    """
    if confidence < min_confidence:
        return None
    normalized = " ".join(text.lower().strip().split())
    if not normalized or "[unk]" in normalized:
        return None

    phrase_set = set(phrases)
    if normalized in phrase_set:
        return CommandMatch(phrase=normalized, confidence=confidence, raw_text=text)

    if whole_utterance_only:
        return None

    best: str | None = None
    for p in sorted(phrase_set, key=len, reverse=True):
        if f" {p} " in f" {normalized} ":
            best = p
            break
    if best is None:
        return None
    return CommandMatch(phrase=best, confidence=confidence, raw_text=text)


class VoskClosedGrammarRecognizer:
    """Fast, low-RAM closed-grammar recognizer powered by Vosk (supports US & IN English)."""

    def __init__(
        self,
        model_path: Path,
        phrases: list[str],
        sample_rate: int = 16000,
        min_confidence: float = 0.65,
    ) -> None:
        from vosk import KaldiRecognizer, Model, SetLogLevel

        SetLogLevel(-1)
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Vosk model directory not found at {self.model_path}. "
                "Run `python scripts/download_models.py` first."
            )
        self.sample_rate = int(sample_rate)
        self.min_confidence = float(min_confidence)
        self._model = Model(str(self.model_path))
        self._KaldiRecognizer = KaldiRecognizer
        self._lock = threading.Lock()
        self._vocab_cache: dict[str, bool] = {}
        self.phrases: list[str] = []
        self._grammar_json: str = '["[unk]"]'
        self._stream_rec: Any = None
        self._stream_open_mode: bool = False
        self._stream_phrases: list[str] = []
        self._stream_chunk_count: int = 0
        self._stream_partial: str = ""
        self._stream_completed_parts: list[str] = []
        self._stream_open_confs: list[float] = []
        self.last_open_confidence: float | None = None
        self.last_open_has_unk: bool = False
        self.update_phrases(phrases)

    def _is_phrase_in_vocab(self, clean_phrase: str) -> bool:
        tokens = clean_phrase.split()
        if not tokens:
            return False
        find_word = getattr(self._model, "vosk_model_find_word", None)
        if find_word is None:
            return True
        for tok in tokens:
            known = self._vocab_cache.get(tok)
            if known is None:
                try:
                    known = int(find_word(tok)) >= 0
                except Exception:
                    known = False
                self._vocab_cache[tok] = known
            if not known:
                return False
        return True

    def filter_known_phrases(self, phrases: Iterable[str]) -> list[str]:
        """Keep normalized unique phrases whose words exist in the Vosk lexicon."""
        kept: list[str] = []
        seen: set[str] = set()
        for raw in phrases:
            clean = " ".join(str(raw).lower().strip().split())
            if not clean or clean == "[unk]" or clean in seen:
                continue
            if re.search(r"[^a-z' ]", clean):
                continue
            if self._is_phrase_in_vocab(clean):
                seen.add(clean)
                kept.append(clean)
        return kept

    def update_phrases(self, phrases: Iterable[str]) -> None:
        filtered = self.filter_known_phrases(phrases)
        grammar_json = json.dumps(filtered + ["[unk]"])
        with self._lock:
            self.phrases = filtered
            self._grammar_json = grammar_json

    @property
    def is_streaming(self) -> bool:
        return self._stream_rec is not None

    def start_stream(self, pre_roll_chunks: Iterable[np.ndarray] = ()) -> None:
        """Start an incremental closed-grammar KaldiRecognizer stream on speech onset (~1-2 ms)."""
        with self._lock:
            phrases = list(self.phrases)
            grammar_json = self._grammar_json
        rec = self._KaldiRecognizer(self._model, self.sample_rate, grammar_json)
        rec.SetWords(True)
        self._stream_rec = rec
        self._stream_open_mode = False
        self._stream_phrases = phrases
        self._stream_chunk_count = 0
        self._stream_partial = ""
        self._stream_completed_parts = []
        for chunk in pre_roll_chunks:
            self.accept_stream_chunk(chunk, emit_partial=False)

    def start_open_stream(self, pre_roll_chunks: Iterable[np.ndarray] = ()) -> None:
        """Start an unconstrained open-vocabulary Vosk stream for instant full voice-to-text."""
        rec = self._KaldiRecognizer(self._model, self.sample_rate)
        try:
            rec.SetWords(True)
        except Exception:
            pass
        self._stream_rec = rec
        self._stream_open_mode = True
        self._stream_phrases = []
        self._stream_chunk_count = 0
        self._stream_partial = ""
        self._stream_completed_parts = []
        self._stream_open_confs = []
        self.last_open_confidence = None
        self.last_open_has_unk = False
        for chunk in pre_roll_chunks:
            self.accept_stream_chunk(chunk, emit_partial=False)

    def accept_stream_chunk(self, audio_float32: np.ndarray, *, emit_partial: bool = True) -> str:
        """Feed one ~32 ms audio chunk incrementally and return latest live words."""
        rec = self._stream_rec
        if rec is None or audio_float32.size == 0:
            return self._stream_partial
        pcm16 = np.clip(audio_float32 * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()
        completed_sub = bool(rec.AcceptWaveform(pcm16))
        self._stream_chunk_count += 1

        if completed_sub:
            try:
                res_payload = json.loads(rec.Result() or "{}")
                sub_txt = str(res_payload.get("text", "")).strip()
                if "[unk]" in sub_txt:
                    self.last_open_has_unk = True
                words = res_payload.get("result") or []
                for w in words:
                    if w.get("word") == "[unk]":
                        self.last_open_has_unk = True
                    elif "conf" in w:
                        self._stream_open_confs.append(float(w["conf"]))
                if sub_txt and "[unk]" not in sub_txt:
                    self._stream_completed_parts.append(sub_txt)
                    self._stream_partial = " ".join(self._stream_completed_parts)
            except Exception:
                pass
            return self._stream_partial

        if emit_partial and (self._stream_chunk_count % 2) == 1:
            try:
                p_payload = json.loads(rec.PartialResult() or "{}")
                partial = str(p_payload.get("partial", "")).strip()
                if "[unk]" in partial:
                    partial = ""
                joined = " ".join(self._stream_completed_parts + ([partial] if partial else [])).strip()
                if joined:
                    self._stream_partial = joined
            except Exception:
                pass
        return self._stream_partial

    def finish_open_stream(self) -> str:
        """Finalize open-vocabulary stream immediately and return full transcribed text + confidence."""
        rec = self._stream_rec
        parts = list(self._stream_completed_parts)
        confs = list(self._stream_open_confs)
        has_unk = self.last_open_has_unk
        self._stream_rec = None
        self._stream_open_mode = False
        self._stream_chunk_count = 0
        self._stream_partial = ""
        self._stream_completed_parts = []
        self._stream_open_confs = []
        if rec is None:
            return ""
        payload = json.loads(rec.FinalResult() or "{}")
        tail = str(payload.get("text", "")).strip()
        if "[unk]" in tail:
            has_unk = True
        words = payload.get("result") or []
        for w in words:
            if w.get("word") == "[unk]":
                has_unk = True
            elif "conf" in w:
                confs.append(float(w["conf"]))
        if tail and "[unk]" not in tail:
            parts.append(tail)
        joined = " ".join(" ".join(parts).split())
        self.last_open_has_unk = has_unk
        if confs:
            mean_c = sum(confs) / len(confs)
            self.last_open_confidence = max(0.0, mean_c * (0.6 if has_unk else 1.0))
        else:
            self.last_open_confidence = (0.0 if (not joined or has_unk) else 0.78)
        return joined

    def finish_stream(self) -> CommandMatch | None:
        """Finalize active closed-grammar stream cleanly after speech endpoint."""
        rec = self._stream_rec
        phrases = self._stream_phrases
        parts = list(self._stream_completed_parts)
        self._stream_rec = None
        self._stream_open_mode = False
        self._stream_chunk_count = 0
        self._stream_partial = ""
        self._stream_completed_parts = []
        if rec is None:
            return None
        payload = json.loads(rec.FinalResult() or "{}")
        if parts and not payload.get("text"):
            payload["text"] = " ".join(parts)
        return self._match_payload(payload, phrases)

    def cancel_stream(self) -> None:
        self._stream_rec = None
        self._stream_open_mode = False
        self._stream_chunk_count = 0
        self._stream_partial = ""
        self._stream_completed_parts = []

    def _match_payload(self, payload: dict, phrases: list[str]) -> CommandMatch | None:
        text = str(payload.get("text", "")).strip()
        if not text:
            return None

        words = payload.get("result") or []
        if words:
            confs = [float(w.get("conf", 1.0)) for w in words if w.get("word") != "[unk]"]
            confidence = sum(confs) / len(confs) if confs else 0.0
        else:
            confidence = 0.85 if "[unk]" not in text else 0.0

        return match_closed_phrase(
            text=text,
            phrases=phrases,
            confidence=confidence,
            min_confidence=self.min_confidence,
        )

    def recognize(self, audio_float32: np.ndarray) -> CommandMatch | None:
        if audio_float32.size == 0:
            return None
        with self._lock:
            phrases = list(self.phrases)
            grammar_json = self._grammar_json
        pcm16 = np.clip(audio_float32 * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()
        rec = self._KaldiRecognizer(self._model, self.sample_rate, grammar_json)
        rec.SetWords(True)
        rec.AcceptWaveform(pcm16)
        payload = json.loads(rec.FinalResult() or "{}")
        return self._match_payload(payload, phrases)


class VoskStopWordWatcher:
    """Dedicated ultra-fast stop-only watcher sharing the loaded Vosk model (~0 extra RAM).

    Runs upstream of TTS echo-tail gating so spoken 'wait' / 'wait wait wait' / 'hold on'
    closes the dispatch gate immediately without triggering any other command.
    """

    STOP_PHRASES: tuple[str, ...] = ("wait", "wait wait", "wait wait wait", "hold on", "sleep", "[unk]")

    def __init__(self, recognizer: VoskClosedGrammarRecognizer) -> None:
        self._model = recognizer._model
        self._KaldiRecognizer = recognizer._KaldiRecognizer
        self._sample_rate = recognizer.sample_rate
        self._grammar_json = json.dumps(list(self.STOP_PHRASES))
        self._rec = self._new_rec()

    def _new_rec(self) -> Any:
        rec = self._KaldiRecognizer(self._model, self._sample_rate, self._grammar_json)
        try:
            rec.SetWords(True)
        except Exception:
            pass
        return rec

    def reset(self) -> None:
        self._rec = self._new_rec()

    @staticmethod
    def _extract_stop_token(text: str) -> str | None:
        clean = " ".join((text or "").lower().split())
        if not clean or "[unk]" in clean:
            return None
        if clean in {"wait", "wait wait", "wait wait wait", "hold on"}:
            return "wait_hold"
        if clean == "sleep":
            return "sleep"
        return None

    def feed_chunk(self, audio_float32: np.ndarray) -> str | None:
        if audio_float32.size == 0:
            return None
        pcm16 = np.clip(audio_float32 * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()
        done = bool(self._rec.AcceptWaveform(pcm16))
        if done:
            payload = json.loads(self._rec.Result() or "{}")
            hit = self._extract_stop_token(str(payload.get("text", "")))
            if hit is not None:
                self.reset()
                return hit
            return None
        p_payload = json.loads(self._rec.PartialResult() or "{}")
        hit = self._extract_stop_token(str(p_payload.get("partial", "")))
        if hit == "wait_hold":
            self.reset()
            return hit
        return None


class SherpaClosedGrammarRecognizer:
    """Optional Sherpa-ONNX offline/keyword command recognizer adapter."""

    def __init__(
        self,
        tokens_path: Path,
        encoder_path: Path,
        decoder_path: Path,
        joiner_path: Path,
        phrases: list[str],
        sample_rate: int = 16000,
        min_confidence: float = 0.65,
    ) -> None:
        import sherpa_onnx

        self.phrases = list(phrases)
        self.sample_rate = int(sample_rate)
        self.min_confidence = float(min_confidence)
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            tokens=str(tokens_path),
            encoder=str(encoder_path),
            decoder=str(decoder_path),
            joiner=str(joiner_path),
            num_threads=2,
            sample_rate=self.sample_rate,
            decoding_method="greedy_search",
        )

    def recognize(self, audio_float32: np.ndarray) -> CommandMatch | None:
        if audio_float32.size == 0:
            return None
        stream = self._recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, np.asarray(audio_float32, dtype=np.float32))
        self._recognizer.decode_stream(stream)
        text = str(stream.result.text).strip()
        return match_closed_phrase(
            text=text,
            phrases=self.phrases,
            confidence=0.90 if text else 0.0,
            min_confidence=self.min_confidence,
        )


def create_command_recognizer(
    audio_cfg: AudioConfig,
    models_cfg: ModelsConfig,
) -> CommandRecognizerBackend:
    """Factory creating configured closed-grammar command recognizer."""
    phrases = build_grammar_phrases(audio_cfg)
    if audio_cfg.asr_backend == "vosk":
        if audio_cfg.command_model_path:
            model_path = resolve_app_path(audio_cfg.command_model_path)
        else:
            model_path = resolve_app_path(
                models_cfg.vosk_en_in
                if audio_cfg.asr_language == "en-in"
                else models_cfg.vosk_en_us
            )
        if not model_path.exists():
            for alt in (models_cfg.vosk_en_us, models_cfg.vosk_en_in):
                candidate = resolve_app_path(alt)
                if candidate.exists():
                    logger.info("Configured Vosk model missing at %s; falling back to %s", model_path, candidate)
                    model_path = candidate
                    break
        return VoskClosedGrammarRecognizer(
            model_path=model_path,
            phrases=phrases,
            sample_rate=audio_cfg.sample_rate,
            min_confidence=audio_cfg.command_confidence_min,
        )
    raise ValueError(
        f"Unsupported or unconfigured asr_backend={audio_cfg.asr_backend!r}. "
        "Use 'vosk' or instantiate SherpaClosedGrammarRecognizer with model paths."
    )
