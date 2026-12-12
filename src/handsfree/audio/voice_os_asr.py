"""Hybrid two-tier ASR pipeline for Voice OS desktop control.

Tier 1 (Zero-Lag Streaming): Dynamic-grammar Vosk streaming (~1 ms/chunk while
       speaking, ~6 ms post-speech finalize) seeded live with all fixed actions,
       installed apps, open window titles, and foreground screen UIA controls/tabs.
Tier 2 (Async Open-Vocab Fallback): Context-biased faster-whisper tiny.en int8
       for arbitrary free-form 'type ...' / 'find ...' or out-of-vocabulary phrases.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
import time
from typing import Callable, Iterable

import numpy as np

from handsfree.audio.commands import CommandMatch, CommandRecognizerBackend
from handsfree.audio.dictation import LazyDictationEngine, normalize_speech_level
from handsfree.audio.intent_parser import VoiceIntent, parse_voice_intent
from handsfree.platform.ui_automation import UIElement
from handsfree.voice_os.action_catalog import ACTION_CATALOG, ActionClassifier, ClassifiedAction


def _build_base_reflex_commands() -> tuple[str, ...]:
    phrases: list[str] = []
    seen: set[str] = set()
    for spec in ACTION_CATALOG:
        if not spec.requires_target:
            for trig in spec.triggers:
                clean = " ".join(trig.lower().split())
                if clean and clean not in seen:
                    seen.add(clean)
                    phrases.append(clean)
    return tuple(phrases)


REFLEX_COMMANDS: tuple[str, ...] = _build_base_reflex_commands()

NUMBER_WORDS_FOR_GRAMMAR: tuple[str, ...] = (
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty",
)

VOICE_OS_GRAMMAR_PHRASES: tuple[str, ...] = (
    REFLEX_COMMANDS
    + tuple(f"pick {w}" for w in NUMBER_WORDS_FOR_GRAMMAR)
    + tuple(f"choose {w}" for w in NUMBER_WORDS_FOR_GRAMMAR)
    + tuple(f"number {w}" for w in NUMBER_WORDS_FOR_GRAMMAR)
    + tuple(f"option {w}" for w in NUMBER_WORDS_FOR_GRAMMAR)
    + NUMBER_WORDS_FOR_GRAMMAR
)

_ORDINAL_PREFIX_RE = re.compile(r"^\d+[\.\)\-\:\s]+")
_CLEAN_ALPHA_RE = re.compile(r"[^a-z\s]+")


def _normalize_grammar_slot(raw: str, max_words: int = 4) -> list[str]:
    """Produce clean lowercase alpha-word slots suitable for fast Kaldi grammar FSTs."""
    text = (raw or "").lower().strip()
    if not text:
        return []
    out: list[str] = []
    stripped_ord = _ORDINAL_PREFIX_RE.sub("", text).strip()
    candidates = [text] if stripped_ord == text else [stripped_ord, text]
    for cand in candidates:
        # Strip shortcut hints like '(Ctrl+W)' before alpha cleaning
        cand = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", cand)
        cand = _CLEAN_ALPHA_RE.sub(" ", cand)
        words = cand.split()
        if 1 <= len(words) <= max_words:
            phrase = " ".join(words)
            if phrase not in out:
                out.append(phrase)
    return out


def build_dynamic_voice_phrases(
    base_phrases: Iterable[str] = VOICE_OS_GRAMMAR_PHRASES,
    *,
    screen_elements: Iterable[UIElement] = (),
    app_names: Iterable[str] = (),
    open_windows: Iterable[str] = (),
    max_phrases: int = 480,
) -> list[str]:
    """Build a compact dynamic grammar combining core commands + live desktop targets."""
    result: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> bool:
        if len(result) >= max_phrases:
            return False
        if p and p not in seen:
            seen.add(p)
            result.append(p)
        return len(result) < max_phrases

    # 1. Core fixed commands, mode switches, number picks, and YAML shortcuts
    for p in base_phrases:
        clean = " ".join(str(p).lower().strip().split())
        if clean:
            _add(clean)

    # 2. Live active screen buttons, menus, links, and browser/IDE tabs (highest immediate intent)
    for elem in screen_elements:
        if len(result) >= max_phrases:
            break
        if not getattr(elem, "enabled", True) or getattr(elem, "offscreen", False):
            continue
        ctype = getattr(elem, "control_type", "")
        for slot in _normalize_grammar_slot(getattr(elem, "name", ""), max_words=4):
            _add(f"select {slot}")
            _add(f"click {slot}")
            _add(f"open {slot}")
            _add(f"double click {slot}")
            _add(f"right click {slot}")
            if ctype in {"TabItem", "TreeItem", "ListItem"}:
                _add(f"switch to {slot}")
                _add(f"switch to {slot} tab")
                _add(f"open {slot} tab")

    # 3. Running window titles ("Google Chrome - YouTube" -> both parts)
    for title in open_windows:
        if len(result) >= max_phrases:
            break
        for seg in str(title).split(" - ")[:2]:
            for slot in _normalize_grammar_slot(seg, max_words=4):
                _add(f"switch to {slot}")
                _add(f"focus {slot}")

    # 4. Indexed Start Menu & system applications
    for app in app_names:
        if len(result) >= max_phrases:
            break
        for slot in _normalize_grammar_slot(str(app), max_words=4):
            _add(f"open {slot}")
            _add(f"launch {slot}")
            _add(f"switch to {slot}")

    return result


@dataclass(frozen=True, slots=True)
class VoiceRecognitionResult:
    raw_text: str
    intent: VoiceIntent | None
    source: str  # "vosk" | "whisper" | "none"
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    latency_ms: float = 0.0
    classified: ClassifiedAction | None = None
    asr_confidence: float | None = None  # None when unknown; never averaged across ASR backends
    utterance_id: str | None = None


def build_whisper_context_prompt(
    screen_labels: Iterable[str] = (),
    app_names: Iterable[str] = (),
    *,
    max_chars: int = 360,
) -> str:
    """Build a concise domain prompt biasing faster-whisper toward live screen labels and apps."""
    parts: list[str] = ["Windows desktop voice assistant."]
    seen: set[str] = set()
    clean_apps: list[str] = []
    for name in app_names:
        norm = " ".join(str(name).split())
        key = norm.casefold()
        if not norm or len(norm) > 32 or key in seen:
            continue
        seen.add(key)
        clean_apps.append(norm)
        if len(clean_apps) >= 18:
            break

    clean_labels: list[str] = []
    for label in screen_labels:
        norm = " ".join(str(label).split())
        key = norm.casefold()
        if not norm or len(norm) > 36 or key in seen:
            continue
        seen.add(key)
        clean_labels.append(norm)
        if len(clean_labels) >= 24:
            break

    if clean_apps:
        parts.append("Apps: " + ", ".join(clean_apps) + ".")
    if clean_labels:
        parts.append("Screen buttons: " + ", ".join(clean_labels) + ".")

    prompt = " ".join(parts)
    if len(prompt) > max_chars:
        prompt = prompt[:max_chars].rsplit(" ", 1)[0]
    return prompt


class VoiceCommandPipeline:
    """Two-tier Voice OS recognition and intent parsing pipeline."""

    def __init__(
        self,
        *,
        command_recognizer: CommandRecognizerBackend | None = None,
        dictation_engine: LazyDictationEngine | None = None,
        yaml_commands: Iterable[str] = (),
        min_whisper_avg_logprob: float = -1.15,
        max_whisper_no_speech_prob: float = 0.65,
    ) -> None:
        self.command_recognizer = command_recognizer
        self.dictation_engine = dictation_engine
        self.yaml_commands = tuple(yaml_commands)
        self.min_whisper_avg_logprob = float(min_whisper_avg_logprob)
        self.max_whisper_no_speech_prob = float(max_whisper_no_speech_prob)
        self._classifier = ActionClassifier()

    @staticmethod
    def _to_float32(audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio)
        if arr.size == 0:
            return np.zeros((0,), dtype=np.float32)
        if arr.dtype == np.float32:
            return arr
        if np.issubdtype(arr.dtype, np.integer):
            return arr.astype(np.float32) / 32768.0
        return arr.astype(np.float32)

    def warm_whisper(self, now: float | None = None) -> None:
        """Pre-load the local Whisper model (used in dedicated Voice Control mode)."""
        if self.dictation_engine is not None:
            self.dictation_engine.ensure_loaded(now=now)

    def classify_transcript(
        self,
        transcript: str,
        *,
        source: str = "vosk",
        number_mode: bool = False,
        clarify_mode: bool = False,
        held_mode: bool = False,
        started_ts: float | None = None,
        asr_confidence: float | None = None,
        utterance_id: str | None = None,
    ) -> VoiceRecognitionResult:
        """Convert recognized text directly into Stage-2 ClassifiedAction + VoiceIntent."""
        clean = " ".join((transcript or "").strip().split())
        t0 = time.perf_counter() if started_ts is None else started_ts
        if not clean:
            return VoiceRecognitionResult(
                raw_text="",
                intent=None,
                source=source,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                asr_confidence=asr_confidence,
                utterance_id=utterance_id,
            )
        classified = self._classifier.classify(
            clean,
            yaml_commands=self.yaml_commands,
            number_mode=number_mode,
            clarify_mode=clarify_mode,
            held_mode=held_mode,
        )
        intent = parse_voice_intent(
            clean,
            yaml_commands=self.yaml_commands,
            number_mode=number_mode,
        )
        return VoiceRecognitionResult(
            raw_text=clean,
            intent=intent,
            source=source,
            avg_logprob=-0.1,
            no_speech_prob=0.0,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            classified=classified,
            asr_confidence=asr_confidence,
            utterance_id=utterance_id,
        )

    def process_utterance(
        self,
        audio_samples: np.ndarray,
        *,
        pre_matched_command: CommandMatch | None = None,
        screen_labels: Iterable[str] = (),
        app_names: Iterable[str] = (),
        number_mode: bool = False,
        clarify_mode: bool = False,
        held_mode: bool = False,
        now: float | None = None,
        utterance_id: str | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        skip_tier1: bool = False,
    ) -> VoiceRecognitionResult:
        """Recognize spoken desktop command via Tier-1 Vosk then optional bounded Whisper."""
        t0 = time.perf_counter()
        audio_f32 = normalize_speech_level(self._to_float32(audio_samples))

        if is_cancelled is not None and is_cancelled():
            return VoiceRecognitionResult(
                raw_text="",
                intent=None,
                source="none",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                utterance_id=utterance_id,
            )

        # Tier 1: Streaming/Batch Vosk closed-grammar high-confidence fast path (~6 ms post-speech)
        tier1_match = None if skip_tier1 else pre_matched_command
        if not skip_tier1 and tier1_match is None and self.command_recognizer is not None and audio_f32.size > 0:
            tier1_match = self.command_recognizer.recognize(audio_f32)

        t1_conf = float(getattr(tier1_match, "confidence", 0.0) or 0.0) if tier1_match is not None else 0.0
        if tier1_match is not None and tier1_match.phrase and (t1_conf >= 0.85 or self.dictation_engine is None):
            classified = self._classifier.classify(
                tier1_match.phrase,
                yaml_commands=self.yaml_commands,
                number_mode=number_mode,
                clarify_mode=clarify_mode,
                held_mode=held_mode,
            )
            intent = parse_voice_intent(
                tier1_match.phrase,
                yaml_commands=self.yaml_commands,
                number_mode=number_mode,
            )
            if intent is not None or classified is not None:
                conf_val = t1_conf if t1_conf > 0.0 else None
                return VoiceRecognitionResult(
                    raw_text=tier1_match.phrase,
                    intent=intent,
                    source="vosk",
                    avg_logprob=-0.1,
                    no_speech_prob=0.0,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    classified=classified,
                    asr_confidence=conf_val,
                    utterance_id=utterance_id,
                )

        # Tier 2: Context-biased local faster-whisper for open-vocabulary/custom targets
        if self.dictation_engine is None or audio_f32.size == 0:
            return VoiceRecognitionResult(
                raw_text="",
                intent=None,
                source="none",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                utterance_id=utterance_id,
            )

        if is_cancelled is not None and is_cancelled():
            return VoiceRecognitionResult(
                raw_text="",
                intent=None,
                source="none",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                utterance_id=utterance_id,
            )

        prompt = build_whisper_context_prompt(screen_labels=screen_labels, app_names=app_names)
        transcript, avg_lp, no_speech = self.dictation_engine.transcribe_with_meta(
            audio_f32,
            now=now,
            initial_prompt=prompt,
            min_avg_logprob=self.min_whisper_avg_logprob,
            max_no_speech_prob=self.max_whisper_no_speech_prob,
        )
        # Discard late Whisper transcript cleanly if cancelled / superseded while decoding
        if is_cancelled is not None and is_cancelled():
            return VoiceRecognitionResult(
                raw_text="",
                intent=None,
                source="whisper",
                avg_logprob=avg_lp,
                no_speech_prob=no_speech,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                utterance_id=utterance_id,
            )
        if not transcript:
            return VoiceRecognitionResult(
                raw_text="",
                intent=None,
                source="whisper",
                avg_logprob=avg_lp,
                no_speech_prob=no_speech,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                utterance_id=utterance_id,
            )

        classified = self._classifier.classify(
            transcript,
            yaml_commands=self.yaml_commands,
            number_mode=number_mode,
            clarify_mode=clarify_mode,
            held_mode=held_mode,
        )
        intent = parse_voice_intent(
            transcript,
            yaml_commands=self.yaml_commands,
            number_mode=number_mode,
        )
        # Keep Whisper avg_logprob separate from Vosk confidence (None if logprob unavailable)
        whisper_conf = max(0.0, min(1.0, 1.0 + float(avg_lp))) if avg_lp < 0.0 else None
        return VoiceRecognitionResult(
            raw_text=transcript,
            intent=intent,
            source="whisper",
            avg_logprob=avg_lp,
            no_speech_prob=no_speech,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            classified=classified,
            asr_confidence=whisper_conf,
            utterance_id=utterance_id,
        )
