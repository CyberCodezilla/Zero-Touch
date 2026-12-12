"""Deterministic semantic Voice Intent Parser delegating to Voice OS Stage-2 ActionCatalog."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from handsfree.voice_os.action_catalog import ActionClassifier


@dataclass(frozen=True, slots=True)
class VoiceIntent:
    kind: str
    action: str
    target: str = ""
    count: int = 1
    is_destructive: bool = False
    raw_text: str = ""
    target_hint: str = "auto"
    category: str = ""


_DEFAULT_CLASSIFIER = ActionClassifier()


def parse_voice_intent(
    raw_text: str,
    yaml_commands: Iterable[str] | None = None,
    number_mode: bool = False,
) -> VoiceIntent | None:
    """Classify spoken command text via the Smart Action Catalog into a VoiceIntent."""
    classified = _DEFAULT_CLASSIFIER.classify(
        raw_text,
        yaml_commands=yaml_commands,
        number_mode=number_mode,
    )
    if classified is None:
        return None
    return VoiceIntent(
        kind=classified.kind,
        action=classified.action_canon,
        target=classified.target,
        count=classified.count,
        is_destructive=classified.is_destructive,
        raw_text=classified.raw_text,
        target_hint=classified.target_hint,
        category=classified.category,
    )
