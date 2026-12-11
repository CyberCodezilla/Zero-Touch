"""Compatibility alias re-exporting closed-grammar command ASR helpers (Phase 3 Section 5)."""

from handsfree.audio.commands import (
    CommandMatch,
    CommandRecognizerBackend,
    SherpaClosedGrammarRecognizer,
    VoskClosedGrammarRecognizer,
    build_grammar_phrases,
    create_command_recognizer,
    match_closed_phrase,
)

__all__ = [
    "CommandMatch",
    "CommandRecognizerBackend",
    "SherpaClosedGrammarRecognizer",
    "VoskClosedGrammarRecognizer",
    "build_grammar_phrases",
    "create_command_recognizer",
    "match_closed_phrase",
]
