"""Multi-signal screen element grounding for Voice OS.

Matches spoken UI element targets ("save", "downloads", "settings") against
live Windows UIA elements using normalized exact/prefix match, token overlap,
fuzzy sequence similarity, English Soundex phonetic matching, and interactive
control-type priors, with explicit ambiguity detection for [1..N] disambiguation.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Iterable

from handsfree.platform.ui_automation import UIElement


_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_PAREN_HINT_RE = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_SHORTCUT_TAIL_RE = re.compile(r"(?:\bctrl|\balt|\bshift|\bwin)\s*\+\s*[a-z0-9]+$", re.IGNORECASE)

DESTRUCTIVE_LABEL_RE = re.compile(
    r"\b(?:"
    r"delete|remove|erase|format|uninstall|reset|"
    r"shut\s+down|shutdown|restart|sign\s+out|log\s+out|"
    r"empty\s+recycle|purchase|buy|pay\s+now|place\s+order"
    r")\b",
    re.IGNORECASE,
)

_TYPE_PRIORS: dict[str, float] = {
    "Button": 0.04,
    "SplitButton": 0.04,
    "MenuItem": 0.04,
    "TabItem": 0.04,
    "Hyperlink": 0.04,
    "ListItem": 0.025,
    "TreeItem": 0.025,
    "CheckBox": 0.025,
    "RadioButton": 0.025,
    "ComboBox": 0.02,
    "Edit": 0.02,
    "DataItem": 0.02,
    "HeaderItem": 0.015,
    "Slider": 0.01,
    "Spinner": 0.01,
}

_SOUNDEX_MAP = {
    "b": "1", "f": "1", "p": "1", "v": "1",
    "c": "2", "g": "2", "j": "2", "k": "2", "q": "2", "s": "2", "x": "2", "z": "2",
    "d": "3", "t": "3",
    "l": "4",
    "m": "5", "n": "5",
    "r": "6",
}


def is_destructive_label(label: str) -> bool:
    """Return True if a UI element label implies an irreversible or destructive action."""
    return bool(DESTRUCTIVE_LABEL_RE.search(label or ""))


def _normalize_raw(text: str) -> str:
    lowered = (text or "").lower().replace("&", " and ")
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return " ".join(cleaned.split())


def _normalize_clean(text: str) -> str:
    stripped = _PAREN_HINT_RE.sub(" ", text or "")
    stripped = _SHORTCUT_TAIL_RE.sub(" ", stripped)
    return _normalize_raw(stripped)


def soundex(word: str) -> str:
    """Compute a standard 4-character American Soundex code for an ASCII word."""
    letters = [ch for ch in (word or "").lower() if "a" <= ch <= "z"]
    if not letters:
        return ""
    first = letters[0].upper()
    encoded: list[str] = []
    prev_digit = _SOUNDEX_MAP.get(letters[0], "")
    for ch in letters[1:]:
        digit = _SOUNDEX_MAP.get(ch, "")
        if digit and digit != prev_digit:
            encoded.append(digit)
        if digit:
            prev_digit = digit
        elif ch not in ("h", "w"):
            prev_digit = ""
    return (first + "".join(encoded) + "000")[:4]


def _phonetic_overlap(q_tokens: list[str], t_tokens: list[str]) -> float:
    if not q_tokens or not t_tokens:
        return 0.0
    t_codes = {soundex(tok) for tok in t_tokens if len(tok) >= 2}
    t_codes.discard("")
    if not t_codes:
        return 0.0
    hits = 0
    for q_tok in q_tokens:
        if len(q_tok) < 2:
            if q_tok in t_tokens:
                hits += 1
            continue
        code = soundex(q_tok)
        if code and code in t_codes:
            hits += 1
    return hits / len(q_tokens)


@dataclass(frozen=True, slots=True)
class ScoredElement:
    element: UIElement
    score: float


@dataclass(frozen=True, slots=True)
class GroundingResult:
    status: str  # "matched" | "ambiguous" | "not_found"
    query: str
    selected: UIElement | None = None
    candidates: tuple[ScoredElement, ...] = ()
    best_score: float = 0.0


class ElementGrounder:
    """Rank and ground spoken UI labels to live foreground UIElements."""

    def __init__(
        self,
        *,
        accept_threshold: float = 0.68,
        reject_threshold: float = 0.58,
        ambiguity_margin: float = 0.08,
        max_candidates: int = 8,
    ) -> None:
        self.accept_threshold = float(accept_threshold)
        self.reject_threshold = float(reject_threshold)
        self.ambiguity_margin = float(ambiguity_margin)
        self.max_candidates = max(2, int(max_candidates))

    def score_element(self, query: str, element: UIElement) -> float:
        """Compute match confidence in [0.0, 1.0] for one candidate UIElement."""
        if not element.enabled or element.offscreen:
            return 0.0

        q = _normalize_raw(query)
        t_raw = _normalize_raw(element.name)
        t_clean = _normalize_clean(element.name)
        if not q or (not t_raw and not t_clean):
            return 0.0

        best = 0.0
        for target in {t_raw, t_clean}:
            if not target:
                continue
            best = max(best, self._score_pair(q, target, element.control_type))
        return best

    def _score_pair(self, q: str, t: str, control_type: str) -> float:
        if q == t:
            return 1.0

        q_tokens = q.split()
        t_tokens = t.split()
        q_set = set(q_tokens)
        t_set = set(t_tokens)

        # 1. Exact / prefix / whole-phrase containment
        exact_prefix = 0.0
        if t.startswith(q) and len(q) >= 2:
            # Slightly prefer closer total lengths ("save" -> "save as" beats "save all open files")
            len_ratio = len(q) / max(len(t), 1)
            exact_prefix = 0.84 + 0.11 * len_ratio
        elif re.search(rf"\b{re.escape(q)}\b", t):
            len_ratio = len(q) / max(len(t), 1)
            exact_prefix = 0.78 + 0.12 * len_ratio
        elif len(t) >= 3 and re.search(rf"\b{re.escape(t)}\b", q):
            exact_prefix = 0.76

        # 2. Token overlap (recall-weighted with Jaccard precision tiebreak)
        inter = len(q_set & t_set)
        union = len(q_set | t_set)
        token_score = 0.0
        if inter > 0 and union > 0:
            recall = inter / len(q_set)
            jaccard = inter / union
            token_score = 0.72 * recall + 0.28 * jaccard

        # 3. Fuzzy character similarity
        seq_ratio = SequenceMatcher(None, q, t).ratio()
        if len(q_tokens) == 1 and len(t_tokens) > 1:
            best_tok_seq = max(SequenceMatcher(None, q, tok).ratio() for tok in t_tokens)
            seq_ratio = max(seq_ratio, 0.90 * best_tok_seq)

        # 4. Phonetic Soundex overlap
        phonetic = _phonetic_overlap(q_tokens, t_tokens)

        lexical = max(exact_prefix, 0.90 * token_score, 0.88 * seq_ratio)
        phonetic_bonus = 0.16 * phonetic if (seq_ratio >= 0.45 or token_score > 0.0) else 0.0
        type_prior = _TYPE_PRIORS.get(control_type, 0.0) if lexical >= 0.35 else 0.0

        return min(0.99, round(lexical + phonetic_bonus + type_prior, 4))

    def ground(self, query: str, elements: Iterable[UIElement]) -> GroundingResult:
        """Ground a spoken query against candidate screen elements."""
        q_norm = _normalize_raw(query)
        if not q_norm:
            return GroundingResult(status="not_found", query=query)

        scored: list[ScoredElement] = []
        for elem in elements:
            score = self.score_element(q_norm, elem)
            if score >= self.reject_threshold:
                scored.append(ScoredElement(element=elem, score=score))

        if not scored:
            return GroundingResult(status="not_found", query=query)

        scored.sort(
            key=lambda item: (
                -item.score,
                item.element.rect[1] // 18,
                item.element.rect[0],
            )
        )
        top = scored[0]
        top_slice = tuple(scored[: self.max_candidates])

        if len(scored) >= 2:
            second = scored[1]
            # Trigger [1..N] badges when two candidates tie closely OR top falls
            # inside the uncertain [reject_threshold, accept_threshold) band.
            if (top.score - second.score) < self.ambiguity_margin:
                ambiguous = tuple(
                    s for s in top_slice if (top.score - s.score) <= self.ambiguity_margin + 0.04
                )
                return GroundingResult(
                    status="ambiguous",
                    query=query,
                    selected=None,
                    candidates=ambiguous[: self.max_candidates],
                    best_score=top.score,
                )

        if top.score >= self.accept_threshold:
            return GroundingResult(
                status="matched",
                query=query,
                selected=top.element,
                candidates=top_slice,
                best_score=top.score,
            )

        return GroundingResult(
            status="ambiguous",
            query=query,
            selected=None,
            candidates=top_slice,
            best_score=top.score,
        )
