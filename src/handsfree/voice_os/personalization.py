"""Bounded local personalization store: scoped voice aliases, 3-correction suggestions, and pointer A/B feel trials."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import logging
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import yaml

from handsfree.config import (
    _deep_merge,
    _replace_yaml,
    _settings_path,
    load_camera_mode_cache,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MAX_ALIASES = 64

RESERVED_PHRASES: frozenset[str] = frozenset({
    "sleep",
    "go to sleep",
    "pause",
    "pause tracking",
    "wake",
    "wake up",
    "resume",
    "resume tracking",
    "cancel",
    "no",
    "abort",
    "never mind",
    "confirm",
    "yes",
    "proceed",
    "stop dictation",
    "exit dictation",
    "stop",
    "kill",
    "emergency stop",
})

DESTRUCTIVE_ACTIONS: frozenset[str] = frozenset({
    "close_window",
    "press_delete",
    "close_ambiguous",
    "delete",
    "format",
    "uninstall",
    "shutdown",
})

_TEACH_RE = re.compile(
    r"""^when\s+i\s+say\s+(['"])(.+?)\1[\s,]+(?:then\s+)?(.+)$""",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ScopedAlias:
    phrase: str
    action_id: str
    target: str = ""
    scope: str = "global"  # "global" or app/window scope identifier
    is_destructive: bool = False
    approved_at: float = 0.0
    use_count: int = 0


@dataclass(frozen=True, slots=True)
class PendingAliasProposal:
    phrase: str
    action_id: str
    target: str
    scope: str
    question_text: str
    source: str  # "explicit_teach" | "three_corrections"
    conflict_with: str = ""
    rejected_reason: str = ""


@dataclass(frozen=True, slots=True)
class PointerTrialSample:
    preset: str
    target_size: str  # "small" | "large"
    acquisition_ms: float
    overshoot_px: float
    hit: bool


@dataclass(slots=True)
class PointerABTrialManager:
    """Compares candidate vs current pointer feel in the tutorial with matched small & large targets."""

    current_preset: str = "balanced"
    candidate_preset: str = "steadier"
    previous_preset: str | None = None
    fatigue_reported: bool = False
    samples: list[PointerTrialSample] = field(default_factory=list)
    awaiting_keep_decision: bool = False

    def is_adaptation_allowed(
        self,
        *,
        in_sandbox: bool,
        dragging: bool = False,
        profile_changing: bool = False,
        ambiguous_ownership: bool = False,
    ) -> bool:
        """Disable any adaptation during desktop use, fatigue reports, profile switches, drag, or ambiguity."""
        if not in_sandbox:
            return False
        if dragging or profile_changing or self.fatigue_reported or ambiguous_ownership:
            return False
        return True

    def start_comparison(
        self,
        candidate_preset: str,
        *,
        in_sandbox: bool,
        dragging: bool = False,
        profile_changing: bool = False,
        ambiguous_ownership: bool = False,
    ) -> bool:
        if not self.is_adaptation_allowed(
            in_sandbox=in_sandbox,
            dragging=dragging,
            profile_changing=profile_changing,
            ambiguous_ownership=ambiguous_ownership,
        ):
            return False
        self.candidate_preset = candidate_preset
        self.samples.clear()
        self.awaiting_keep_decision = False
        return True

    def record_sample(
        self,
        *,
        preset: str,
        target_size: str,
        acquisition_ms: float,
        overshoot_px: float,
        hit: bool,
        in_sandbox: bool,
    ) -> None:
        if not in_sandbox or target_size not in {"small", "large"}:
            return
        self.samples.append(
            PointerTrialSample(
                preset=preset,
                target_size=target_size,
                acquisition_ms=float(acquisition_ms),
                overshoot_px=float(overshoot_px),
                hit=bool(hit),
            )
        )
        cur_sizes = {s.target_size for s in self.samples if s.preset == self.current_preset}
        cand_sizes = {s.target_size for s in self.samples if s.preset == self.candidate_preset}
        if {"small", "large"}.issubset(cur_sizes) and {"small", "large"}.issubset(cand_sizes):
            self.awaiting_keep_decision = True

    def summary(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for p in {self.current_preset, self.candidate_preset}:
            rows = [s for s in self.samples if s.preset == p]
            if not rows:
                continue
            hits = sum(1 for r in rows if r.hit)
            avg_ms = sum(r.acquisition_ms for r in rows) / len(rows)
            avg_over = sum(r.overshoot_px for r in rows) / len(rows)
            out[p] = {
                "samples": float(len(rows)),
                "hit_rate": round(hits / len(rows), 3),
                "avg_ms": round(avg_ms, 1),
                "avg_overshoot_px": round(avg_over, 1),
            }
        return out

    def keep_candidate(self) -> str:
        self.previous_preset = self.current_preset
        self.current_preset = self.candidate_preset
        self.awaiting_keep_decision = False
        return self.current_preset

    def restore_previous(self) -> str:
        if self.previous_preset is not None:
            self.current_preset, self.previous_preset = self.previous_preset, self.current_preset
        self.awaiting_keep_decision = False
        return self.current_preset

    def reset_default(self) -> str:
        self.previous_preset = self.current_preset
        self.current_preset = "balanced"
        self.awaiting_keep_decision = False
        return self.current_preset


class LocalPersonalizationStore:
    """Atomic versioned YAML store for explicitly accepted scoped voice aliases and aggregate counters."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else _settings_path("personalization.yaml")
        self._lock = threading.RLock()
        self.aliases: dict[tuple[str, str], ScopedAlias] = {}  # (norm_phrase, norm_scope) -> ScopedAlias
        self.device_scope: dict[str, str] = {"camera": "", "hand": "", "monitor": ""}
        self.counters: dict[str, int] = {
            "direct_executions": 0,
            "clarifications_resolved": 0,
            "aborts": 0,
            "correction_suggestions": 0,
        }
        self.pointer_prefs: dict[str, str] = {"current_feel": "balanced", "previous_feel": "balanced"}
        # Bounded in-memory correction counts: (phrase, action_id, target, scope) -> count (never logged as transcripts)
        self._correction_counts: dict[tuple[str, str, str, str], int] = {}
        self.pending_proposal: PendingAliasProposal | None = None
        self.load()

    @staticmethod
    def _norm(text: str) -> str:
        return " ".join((text or "").lower().strip().split())

    def _serialize(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "device_scope": dict(self.device_scope),
            "pointer_prefs": dict(self.pointer_prefs),
            "counters": {k: int(v) for k, v in self.counters.items()},
            "aliases": [
                {
                    "phrase": a.phrase,
                    "action_id": a.action_id,
                    "target": a.target,
                    "scope": a.scope,
                    "is_destructive": False,
                    "approved_at": round(float(a.approved_at), 2),
                    "use_count": int(a.use_count),
                }
                for a in list(self.aliases.values())[:MAX_ALIASES]
            ],
        }

    @classmethod
    def _validate_payload(cls, data: Any) -> dict[str, Any]:
        if not isinstance(data, dict):
            raise ValueError("Personalization import must be a YAML mapping")
        ver = data.get("schema_version")
        if ver != SCHEMA_VERSION:
            raise ValueError(f"Unsupported personalization schema_version: {ver!r}")
        aliases = data.get("aliases", [])
        if not isinstance(aliases, list):
            raise ValueError("Personalization 'aliases' must be a list")
        for row in aliases:
            if not isinstance(row, dict):
                raise ValueError("Each alias entry must be a mapping")
            phrase = cls._norm(str(row.get("phrase", "")))
            act = cls._norm(str(row.get("action_id", "")))
            if not phrase or not act:
                raise ValueError("Alias entries require non-empty 'phrase' and 'action_id'")
            if phrase in RESERVED_PHRASES:
                raise ValueError(f"Reserved word '{phrase}' rejected in personalization import")
            if act in DESTRUCTIVE_ACTIONS or bool(row.get("is_destructive", False)):
                raise ValueError(f"Destructive action '{act}' cannot be imported as auto-executing alias")
        return data

    def load(self) -> bool:
        """Load atomic primary or .bak file safely on corruption; returns True if loaded cleanly."""
        with self._lock:
            for cand in (self.path, self.path.with_suffix(self.path.suffix + ".bak")):
                if not cand.exists():
                    continue
                try:
                    raw = yaml.safe_load(cand.read_text(encoding="utf-8"))
                    validated = self._validate_payload(raw)
                    self._apply_validated_dict(validated)
                    return True
                except Exception as exc:
                    logger.warning("Skipping corrupt personalization file %s: %s", cand.name, exc)
                    continue
            return False

    def _apply_validated_dict(self, data: dict[str, Any]) -> None:
        self.aliases.clear()
        dev = data.get("device_scope", {})
        if isinstance(dev, dict):
            for k in ("camera", "hand", "monitor"):
                if k in dev:
                    self.device_scope[k] = str(dev[k])
        pp = data.get("pointer_prefs", {})
        if isinstance(pp, dict):
            for k in ("current_feel", "previous_feel"):
                if k in pp and str(pp[k]) in {"steadier", "balanced", "faster"}:
                    self.pointer_prefs[k] = str(pp[k])
        cnt = data.get("counters", {})
        if isinstance(cnt, dict):
            for k in self.counters:
                if k in cnt and isinstance(cnt[k], (int, float)):
                    self.counters[k] = max(0, int(cnt[k]))
        for row in data.get("aliases", [])[:MAX_ALIASES]:
            phrase = self._norm(str(row["phrase"]))
            scope = self._norm(str(row.get("scope", "global"))) or "global"
            self.aliases[(phrase, scope)] = ScopedAlias(
                phrase=phrase,
                action_id=self._norm(str(row["action_id"])),
                target=" ".join(str(row.get("target", "")).split()),
                scope=scope,
                is_destructive=False,
                approved_at=float(row.get("approved_at", 0.0)),
                use_count=max(0, int(row.get("use_count", 0))),
            )

    def save(self) -> Path:
        """Atomically persist primary settings while keeping previous .bak revision."""
        with self._lock:
            if self.path.exists():
                try:
                    cur = yaml.safe_load(self.path.read_text(encoding="utf-8"))
                    if isinstance(cur, dict) and cur.get("schema_version") == SCHEMA_VERSION:
                        _replace_yaml(self.path.with_suffix(self.path.suffix + ".bak"), cur)
                except Exception:
                    pass
            _replace_yaml(self.path, self._serialize())
            return self.path

    def import_yaml(self, source_path: Path) -> Path:
        """Strictly validate external import before mutating state; rejects malformed/unsafe files."""
        raw = yaml.safe_load(Path(source_path).read_text(encoding="utf-8"))
        validated = self._validate_payload(raw)
        with self._lock:
            self._apply_validated_dict(validated)
            return self.save()

    def restore_previous_revision(self) -> bool:
        """Revert personalization store to previous .bak atomic snapshot if present."""
        bak = self.path.with_suffix(self.path.suffix + ".bak")
        if not bak.exists():
            return False
        with self._lock:
            try:
                raw = yaml.safe_load(bak.read_text(encoding="utf-8"))
                validated = self._validate_payload(raw)
                self._apply_validated_dict(validated)
                _replace_yaml(self.path, self._serialize())
                return True
            except Exception as exc:
                logger.warning("Could not restore previous personalization revision: %s", exc)
                return False

    def propose_explicit_alias(
        self,
        utterance: str,
        *,
        action_classifier: Any,
        scope: str = "global",
    ) -> PendingAliasProposal | None:
        """Parse \"When I say 'my notes', open Notepad\" and validate conflicts/reserved/destructive guards."""
        m = _TEACH_RE.match(" ".join((utterance or "").strip().split()))
        if not m:
            return None
        phrase = self._norm(m.group(2))
        rhs = " ".join(m.group(3).split())
        norm_scope = self._norm(scope) or "global"

        if not phrase or phrase in RESERVED_PHRASES:
            return PendingAliasProposal(
                phrase=phrase,
                action_id="",
                target="",
                scope=norm_scope,
                question_text=f"Cannot bind reserved word '{phrase}'.",
                source="explicit_teach",
                rejected_reason="reserved_phrase",
            )

        rhs_act = action_classifier.classify(rhs)
        if rhs_act is None:
            return PendingAliasProposal(
                phrase=phrase,
                action_id="",
                target=rhs,
                scope=norm_scope,
                question_text=f"Could not understand target action '{rhs}'.",
                source="explicit_teach",
                rejected_reason="unrecognized_action",
            )

        if rhs_act.is_destructive or rhs_act.action_canon in DESTRUCTIVE_ACTIONS:
            return PendingAliasProposal(
                phrase=phrase,
                action_id=rhs_act.action_canon,
                target=rhs_act.target,
                scope=norm_scope,
                question_text=f"Cannot promote destructive action '{rhs_act.action_canon}' to an alias.",
                source="explicit_teach",
                rejected_reason="destructive_action",
            )

        # Check conflicts with existing built-in triggers or saved aliases
        conflict = ""
        built_in = action_classifier.classify(phrase)
        if built_in is not None and built_in.confidence >= 0.95 and built_in.action_canon not in {"clarify_unknown", "negated"}:
            conflict = f"built-in '{built_in.action_canon}'"
        elif (phrase, norm_scope) in self.aliases:
            old = self.aliases[(phrase, norm_scope)]
            conflict = f"saved '{old.action_id} {old.target}'.strip()"

        target_disp = rhs_act.target or rhs_act.action_canon
        q_text = f"When I say '{phrase}', {rhs_act.action_canon.replace('_', ' ')} {target_disp} ({norm_scope}). Remember this on this PC?"
        prop = PendingAliasProposal(
            phrase=phrase,
            action_id=rhs_act.action_canon,
            target=rhs_act.target,
            scope=norm_scope,
            question_text=q_text,
            source="explicit_teach",
            conflict_with=conflict,
        )
        with self._lock:
            self.pending_proposal = prop
        return prop

    def record_correction(
        self,
        spoken_phrase: str,
        *,
        action_id: str,
        target: str,
        scope: str = "global",
        is_destructive: bool = False,
        now: float | None = None,
    ) -> PendingAliasProposal | None:
        """Suggest saving a scoped alias ONLY after 3 independent matching non-destructive corrections."""
        del now
        phrase = self._norm(spoken_phrase)
        norm_scope = self._norm(scope) or "global"
        act = self._norm(action_id)
        tgt = " ".join((target or "").split())
        if not phrase or phrase in RESERVED_PHRASES or is_destructive or act in DESTRUCTIVE_ACTIONS:
            return None
        key = (phrase, act, tgt, norm_scope)
        with self._lock:
            count = self._correction_counts.get(key, 0) + 1
            self._correction_counts[key] = count
            if count < 3 or (phrase, norm_scope) in self.aliases:
                return None
            self.counters["correction_suggestions"] += 1
            prop = PendingAliasProposal(
                phrase=phrase,
                action_id=act,
                target=tgt,
                scope=norm_scope,
                question_text=f"Save '{phrase}' -> {tgt or act} ({norm_scope}) on this PC?",
                source="three_corrections",
            )
            self.pending_proposal = prop
            return prop

    def confirm_pending_proposal(self) -> ScopedAlias | None:
        """Persist `pending_proposal` ONLY after explicit user confirmation."""
        with self._lock:
            prop = self.pending_proposal
            self.pending_proposal = None
            if prop is None or prop.rejected_reason:
                return None
            if len(self.aliases) >= MAX_ALIASES:
                # Evict oldest entry cleanly
                oldest = sorted(self.aliases.items(), key=lambda kv: kv[1].approved_at)[0][0]
                self.aliases.pop(oldest, None)
            alias = ScopedAlias(
                phrase=prop.phrase,
                action_id=prop.action_id,
                target=prop.target,
                scope=prop.scope,
                is_destructive=False,
                approved_at=time.time(),
                use_count=0,
            )
            self.aliases[(alias.phrase, alias.scope)] = alias
            self.save()
            return alias

    def reject_pending_proposal(self) -> None:
        with self._lock:
            self.pending_proposal = None

    def lookup(self, spoken_phrase: str, *, foreground_app: str = "") -> ScopedAlias | None:
        """Resolve exact scoped alias matching foreground scope first, then 'global'."""
        norm = self._norm(spoken_phrase)
        fg_norm = self._norm(foreground_app)
        with self._lock:
            # Support both direct phrase ("my notes") and stripped leading verb ("open my notes")
            keys_to_try = [norm]
            for prefix in ("open ", "launch ", "start ", "switch to "):
                if norm.startswith(prefix) and len(norm) > len(prefix):
                    keys_to_try.append(norm[len(prefix) :].strip())
            for cand in keys_to_try:
                if fg_norm and (cand, fg_norm) in self.aliases:
                    hit = self.aliases[(cand, fg_norm)]
                    self.aliases[(cand, fg_norm)] = ScopedAlias(
                        phrase=hit.phrase,
                        action_id=hit.action_id,
                        target=hit.target,
                        scope=hit.scope,
                        is_destructive=hit.is_destructive,
                        approved_at=hit.approved_at,
                        use_count=hit.use_count + 1,
                    )
                    return hit
                if (cand, "global") in self.aliases:
                    hit = self.aliases[(cand, "global")]
                    self.aliases[(cand, "global")] = ScopedAlias(
                        phrase=hit.phrase,
                        action_id=hit.action_id,
                        target=hit.target,
                        scope=hit.scope,
                        is_destructive=hit.is_destructive,
                        approved_at=hit.approved_at,
                        use_count=hit.use_count + 1,
                    )
                    return hit
            return None

    def list_aliases(self, scope: str | None = None) -> list[ScopedAlias]:
        with self._lock:
            rows = list(self.aliases.values())
            if scope is not None:
                sc = self._norm(scope)
                rows = [r for r in rows if r.scope == sc]
            return sorted(rows, key=lambda r: (r.scope, r.phrase))

    def forget_alias(self, phrase: str, scope: str | None = None) -> bool:
        norm = self._norm(phrase)
        with self._lock:
            removed = False
            for k in list(self.aliases.keys()):
                if k[0] == norm and (scope is None or k[1] == self._norm(scope)):
                    self.aliases.pop(k, None)
                    removed = True
            if removed:
                self.save()
            return removed

    def reset_all(self) -> None:
        with self._lock:
            self.save()  # write .bak first so previous revision remains recoverable
            self.aliases.clear()
            self._correction_counts.clear()
            self.pending_proposal = None
            for k in self.counters:
                self.counters[k] = 0
            self.pointer_prefs = {"current_feel": "balanced", "previous_feel": "balanced"}
            self.save()

    def check_hardware_change(self, *, camera_id: str = "", hand: str = "", monitor_id: str = "") -> bool:
        """Detect hardware/scope change and prompt recalibration WITHOUT losing saved aliases."""
        with self._lock:
            prev = dict(self.device_scope)
            cur = {"camera": str(camera_id), "hand": str(hand), "monitor": str(monitor_id)}
            changed = any(prev.get(k) and cur.get(k) and prev[k] != cur[k] for k in ("camera", "hand", "monitor"))
            scope_updated = any(cur.get(k) and prev.get(k) != cur.get(k) for k in ("camera", "hand", "monitor"))
            for k, val in cur.items():
                if val:
                    self.device_scope[k] = val
            if self.path.exists() and (changed or scope_updated):
                self.save()
            return changed

    def bump_counter(self, name: str) -> None:
        with self._lock:
            if name in self.counters:
                self.counters[name] += 1
