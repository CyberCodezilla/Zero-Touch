"""Milestone 4 tests: bounded local personalization, alias guards, A/B feel trials, and catalog sweep."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pytest
import yaml

from handsfree.arbiter.engine import MultimodalArbiter
from handsfree.arbiter.state import OperatingMode
from handsfree.config import AppConfig
from handsfree.platform.app_indexer import AppEntry, WindowInfo
from handsfree.telemetry.metrics import TelemetryTracker
from handsfree.vision.filters import CursorRingBuffer
from handsfree.voice_os.action_catalog import ACTION_CATALOG, ActionClassifier
from handsfree.voice_os.personalization import LocalPersonalizationStore, PointerABTrialManager
from tests.conftest import FakeInputBackend


@dataclass
class _DemoScreen:
    title: str = "Desktop"
    hwnd: int = 1

    def get_foreground_title(self) -> str:
        return self.title

    def foreground_identity(self) -> tuple[int, str]:
        return (self.hwnd, self.title)

    def read_foreground_elements(self, force_refresh: bool = False) -> list:
        del force_refresh
        return []

    def invalidate_cache(self) -> None:
        pass


@dataclass
class _DemoIndexer:
    entries: list[AppEntry] = field(default_factory=list)
    launched: list[AppEntry] = field(default_factory=list)
    screen: _DemoScreen | None = None

    def top_app_names(self, limit: int = 20) -> list[str]:
        return [e.name for e in self.entries[:limit]]

    def find_app(self, query: str) -> AppEntry | None:
        q = query.lower().strip()
        return next((e for e in self.entries if q in e.name.lower() or q in e.aliases), None)

    def find_app_candidates(self, query: str, min_score: float = 0.62, margin: float = 0.12) -> list[AppEntry]:
        q = query.lower().strip()
        return [e for e in self.entries if q in e.name.lower() or q in e.aliases]

    def launch(self, entry: AppEntry) -> bool:
        self.launched.append(entry)
        if self.screen is not None:
            self.screen.title = entry.name
            self.screen.hwnd += 1
        return True

    def find_running_window(self, query: str) -> WindowInfo | None:
        del query
        return None

    def focus_window(self, win: WindowInfo) -> bool:
        del win
        return False


def test_explicit_teach_alias_confirmation_resolve_inspect_forget_reset(tmp_path: Path) -> None:
    store_path = tmp_path / "personalization.yaml"
    store = LocalPersonalizationStore(path=store_path)
    sr = _DemoScreen()
    idx = _DemoIndexer(entries=[AppEntry("Notepad", "notepad.exe", ("notepad",))], screen=sr)
    inj = FakeInputBackend()
    spoken: list[str] = []
    arb = MultimodalArbiter(
        AppConfig(tracking_mode="voice"),
        inj,
        CursorRingBuffer(),
        app_indexer=idx,
        screen_reader=sr,
        on_speak=lambda msg, _g: spoken.append(msg),
        personalization=store,
    )
    arb.set_mode(OperatingMode.POINT, "Listening")
    cls = ActionClassifier()

    # 1. Explicit teach asks confirmation first and does NOT persist until confirmed
    teach = cls.classify("When I say 'my notes', open Notepad")
    assert teach is not None and teach.kind == "personalize_teach"
    assert arb.handle_voice_intent(None, now=1.0, classified=teach) is True
    assert len(store.list_aliases()) == 0
    assert any("Remember this on this PC?" in s for s in spoken)

    # Confirming persists atomically and resolves "open my notes" to Notepad
    conf = cls.classify("confirm")
    assert arb.handle_voice_intent(None, now=1.5, classified=conf) is True
    aliases = store.list_aliases()
    assert len(aliases) == 1 and aliases[0].phrase == "my notes" and aliases[0].target.lower() == "notepad"

    # Resolve "Open my notes" -> opens Notepad once
    open_act = cls.classify("Open my notes")
    assert arb.handle_voice_intent(None, now=2.0, classified=open_act) is True
    assert len(idx.launched) == 1 and idx.launched[0].name == "Notepad"

    # Privacy check: raw unapproved utterance does not leak to persisted YAML
    raw_yaml = store_path.read_text(encoding="utf-8")
    assert "When I say" not in raw_yaml
    assert "schema_version: 1" in raw_yaml

    # Hardware change triggers recalibration prompt WITHOUT wiping saved aliases!
    assert store.check_hardware_change(camera_id="cam0", monitor_id="DISPLAY1") is False
    assert store.check_hardware_change(camera_id="cam1", monitor_id="DISPLAY1") is True
    assert len(store.list_aliases()) == 1

    # Forget one & Reset + restore previous revision
    assert store.forget_alias("my notes") is True
    assert len(store.list_aliases()) == 0
    assert store.restore_previous_revision() is True
    assert len(store.list_aliases()) == 1
    store.reset_all()
    assert len(store.list_aliases()) == 0


def test_reserved_destructive_three_corrections_and_corrupt_import_guards(tmp_path: Path) -> None:
    store = LocalPersonalizationStore(path=tmp_path / "p.yaml")
    cls = ActionClassifier()

    # Reserved pause/cancel words rejected cleanly
    p_res = store.propose_explicit_alias("When I say 'sleep', open Notepad", action_classifier=cls)
    assert p_res is not None and p_res.rejected_reason == "reserved_phrase"
    assert store.confirm_pending_proposal() is None

    # Destructive action never promoted to auto-executing alias
    p_dest = store.propose_explicit_alias("When I say 'bye', close window", action_classifier=cls)
    assert p_dest is not None and p_dest.rejected_reason == "destructive_action"
    assert store.confirm_pending_proposal() is None

    # Single or two accidental corrections DO NOT trigger or save anything; 3rd suggests confirmation
    assert store.record_correction("my pad", action_id="open_app", target="Notepad") is None
    assert store.record_correction("my pad", action_id="open_app", target="Notepad") is None
    assert len(store.list_aliases()) == 0
    prop = store.record_correction("my pad", action_id="open_app", target="Notepad")
    assert prop is not None and prop.source == "three_corrections"
    assert len(store.list_aliases()) == 0  # still requires explicit confirmation

    # Malformed or unsafe import rejected without corrupting live store
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("schema_version: 99\naliases: 'not-a-list'\n", encoding="utf-8")
    with pytest.raises(ValueError):
        store.import_yaml(bad_file)

    unsafe_file = tmp_path / "unsafe.yaml"
    unsafe_file.write_text(
        yaml.safe_dump({"schema_version": 1, "aliases": [{"phrase": "killall", "action_id": "close_window", "target": ""}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        store.import_yaml(unsafe_file)

    # Corrupt primary falls back cleanly to .bak
    store.propose_explicit_alias("When I say 'calc pad', open Calculator", action_classifier=cls)
    store.confirm_pending_proposal()
    store.save()  # creates .bak
    store.path.write_text("{corrupt: [", encoding="utf-8")
    reloaded = LocalPersonalizationStore(path=store.path)
    assert len(reloaded.list_aliases()) == 1 and reloaded.list_aliases()[0].phrase == "calc pad"


def test_pointer_ab_trials_and_adaptation_disable_guards() -> None:
    mgr = PointerABTrialManager(current_preset="balanced")

    # Disabled during desktop use, drag, fatigue, profile change, or ambiguity
    assert mgr.is_adaptation_allowed(in_sandbox=False) is False
    assert mgr.is_adaptation_allowed(in_sandbox=True, dragging=True) is False
    assert mgr.is_adaptation_allowed(in_sandbox=True, profile_changing=True) is False
    assert mgr.is_adaptation_allowed(in_sandbox=True, ambiguous_ownership=True) is False
    mgr.fatigue_reported = True
    assert mgr.is_adaptation_allowed(in_sandbox=True) is False
    mgr.fatigue_reported = False

    assert mgr.start_comparison("steadier", in_sandbox=True) is True
    for size in ("small", "large"):
        mgr.record_sample(preset="balanced", target_size=size, acquisition_ms=650.0, overshoot_px=12.0, hit=True, in_sandbox=True)
        mgr.record_sample(preset="steadier", target_size=size, acquisition_ms=590.0, overshoot_px=4.0, hit=True, in_sandbox=True)

    assert mgr.awaiting_keep_decision is True
    summary = mgr.summary()
    assert summary["steadier"]["avg_overshoot_px"] < summary["balanced"]["avg_overshoot_px"]

    assert mgr.keep_candidate() == "steadier"
    assert mgr.previous_preset == "balanced"
    assert mgr.restore_previous() == "balanced"
    assert mgr.reset_default() == "balanced"


def test_telemetry_aligned_events_and_full_action_catalog_sweep() -> None:
    tel = TelemetryTracker()
    ev = tel.record_event("dispatch", generation=2, utterance_id="u_9", latency_ms=42.5, outcome="executed")
    assert ev.ts_wall_ms >= ev.ts_mono_ms
    summ = tel.event_summary()
    assert summ["dispatch"]["count"] == 1.0

    # Sweep every catalog action trigger cleanly without crashes; verify destructive flags & empty targets
    cls = ActionClassifier()
    for spec in ACTION_CATALOG:
        assert spec.action_id
        for trig in spec.triggers:
            phrase = f"{trig} 1" if spec.target_domain == "number" else (f"{trig} test" if spec.requires_target else trig)
            act = cls.classify(phrase)
            assert act is not None, f"Failed classifying trigger {trig!r}"
            assert act.is_destructive == spec.is_destructive
            if spec.requires_target and spec.action_id != "pick_number":
                empty_act = cls.classify(trig)
                assert empty_act is None or not empty_act.target
