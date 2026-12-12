"""Stage 3: System & Active-Context Target Resolver for Voice OS.

Resolves what object, app, window, or active-tab UI element the user wants to
act upon by searching across installed system apps, running top-level windows,
and live UI Automation elements/tabs inside the currently opened application.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

from handsfree.platform.app_indexer import AppEntry, AppIndexerProtocol, WindowInfo
from handsfree.platform.screen_grounder import ElementGrounder, GroundingResult
from handsfree.platform.ui_automation import ScreenElementProviderProtocol, UIElement


@dataclass(frozen=True, slots=True)
class ResolvedTarget:
    """Resolved destination returned by Stage 3 target search."""

    kind: str  # "app" | "shortcut" | "window" | "ui_element" | "ambiguous_ui" | "none"
    name: str = ""
    app_entry: AppEntry | None = None
    shortcut_cmd: tuple[str, ...] = ()
    window_info: WindowInfo | None = None
    ui_element: UIElement | None = None
    candidates: tuple[UIElement, ...] = ()
    app_candidates: tuple[AppEntry, ...] = ()
    score: float = 0.0
    button: str = "left"
    count: int = 1
    search_notes: str = ""


class SystemTargetResolver:
    """Searches system apps, running windows, and active-window UIA controls/tabs."""

    def __init__(
        self,
        *,
        app_indexer: AppIndexerProtocol | None = None,
        screen_reader: ScreenElementProviderProtocol | None = None,
        element_grounder: ElementGrounder | None = None,
        app_shortcuts: Mapping[str, list[str]] | None = None,
    ) -> None:
        self.app_indexer = app_indexer
        self.screen_reader = screen_reader
        self.element_grounder = element_grounder or ElementGrounder()
        self.app_shortcuts = {
            k.lower().strip(): list(v) for k, v in (app_shortcuts or {}).items()
        }

    def read_active_elements(self, *, force_refresh: bool = True) -> list[UIElement]:
        if self.screen_reader is None:
            return []
        try:
            return self.screen_reader.read_foreground_elements(force_refresh=force_refresh)
        except Exception:
            return []

    def resolve_open(
        self,
        query: str,
        *,
        target_hint: str = "auto",
        prefetched_elements: list[UIElement] | None = None,
    ) -> ResolvedTarget:
        """Resolve 'open <target>' across system apps, shortcuts, and active UI items/tabs."""
        clean_q = " ".join((query or "").split())
        if not clean_q:
            return ResolvedTarget(kind="none", search_notes="Empty target")

        # If the user explicitly asked for a tab or on-screen item ("open settings tab"),
        # check the active opened application's UI tree first.
        if target_hint in {"tab", "ui_element"}:
            ui_res = self._match_screen_target(
                clean_q,
                prefer_tabs=(target_hint == "tab"),
                prefetched=prefetched_elements,
            )
            if ui_res.kind != "none":
                return ui_res

        # Search indexed system applications & Start Menu entries
        if self.app_indexer is not None:
            cand_fn = getattr(self.app_indexer, "find_app_candidates", None)
            if callable(cand_fn):
                app_cands = list(cand_fn(clean_q))
                if len(app_cands) >= 2:
                    return ResolvedTarget(
                        kind="ambiguous_app",
                        name=clean_q,
                        app_candidates=tuple(app_cands[:4]),
                        score=0.90,
                        search_notes=f"Multiple apps match '{clean_q}'",
                    )
                if len(app_cands) == 1:
                    entry = app_cands[0]
                    return ResolvedTarget(
                        kind="app",
                        name=entry.name,
                        app_entry=entry,
                        score=1.0,
                        search_notes="Matched installed system application",
                    )
            entry = self.app_indexer.find_app(clean_q)
            if entry is not None:
                return ResolvedTarget(
                    kind="app",
                    name=entry.name,
                    app_entry=entry,
                    score=1.0,
                    search_notes="Matched installed system application",
                )

        # Fallback to explicit YAML app shortcuts
        shortcut = self.app_shortcuts.get(clean_q.lower())
        if shortcut:
            return ResolvedTarget(
                kind="shortcut",
                name=clean_q,
                shortcut_cmd=tuple(shortcut),
                score=0.98,
                search_notes="Matched profile app shortcut",
            )

        # Cross-domain smart fallback: e.g. "open downloads" in Explorer or "open inbox" in Gmail
        ui_fallback = self._match_screen_target(
            clean_q,
            prefer_tabs=False,
            prefetched=prefetched_elements,
        )
        if ui_fallback.kind != "none":
            return ResolvedTarget(
                kind=ui_fallback.kind,
                name=ui_fallback.name,
                ui_element=ui_fallback.ui_element,
                candidates=ui_fallback.candidates,
                score=ui_fallback.score,
                button=ui_fallback.button,
                count=ui_fallback.count,
                search_notes="Not a system app; matched active screen element",
            )

        return ResolvedTarget(
            kind="none",
            name=clean_q,
            search_notes=f'"{clean_q}" not found in installed apps or active screen',
        )

    def resolve_switch(
        self,
        query: str,
        *,
        target_hint: str = "auto",
        prefetched_elements: list[UIElement] | None = None,
    ) -> ResolvedTarget:
        """Resolve 'switch to <target>' across running windows and active-app TabItems."""
        clean_q = " ".join((query or "").split())
        if not clean_q:
            return ResolvedTarget(kind="none", search_notes="Empty window/tab query")

        # Explicit tab hint: match TabItem controls in the currently opened window first
        if target_hint == "tab":
            tab_hit = self._match_screen_target(
                clean_q,
                prefer_tabs=True,
                prefetched=prefetched_elements,
            )
            if tab_hit.kind != "none":
                return tab_hit

        # Search open top-level desktop windows
        if self.app_indexer is not None:
            win = self.app_indexer.find_running_window(clean_q)
            if win is not None:
                return ResolvedTarget(
                    kind="window",
                    name=win.title,
                    window_info=win,
                    score=0.95,
                    search_notes="Matched running desktop window",
                )

        # Fallback: background tab inside the currently active browser/editor window
        tab_hit = self._match_screen_target(
            clean_q,
            prefer_tabs=True,
            prefetched=prefetched_elements,
        )
        if tab_hit.kind != "none":
            return ResolvedTarget(
                kind=tab_hit.kind,
                name=tab_hit.name,
                ui_element=tab_hit.ui_element,
                candidates=tab_hit.candidates,
                score=tab_hit.score,
                search_notes="Matched tab/item inside active window",
            )

        return ResolvedTarget(
            kind="none",
            name=clean_q,
            search_notes=f'Window or tab "{clean_q}" not found',
        )

    def resolve_screen_element(
        self,
        query: str,
        *,
        button: str = "left",
        count: int = 1,
        prefetched_elements: list[UIElement] | None = None,
    ) -> ResolvedTarget:
        """Resolve a click/select/double-click target on the currently focused window."""
        return self._match_screen_target(
            query,
            button=button,
            count=count,
            prefer_tabs=False,
            prefetched=prefetched_elements,
        )

    def _match_screen_target(
        self,
        query: str,
        *,
        button: str = "left",
        count: int = 1,
        prefer_tabs: bool = False,
        prefetched: Iterable[UIElement] | None = None,
    ) -> ResolvedTarget:
        elements = list(prefetched) if prefetched is not None else self.read_active_elements(force_refresh=True)
        if not elements:
            return ResolvedTarget(kind="none", name=query, search_notes="No readable UIA elements")

        if prefer_tabs:
            tab_elems = [el for el in elements if el.control_type in {"TabItem", "TreeItem", "ListItem"}]
            if tab_elems:
                tab_res = self.element_grounder.ground(query, tab_elems)
                if tab_res.status != "not_found":
                    return self._from_grounding(query, tab_res, button=button, count=count, note="Matched tab item")

        ground = self.element_grounder.ground(query, elements)
        return self._from_grounding(query, ground, button=button, count=count, note="Matched foreground UI element")

    def resolve_search_box(
        self,
        *,
        prefetched_elements: Iterable[UIElement] | None = None,
    ) -> ResolvedTarget:
        """Locate an explicit search box or address/search field in the foreground window."""
        elements = list(prefetched_elements) if prefetched_elements is not None else self.read_active_elements(force_refresh=True)
        if not elements:
            return ResolvedTarget(kind="none", name="search", search_notes="No readable UIA elements for search box")

        input_roles = {"Edit", "ComboBox"}
        cands: list[tuple[float, UIElement]] = []
        for el in elements:
            if not el.enabled or el.offscreen or el.is_password:
                continue
            if el.control_type not in input_roles:
                continue
            low = el.name.lower()
            if "chat" in low or "message" in low or "reply" in low:
                continue
            score = 0.0
            if any(k in low for k in ("search", "query", "find", "filter")):
                score = 0.96
            elif "address" in low:
                score = 0.88
            elif el.has_focus:
                score = 0.72
            elif low in {"edit field", "combobox field"}:
                score = 0.62
            if score > 0.0:
                cands.append((score, el))

        if not cands:
            return ResolvedTarget(kind="none", name="search bar", search_notes="No search field found on active window")
        cands.sort(key=lambda pair: (-pair[0], pair[1].rect[1], pair[1].rect[0]))
        if len(cands) >= 2 and (cands[0][0] - cands[1][0]) < 0.05:
            tied = tuple(el for _, el in cands[:4])
            return ResolvedTarget(kind="ambiguous_ui", name="search bar", candidates=tied, score=cands[0][0], search_notes="Multiple search fields matched")
        return ResolvedTarget(kind="ui_element", name=cands[0][1].name, ui_element=cands[0][1], score=cands[0][0], search_notes="Matched search field")

    def resolve_chat_composer(
        self,
        destination: str = "chat box",
        *,
        prefetched_elements: Iterable[UIElement] | None = None,
    ) -> ResolvedTarget:
        """Locate a non-password chat/message composer input cleanly separated from search bars."""
        elements = list(prefetched_elements) if prefetched_elements is not None else self.read_active_elements(force_refresh=True)
        if not elements:
            return ResolvedTarget(kind="none", name=destination, search_notes="No readable UIA elements for chat composer")

        input_roles = {"Edit", "Document"}
        cands: list[tuple[float, UIElement]] = []
        dest_low = (destination or "chat box").lower()
        for el in elements:
            if not el.enabled or el.offscreen or el.is_password:
                continue
            if el.control_type not in input_roles:
                continue
            low = el.name.lower()
            if "search" in low or "address" in low:
                continue
            score = 0.0
            if any(k in low for k in ("chat", "message", "composer", "reply", "type a message")):
                score = 0.96
            elif dest_low in low:
                score = 0.92
            elif el.has_focus:
                score = 0.78
            elif low in {"edit field", "document field"}:
                score = 0.65
            if score > 0.0:
                cands.append((score, el))

        if not cands:
            return ResolvedTarget(kind="none", name=destination, search_notes=f'No composer field matching "{destination}" found')
        cands.sort(key=lambda pair: (-pair[0], pair[1].rect[1], pair[1].rect[0]))
        if len(cands) >= 2 and (cands[0][0] - cands[1][0]) < 0.05:
            tied = tuple(el for _, el in cands[:4])
            return ResolvedTarget(kind="ambiguous_ui", name=destination, candidates=tied, score=cands[0][0], search_notes="Multiple chat fields matched")
        return ResolvedTarget(kind="ui_element", name=cands[0][1].name, ui_element=cands[0][1], score=cands[0][0], search_notes="Matched chat composer")

    def resolve_focus_field(
        self,
        role_query: str,
        *,
        prefetched_elements: Iterable[UIElement] | None = None,
    ) -> ResolvedTarget:
        low = (role_query or "").lower()
        if "search" in low:
            return self.resolve_search_box(prefetched_elements=prefetched_elements)
        return self.resolve_chat_composer(role_query or "chat box", prefetched_elements=prefetched_elements)

    @staticmethod
    def _from_grounding(
        query: str,
        ground: GroundingResult,
        *,
        button: str,
        count: int,
        note: str,
    ) -> ResolvedTarget:
        if ground.status == "matched" and ground.selected is not None:
            return ResolvedTarget(
                kind="ui_element",
                name=ground.selected.name,
                ui_element=ground.selected,
                score=ground.best_score,
                button=button,
                count=count,
                search_notes=note,
            )
        if ground.status == "ambiguous" and ground.candidates:
            return ResolvedTarget(
                kind="ambiguous_ui",
                name=query,
                candidates=tuple(c.element for c in ground.candidates),
                score=ground.best_score,
                button=button,
                count=count,
                search_notes=f"Ambiguous ({len(ground.candidates)} matches)",
            )
        return ResolvedTarget(kind="none", name=query, search_notes="No screen match")
