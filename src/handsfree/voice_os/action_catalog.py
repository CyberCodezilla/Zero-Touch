"""Versioned Action Catalog v2.0 and Natural Grammar Parser (Voice OS Stage 2).

Defines every supported (and explicitly adapter_specific/blocked/planned) action with
typed slots, permitted modes, risk level, required evidence, postconditions, confusing
neighbors, and word-order-invariant slot + literal payload extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any, Iterable

CATALOG_SCHEMA_VERSION = "2.0"

_NUMBER_WORDS: dict[str, int] = {
    "one": 1,
    "two": 2,
    "to": 2,
    "too": 2,
    "three": 3,
    "four": 4,
    "for": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
}

_FILLER_PREFIXES: tuple[str, ...] = (
    "please ",
    "could you ",
    "can you ",
    "would you ",
    "hey ",
    "okay ",
    "ok ",
    "just ",
    "i want to ",
    "help me ",
)

_FILLER_SUFFIXES: tuple[str, ...] = (
    " right now",
    " please",
    " for me",
    " now",
    " currently",
)

_DISFLUENCY_RE = re.compile(r"\b(?:uh+|um+|er+|ah+|hmm+)\b", re.IGNORECASE)

_DOMAIN_HINT_SUFFIXES: tuple[tuple[str, str], ...] = (
    (" on the screen", "ui_element"),
    (" on screen", "ui_element"),
    (" application", "app"),
    (" program", "app"),
    (" software", "app"),
    (" window", "window"),
    (" button", "ui_element"),
    (" option", "ui_element"),
    (" link", "ui_element"),
    (" icon", "ui_element"),
    (" menu", "ui_element"),
    (" item", "ui_element"),
    (" tab", "tab"),
    (" app", "app"),
)


@dataclass(frozen=True, slots=True)
class ActionDefinition:
    """Declarative reviewed specification for one Voice OS action."""

    action_id: str
    kind: str  # Intent family: confirmation, hold_control, clarify_meta, mode, overlay, pick_number, tab_window, nav_edit, open_app, switch_app, select_element, focus_field, search, chat, draft_edit
    category: str
    triggers: tuple[str, ...]
    description: str
    requires_target: bool = False
    target_domain: str = "none"  # none | app | window_or_tab | ui_element | number | text
    is_destructive: bool = False
    hotkey: tuple[str, ...] = ()
    key: str = ""
    default_count: int = 1
    family: str = ""
    status: str = "supported"  # "supported" | "adapter_specific" | "blocked" | "planned"
    risk: str = "low"  # "low" | "medium" | "destructive"
    permitted_modes: tuple[str, ...] = ("POINT", "SCROLL")
    required_slots: tuple[str, ...] = ()
    required_evidence: str = "none"
    postcondition: str = ""
    examples: tuple[str, ...] = ()
    confusing_neighbors: tuple[str, ...] = ()
    negative_cases: tuple[str, ...] = ()


ACTION_CATALOG: tuple[ActionDefinition, ...] = (
    # --- Session, Confirmation & Immediate Hold Interruption ---
    ActionDefinition(
        "confirm", "confirmation", "safety", ("confirm", "yes", "yes confirm", "proceed"),
        "Confirm an active bound destructive action or alias save",
        family="Session", risk="low", permitted_modes=("POINT", "SCROLL"),
        required_evidence="active_bound_confirmation",
        postcondition="bound action executes once and approval is consumed",
        confusing_neighbors=("cancel",), negative_cases=("bare 'yes' with no pending prompt or stale target",),
    ),
    ActionDefinition(
        "cancel", "confirmation", "safety", ("cancel", "no", "abort", "never mind"),
        "Cancel active pending clarification, confirmation, or badges",
        family="Session", risk="low", permitted_modes=("POINT", "SCROLL", "HELD"),
        postcondition="pending dialogue cleared; zero side effects",
    ),
    ActionDefinition(
        "wait_hold", "hold_control", "safety", ("wait", "wait wait", "wait wait wait", "hold on", "hold everything", "stop right there"),
        "Immediately hold pending actions, silence TTS, close dispatch gate, and preserve draft",
        family="Session", risk="low", permitted_modes=("POINT", "SCROLL", "DRAG", "DICTATION", "HELD"),
        postcondition="mode enters HELD, generation increments, speech stops, owned inputs released",
        examples=("wait wait wait", "hold on"), confusing_neighbors=("type the word wait", "sleep"),
    ),
    ActionDefinition(
        "resume_hold", "hold_control", "safety", ("i'm ready", "im ready", "i am ready", "continue", "carry on", "go ahead"),
        "Leave HELD state, revalidate target focus, and restate preserved draft",
        family="Session", risk="low", permitted_modes=("HELD",),
        required_evidence="active_HELD_session",
        postcondition="returns to POINT cleanly without auto-submitting pending actions",
        negative_cases=("'continue' outside HELD is ignored/not executed as confirm",),
    ),
    ActionDefinition(
        "cancel_all", "hold_control", "safety", ("cancel the whole thing", "clear draft", "discard draft", "scrap that"),
        "Cancel pending task and discard any preserved draft",
        family="Session", risk="low", permitted_modes=("POINT", "SCROLL", "HELD"),
        postcondition="pending draft and approvals cleared cleanly",
    ),
    ActionDefinition(
        "repeat_question", "clarify_meta", "disambiguation", ("repeat question", "repeat prompt", "say that again", "show choices"),
        "Repeat the active clarification question or confirmation prompt",
        family="Session", risk="low", permitted_modes=("POINT", "SCROLL", "HELD"),
        required_evidence="active_clarification_or_confirmation",
    ),
    ActionDefinition(
        "help_actions", "clarify_meta", "disambiguation", ("help", "what can i say", "list commands"),
        "Summarize currently supported desktop voice commands",
        family="Session", risk="low", permitted_modes=("POINT", "SCROLL", "HELD", "PAUSED"),
    ),

    # --- Modes & Power States ---
    ActionDefinition("voice_mode", "mode", "mode_control", ("voice mode", "voice control", "voice desktop"), "Switch to camera-off Voice OS mode", family="Session"),
    ActionDefinition("hand_mode", "mode", "mode_control", ("hand mode", "hand control"), "Switch to Hand Gesture mode", family="Session"),
    ActionDefinition("face_mode", "mode", "mode_control", ("face mode", "head control"), "Switch to Head + Face mode", family="Session"),
    ActionDefinition("dictation_start", "mode", "mode_control", ("dictate", "start dictation"), "Enter free-form dictation mode on verified non-sensitive editable target", family="Editing", required_evidence="editable_non_sensitive_focus"),
    ActionDefinition("dictation_stop", "mode", "mode_control", ("stop dictation", "exit dictation"), "Exit dictation mode back to commands", family="Editing", permitted_modes=("DICTATION",)),
    ActionDefinition("verbatim_mode", "mode", "mode_control", ("verbatim mode", "literal mode"), "Toggle verbatim literal dictation hint", family="Editing"),
    ActionDefinition("scroll_toggle", "mode", "mode_control", ("scroll mode",), "Toggle head scroll mode", family="Navigation"),
    ActionDefinition("scroll_exit", "mode", "mode_control", ("stop scrolling",), "Exit scroll mode", family="Navigation", permitted_modes=("SCROLL",)),
    ActionDefinition("drag_start", "mode", "mode_control", ("drag",), "Hold left mouse button for drag", family="Pointer", risk="medium"),
    ActionDefinition("drag_end", "mode", "mode_control", ("drop",), "Release held drag button", family="Pointer", permitted_modes=("DRAG", "POINT")),
    ActionDefinition("recenter", "mode", "mode_control", ("recenter", "center mouse"), "Recenter cursor on screen", family="Pointer"),
    ActionDefinition("sleep", "mode", "mode_control", ("sleep", "go to sleep", "pause tracking", "listen pause"), "Pause desktop tracking and input", family="Session", permitted_modes=("POINT", "SCROLL", "DRAG", "DICTATION", "HELD")),
    ActionDefinition("wake", "mode", "mode_control", ("wake", "wake up", "resume tracking"), "Resume desktop tracking", family="Session", permitted_modes=("PAUSED", "HELD")),

    # --- Number Disambiguation ---
    ActionDefinition("show_numbers", "overlay", "disambiguation", ("show numbers", "numbers", "number screen", "show badges", "show options"), "Overlay [1..N] numbers on active window interactive controls", family="Navigation", required_evidence="uia_interactive_elements"),
    ActionDefinition("hide_numbers", "overlay", "disambiguation", ("hide numbers", "clear numbers", "close numbers", "hide badges"), "Hide numbered screen badges", family="Navigation"),
    ActionDefinition("pick_number", "pick_number", "disambiguation", ("pick", "choose", "number", "option"), "Select numbered overlay badge bound to current context revision", requires_target=True, target_domain="number", family="Visible UI", required_slots=("index",), required_evidence="active_number_selection_matching_context"),

    # --- Apps & Window/UI Grounding ---
    ActionDefinition("open_app", "open_app", "app_lifecycle", ("open up", "open", "launch", "start", "run", "fire up", "pull up"), "Search allowlisted apps (or active UI items) and launch target", requires_target=True, target_domain="app", family="Apps", required_slots=("target",), required_evidence="allowlisted_app_or_ui_item", postcondition="process launched or window focused"),
    ActionDefinition("list_apps", "tab_window", "app_lifecycle", ("list running apps", "what windows are open", "list apps"), "Show open top-level window titles", family="Apps"),
    ActionDefinition("switch_app", "switch_app", "window_or_tab", ("switch to", "focus on", "focus", "go back to", "go to", "hop to", "bring up"), "Switch to an open window or tab in the active app", requires_target=True, target_domain="window_or_tab", family="Windows", required_slots=("target",), required_evidence="running_window_or_tab_match"),
    ActionDefinition("focus_field", "focus_field", "screen_element", ("focus search", "focus chat box", "focus composer"), "Locate and focus the named input role (search bar or chat composer) without typing", family="Visible UI", required_evidence="uia_editable_control"),
    ActionDefinition("select_double", "select_element", "screen_element", ("double click", "double tap", "open item"), "Double-click a labeled UI element on the active window", requires_target=True, target_domain="ui_element", family="Visible UI", risk="medium", required_slots=("target",), required_evidence="uia_element_match"),
    ActionDefinition("select_right", "select_element", "screen_element", ("right click", "context menu on", "context menu"), "Right-click a labeled UI element on the active window", requires_target=True, target_domain="ui_element", family="Visible UI", required_slots=("target",), required_evidence="uia_element_match"),
    ActionDefinition("select_left", "select_element", "screen_element", ("select", "click on", "click", "press", "tap", "choose", "hit", "check", "toggle", "activate"), "Click a labeled UI element on the active window", requires_target=True, target_domain="ui_element", family="Visible UI", required_slots=("target",), required_evidence="uia_element_match"),

    # --- Tab & Browser Management ---
    ActionDefinition("close_tab", "tab_window", "tab_control", ("close this tab", "close the tab", "close current tab", "close tab", "shut this tab", "shut tab"), "Close current active tab (Ctrl+W)", hotkey=("ctrl", "w"), family="Browser", risk="medium", postcondition="foreground tab count or title changes"),
    ActionDefinition("new_tab", "tab_window", "tab_control", ("new tab", "open new tab", "open a new tab"), "Open a new tab in active app (Ctrl+T)", hotkey=("ctrl", "t"), family="Browser"),
    ActionDefinition("reopen_tab", "tab_window", "tab_control", ("reopen tab", "reopen closed tab", "restore tab", "undo close tab"), "Reopen last closed tab (Ctrl+Shift+T)", hotkey=("ctrl", "shift", "t"), family="Browser"),
    ActionDefinition("next_tab", "tab_window", "tab_control", ("next tab", "switch tab right"), "Switch to next tab (Ctrl+Tab)", hotkey=("ctrl", "tab"), family="Browser"),
    ActionDefinition("prev_tab", "tab_window", "tab_control", ("previous tab", "prev tab", "last tab"), "Switch to previous tab (Ctrl+Shift+Tab)", hotkey=("ctrl", "shift", "tab"), family="Browser"),

    # --- Window Management ---
    ActionDefinition("close_window", "tab_window", "window_control", ("close window", "close this window", "close current window", "close this app", "quit window"), "Close foreground window (Alt+F4, confirms first; stops at unsaved-changes modal)", is_destructive=True, hotkey=("alt", "f4"), family="Windows", risk="destructive", required_evidence="bound_confirmation"),
    ActionDefinition("minimize", "tab_window", "window_control", ("minimize", "minimize it", "minimize window", "minimize this window", "minimize this"), "Minimize active window (Win+Down)", hotkey=("win", "down"), family="Windows"),
    ActionDefinition("maximize", "tab_window", "window_control", ("maximize", "maximize it", "maximize window", "maximize this window"), "Maximize active window (Win+Up)", hotkey=("win", "up"), family="Windows"),
    ActionDefinition("restore", "tab_window", "window_control", ("restore", "restore it", "restore window", "unmaximize"), "Restore maximized window (Win+Down)", hotkey=("win", "down"), family="Windows"),
    ActionDefinition("snap_left", "tab_window", "window_control", ("snap left", "move window left", "dock left"), "Snap window to left half (Win+Left)", hotkey=("win", "left"), family="Windows"),
    ActionDefinition("snap_right", "tab_window", "window_control", ("snap right", "move window right", "dock right"), "Snap window to right half (Win+Right)", hotkey=("win", "right"), family="Windows"),
    ActionDefinition("show_desktop", "tab_window", "window_control", ("show desktop", "go to desktop", "minimize all"), "Toggle Windows Desktop (Win+D)", hotkey=("win", "d"), family="Windows"),
    ActionDefinition("switch_window", "tab_window", "window_control", ("switch window", "next window", "alt tab"), "Switch to previous foreground window (Alt+Tab)", hotkey=("alt", "tab"), family="Windows"),

    # --- Navigation, Pointer, Search, Chat & Editing ---
    ActionDefinition("scroll_down", "nav_edit", "navigation_edit", ("scroll down",), "Scroll down", family="Navigation"),
    ActionDefinition("scroll_down_twice", "nav_edit", "navigation_edit", ("scroll down twice",), "Scroll down 2x", default_count=2, family="Navigation"),
    ActionDefinition("scroll_down_lot", "nav_edit", "navigation_edit", ("scroll down a lot",), "Scroll down 3x", default_count=3, family="Navigation"),
    ActionDefinition("scroll_up", "nav_edit", "navigation_edit", ("scroll up",), "Scroll up", family="Navigation"),
    ActionDefinition("scroll_up_twice", "nav_edit", "navigation_edit", ("scroll up twice",), "Scroll up 2x", default_count=2, family="Navigation"),
    ActionDefinition("scroll_up_lot", "nav_edit", "navigation_edit", ("scroll up a lot",), "Scroll up 3x", default_count=3, family="Navigation"),
    ActionDefinition("scroll_left", "nav_edit", "navigation_edit", ("scroll left",), "Scroll horizontally left", family="Navigation"),
    ActionDefinition("scroll_right", "nav_edit", "navigation_edit", ("scroll right",), "Scroll horizontally right", family="Navigation"),
    ActionDefinition("page_down", "nav_edit", "navigation_edit", ("page down",), "Page Down", key="pagedown", family="Navigation"),
    ActionDefinition("page_up", "nav_edit", "navigation_edit", ("page up",), "Page Up", key="pageup", family="Navigation"),
    ActionDefinition("top_of_page", "nav_edit", "navigation_edit", ("top of page", "go to top", "scroll to top"), "Jump to top of page (Ctrl+Home)", hotkey=("ctrl", "home"), family="Navigation"),
    ActionDefinition("bottom_of_page", "nav_edit", "navigation_edit", ("bottom of page", "go to bottom", "scroll to bottom"), "Jump to bottom of page (Ctrl+End)", hotkey=("ctrl", "end"), family="Navigation"),
    ActionDefinition("go_back", "nav_edit", "navigation_edit", ("go back", "navigate back"), "Navigate Back (Alt+Left)", hotkey=("alt", "left"), family="Browser"),
    ActionDefinition("go_forward", "nav_edit", "navigation_edit", ("go forward",), "Navigate Forward (Alt+Right)", hotkey=("alt", "right"), family="Browser"),
    ActionDefinition("refresh", "nav_edit", "navigation_edit", ("refresh", "refresh page", "reload", "reload page"), "Reload active view (F5)", key="f5", family="Browser"),
    ActionDefinition("zoom_in", "nav_edit", "navigation_edit", ("zoom in",), "Zoom in (Ctrl+=)", hotkey=("ctrl", "="), family="Media/accessibility"),
    ActionDefinition("zoom_out", "nav_edit", "navigation_edit", ("zoom out",), "Zoom out (Ctrl+-)", hotkey=("ctrl", "-"), family="Media/accessibility"),
    ActionDefinition("zoom_reset", "nav_edit", "navigation_edit", ("reset zoom",), "Reset zoom (Ctrl+0)", hotkey=("ctrl", "0"), family="Media/accessibility"),
    ActionDefinition("copy", "nav_edit", "navigation_edit", ("copy", "copy that"), "Copy selection (Ctrl+C)", hotkey=("ctrl", "c"), family="Editing"),
    ActionDefinition("paste", "nav_edit", "navigation_edit", ("paste", "paste here"), "Paste clipboard into non-sensitive focused field (Ctrl+V)", hotkey=("ctrl", "v"), family="Editing", risk="medium", required_evidence="non_sensitive_surface"),
    ActionDefinition("cut", "nav_edit", "navigation_edit", ("cut",), "Cut selection (Ctrl+X)", hotkey=("ctrl", "x"), family="Editing", risk="medium"),
    ActionDefinition("undo", "nav_edit", "navigation_edit", ("undo",), "Undo last verified local operation in same window (Ctrl+Z)", hotkey=("ctrl", "z"), family="Editing"),
    ActionDefinition("redo", "nav_edit", "navigation_edit", ("redo",), "Redo edit (Ctrl+Y)", hotkey=("ctrl", "y"), family="Editing"),
    ActionDefinition("save", "nav_edit", "navigation_edit", ("save", "save file"), "Save active document (Ctrl+S)", hotkey=("ctrl", "s"), family="Documents", risk="medium"),
    ActionDefinition("save_as", "nav_edit", "navigation_edit", ("save as", "save file as"), "Save active document as (Ctrl+Shift+S)", hotkey=("ctrl", "shift", "s"), family="Documents", risk="medium"),
    ActionDefinition("close_ambiguous", "clarify_close", "safety", ("close it", "close that", "shut it", "shut that"), "Disambiguate closing tab vs window", is_destructive=True, family="Windows", risk="destructive"),
    ActionDefinition("click_deictic", "select_deictic", "screen_element", ("click that", "click this", "press that", "press this", "select that"), "Click current fresh pointed element", family="Pointer"),
    ActionDefinition("send_action", "send_action", "app_lifecycle", ("send this", "send it", "send", "send message", "send email"), "Send drafted content (requires grounded recipient, draft, and separate confirmation)", family="Chat", risk="destructive", required_evidence="recipient_draft_and_confirmation"),
    ActionDefinition("select_all", "nav_edit", "navigation_edit", ("select all",), "Select all content (Ctrl+A)", hotkey=("ctrl", "a"), family="Editing"),
    ActionDefinition("address_bar", "nav_edit", "navigation_edit", ("address bar",), "Focus address/URL bar (Ctrl+L)", hotkey=("ctrl", "l"), family="Browser"),
    ActionDefinition("press_enter", "nav_edit", "navigation_edit", ("enter", "press enter"), "Press Enter key on non-sensitive editable surface", key="enter", family="Editing", risk="medium", required_evidence="non_sensitive_surface"),
    ActionDefinition("press_escape", "nav_edit", "navigation_edit", ("escape", "press escape"), "Press Escape key", key="esc", family="Editing"),
    ActionDefinition("press_backspace", "nav_edit", "navigation_edit", ("backspace", "back space", "erase"), "Press Backspace key", key="backspace", family="Editing"),
    ActionDefinition("press_delete", "nav_edit", "navigation_edit", ("delete",), "Press Delete key (confirms first)", is_destructive=True, key="delete", family="Editing", risk="destructive", required_evidence="bound_confirmation"),
    ActionDefinition("raw_left_click", "nav_edit", "navigation_edit", ("click", "left click"), "Left-click at current cursor", family="Pointer"),
    ActionDefinition("raw_right_click", "nav_edit", "navigation_edit", ("right click",), "Right-click at current cursor", family="Pointer"),
    ActionDefinition("raw_double_click", "nav_edit", "navigation_edit", ("double click",), "Double-click at current cursor", family="Pointer", risk="medium"),

    # --- Search Family (Find on page vs Fill search bar vs Submit search) ---
    ActionDefinition("find_text", "nav_edit", "search", ("find on page", "find"), "Find literal query inside active document/page (Ctrl+F, never submits search)", requires_target=True, target_domain="text", family="Search", postcondition="find bar opened with query"),
    ActionDefinition("find_next", "nav_edit", "search", ("find next", "next match"), "Advance to next find match (Enter inside find / F3)", key="f3", family="Search"),
    ActionDefinition("search_set_query", "search", "search", ("set search query", "fill search bar"), "Focus search field and insert query text without submitting", requires_target=True, target_domain="text", family="Search", status="adapter_specific", required_evidence="search_box_or_focus", postcondition="search box holds exact literal text"),
    ActionDefinition("search_submit", "search", "search", ("search web for", "search for", "search"), "Focus search field, enter query, and submit search once", requires_target=True, target_domain="text", family="Search", status="adapter_specific", required_evidence="search_box_or_address_focus", postcondition="search submitted and page/view updates"),
    ActionDefinition("clear_search", "search", "search", ("clear search",), "Clear active search input cleanly", family="Search", status="adapter_specific"),

    # --- Chat Family (Drafting separated from Send authority) ---
    ActionDefinition("chat_draft", "chat", "chat", ("draft message", "draft a message"), "Focus composer/chat box and insert literal draft without sending", requires_target=True, target_domain="text", family="Chat", status="adapter_specific", required_evidence="message_composer_focus", postcondition="draft recorded and typed cleanly with submit=False"),
    ActionDefinition("edit_draft", "draft_edit", "chat", ("actually type", "actually write", "instead type", "change draft to", "replace draft with"), "Replace or update preserved draft content while remaining safe/held", requires_target=True, target_domain="text", family="Chat", permitted_modes=("POINT", "HELD")),

    # --- Direct Literal Typing ---
    ActionDefinition("type_text", "nav_edit", "editing", ("type", "write", "enter text"), "Type exact literal text into verified non-sensitive focused field (never hits Enter)", requires_target=True, target_domain="text", family="Editing", required_evidence="non_sensitive_editable_focus", postcondition="literal text typed; submit=False"),
)

# Documented non-enabled capabilities across Section B families (never runnable from speech until implemented/approved)
UNSUPPORTED_CATALOG_ENTRIES: tuple[ActionDefinition, ...] = (
    ActionDefinition("close_app", "apps", "app_lifecycle", (), "Close specific application instance", family="Apps", status="planned", risk="destructive"),
    ActionDefinition("move_monitor", "windows", "window_control", (), "Move window across displays", family="Windows", status="planned"),
    ActionDefinition("doc_rename", "documents", "documents", (), "Rename document on disk", family="Documents", status="planned", risk="medium"),
    ActionDefinition("file_move", "files", "files", (), "Copy or move file within approved folder", family="Files", status="planned", risk="medium"),
    ActionDefinition("file_recycle", "files", "files", (), "Move item to Recycle Bin", family="Files", status="planned", risk="destructive"),
    ActionDefinition("media_volume", "media", "media", (), "Adjust system/app audio volume", family="Media/accessibility", status="planned"),
    ActionDefinition("shell_exec", "security_blocked", "blocked", (), "Execute arbitrary shell/terminal script", family="Security", status="blocked", risk="destructive"),
    ActionDefinition("credential_access", "security_blocked", "blocked", (), "Access passwords or credentials", family="Security", status="blocked", risk="destructive"),
    ActionDefinition("financial_payment", "security_blocked", "blocked", (), "Authorize payments or purchases", family="Security", status="blocked", risk="destructive"),
)

ACTION_BY_ID: dict[str, ActionDefinition] = {spec.action_id: spec for spec in ACTION_CATALOG}
ALL_DEFINED_ACTIONS_BY_ID: dict[str, ActionDefinition] = {
    spec.action_id: spec for spec in (*ACTION_CATALOG, *UNSUPPORTED_CATALOG_ENTRIES)
}

_EXACT_PHRASE_INDEX: dict[str, ActionDefinition] = {}
for _spec in ACTION_CATALOG:
    if not _spec.requires_target:
        for _trig in _spec.triggers:
            _EXACT_PHRASE_INDEX[_trig] = _spec


def list_available_actions(
    category: str | None = None,
    *,
    include_unsupported: bool = False,
) -> list[dict[str, Any]]:
    """Return a structured summary of actions (supported/adapter_specific only unless requested)."""
    source = (*ACTION_CATALOG, *UNSUPPORTED_CATALOG_ENTRIES) if include_unsupported else ACTION_CATALOG
    rows: list[dict[str, Any]] = []
    for spec in source:
        if not include_unsupported and spec.status not in {"supported", "adapter_specific"}:
            continue
        if category is not None and spec.category != category:
            continue
        rows.append(
            {
                "schema_version": CATALOG_SCHEMA_VERSION,
                "action_id": spec.action_id,
                "family": spec.family or spec.category,
                "kind": spec.kind,
                "category": spec.category,
                "status": spec.status,
                "risk": spec.risk,
                "permitted_modes": list(spec.permitted_modes),
                "required_slots": list(spec.required_slots),
                "required_evidence": spec.required_evidence,
                "postcondition": spec.postcondition,
                "triggers": list(spec.triggers),
                "requires_target": spec.requires_target,
                "target_domain": spec.target_domain,
                "is_destructive": spec.is_destructive,
                "description": spec.description,
                "examples": list(spec.examples),
                "confusing_neighbors": list(spec.confusing_neighbors),
                "negative_cases": list(spec.negative_cases),
            }
        )
    return rows


@dataclass(frozen=True, slots=True)
class ClassifiedAction:
    """Output of Stage 2 classification separating operation, role/destination, and literal payload."""

    action_id: str
    kind: str
    category: str
    action_canon: str
    target: str = ""
    target_hint: str = "auto"  # "auto" | "app" | "window" | "tab" | "ui_element" | "search" | "chat" | "none"
    count: int = 1
    is_destructive: bool = False
    confidence: float = 1.0
    matched_trigger: str = ""
    raw_text: str = ""
    negated: bool = False
    uncertain_boundary: bool = False
    quoted_literal: bool = False
    runner_up_margin: float = 1.0
    destination: str = ""
    object_role: str = ""
    submit: bool = False
    payload_kind: str = "none"  # "none" | "literal"
    modifiers: tuple[str, ...] = ()
    self_correction: bool = False
    schema_version: str = CATALOG_SCHEMA_VERSION


@dataclass(frozen=True, slots=True)
class NormalizedUtterance:
    raw_text: str
    normalized: str
    negated: bool
    quoted_texts: tuple[str, ...]
    clauses: tuple[str, ...]
    is_correction: bool
    correction_index: int | None = None


_QUOTE_SPAN_RE = re.compile(r"""(['"])(.*?)\1""")
_NEGATION_RE = re.compile(
    r"^(?:no[,:\s]+)?(?:please\s+|wait\s+|stop\s+)?(?:don'?t|do\s+not|dont|never|not)\b"
)
_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "one": 1,
    "1st": 1,
    "1": 1,
    "second": 2,
    "two": 2,
    "2nd": 2,
    "2": 2,
    "third": 3,
    "three": 3,
    "3rd": 3,
    "3": 3,
}
_LEADING_LITERAL_PREFIX_RE = re.compile(
    r"^(?:please\s+|could\s+you\s+|can\s+you\s+)?"
    r"(?:type|write|enter\s+text|draft|find|search|actually\s+type|instead\s+type|"
    r"in(?:to)?\s+(?:the\s+)?(?:chat|search|message)\b)",
    flags=re.IGNORECASE,
)


def _strip_outer_quotes(text: str) -> tuple[str, bool]:
    s = (text or "").strip()
    m = _QUOTE_SPAN_RE.fullmatch(s)
    if m:
        return m.group(2), True
    return s, False


def _strip_politeness_outside_payload(raw_text: str) -> str:
    """Strip conversational lead-ins cleanly without modifying trailing literal words."""
    s = " ".join((raw_text or "").strip().split())
    changed = True
    while changed:
        changed = False
        low = s.lower()
        for pre in _FILLER_PREFIXES:
            if low.startswith(pre):
                s = s[len(pre) :].lstrip()
                changed = True
                break
        m_disf = re.match(r"^(?:uh+|um+|er+|ah+|hmm+)[\s,.\-]+", s, flags=re.IGNORECASE)
        if m_disf:
            s = s[m_disf.end() :].lstrip()
            changed = True
    return s


def _strip_edge_punctuation_preserve_quotes(raw_text: str) -> str:
    s = (raw_text or "").strip()
    while s and s[-1] in ".!?;":
        s = s[:-1].rstrip()
    return s


def _split_outside_quotes(raw_text: str) -> tuple[str, ...]:
    """Split multi-step clauses on 'and'/'then' outside quotes while keeping literal text intact."""
    clean = " ".join((raw_text or "").split())
    if not clean:
        return ()
    # Never split prose payloads inside unquoted typing, drafting, or searching phrases.
    if _LEADING_LITERAL_PREFIX_RE.match(clean):
        return (clean,)

    placeholders: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        placeholders.append(match.group(0))
        return f" __Q{len(placeholders) - 1}__ "

    masked = _QUOTE_SPAN_RE.sub(_repl, clean)
    parts = re.split(r"\s+(?:and\s+then|then|and)\s+", masked, flags=re.IGNORECASE)
    restored: list[str] = []
    for p in parts:
        chunk = p.strip()
        for idx, qtxt in enumerate(placeholders):
            chunk = chunk.replace(f"__Q{idx}__", qtxt)
        chunk = " ".join(chunk.split())
        if chunk:
            restored.append(chunk)
    return tuple(restored) if restored else (clean,)


def normalize_utterance(raw_text: str) -> NormalizedUtterance:
    """Normalize ASR phrase preserving negation, literal quoted text, corrections, and clauses."""
    raw = " ".join((raw_text or "").split())
    quoted = tuple(m.group(2) for m in _QUOTE_SPAN_RE.finditer(raw) if m.group(2) != "")
    clauses = _split_outside_quotes(raw)
    masked_unquoted = _QUOTE_SPAN_RE.sub(" ", raw).lower().strip()
    low = " ".join(raw.lower().split())

    is_other = bool(re.search(r"\b(?:the\s+)?other(?:\s+one)?\b", low))
    is_corr = bool(
        is_other
        or re.match(r"^(?:no[,\s]+)?(?:the\s+)?(first|second|third)(?:\s+one)?$", low)
    )
    corr_idx: int | None = None
    if is_corr and not is_other:
        for tok, val in _ORDINAL_WORDS.items():
            if re.search(rf"\b{re.escape(tok)}\b", low):
                corr_idx = val
                break

    negated = (not is_corr) and bool(_NEGATION_RE.search(masked_unquoted))
    clean = _clean_text(raw)
    return NormalizedUtterance(
        raw_text=raw,
        normalized=clean,
        negated=negated,
        quoted_texts=quoted,
        clauses=clauses,
        is_correction=is_corr,
        correction_index=corr_idx,
    )


def _clean_text(raw: str) -> str:
    txt = " ".join((raw or "").lower().strip().split())
    txt = txt.strip(".,!?;:\"'`")
    txt = _DISFLUENCY_RE.sub(" ", txt)
    txt = " ".join(txt.replace("...", " ").split())
    for _ in range(3):
        for pre in _FILLER_PREFIXES:
            if txt.startswith(pre):
                txt = txt[len(pre) :].strip()
        for suf in _FILLER_SUFFIXES:
            if txt.endswith(suf) and len(txt) > len(suf) + 2:
                txt = txt[: -len(suf)].strip()
    # Collapse stuttered leading verb repeats: "open open notepad" -> "open notepad"
    toks = txt.split()
    if len(toks) >= 2 and toks[0] == toks[1] and toks[0] in {"open", "launch", "select", "click", "focus", "switch"}:
        toks = toks[1:]
        txt = " ".join(toks)
    return txt


def _parse_int_token(token: str) -> int | None:
    t = token.strip().lower()
    if t.isdigit():
        val = int(t)
        return val if 1 <= val <= 99 else None
    return _NUMBER_WORDS.get(t)


def _extract_target_and_hint(raw_target: str) -> tuple[str, str]:
    out = raw_target.strip()
    hint = "auto"
    if out.startswith("the "):
        out = out[4:].strip()
    elif out.startswith("a "):
        out = out[2:].strip()

    for suf, dom_hint in _DOMAIN_HINT_SUFFIXES:
        if out.endswith(suf) and len(out) > len(suf) + 1:
            out = out[: -len(suf)].strip()
            hint = dom_hint
            break
    return out, hint


def _canonical_action(spec: ActionDefinition) -> tuple[str, int]:
    if spec.action_id in {"scroll_down_twice", "scroll_down_lot"}:
        return "scroll_down", spec.default_count
    if spec.action_id in {"scroll_up_twice", "scroll_up_lot"}:
        return "scroll_up", spec.default_count
    return spec.action_id, spec.default_count


_PREFIX_SPECS: tuple[tuple[str, ActionDefinition], ...] = tuple(
    sorted(
        (
            (trig, spec)
            for spec in ACTION_CATALOG
            if spec.requires_target and spec.action_id != "pick_number"
            for trig in spec.triggers
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)

# Priority tie-breaking for single-word fuzzy prefix recovery
_FUZZY_VERB_LIST: tuple[tuple[str, ActionDefinition], ...] = (
    ("open", ACTION_BY_ID["open_app"]),
    ("launch", ACTION_BY_ID["open_app"]),
    ("switch", ACTION_BY_ID["switch_app"]),
    ("focus", ACTION_BY_ID["switch_app"]),
    ("select", ACTION_BY_ID["select_left"]),
    ("click", ACTION_BY_ID["select_left"]),
    ("press", ACTION_BY_ID["select_left"]),
)


def _extract_literal_payload(raw_slice: str) -> tuple[str, bool]:
    """Preserve exact casing and punctuation inside literal payloads (stripping optional wrapping quotes)."""
    trimmed = raw_slice.strip()
    unq, was_q = _strip_outer_quotes(trimmed)
    if was_q:
        return unq, True
    if trimmed.endswith(("'", '"')) and trimmed.count(trimmed[-1]) >= 2:
        unq2, was_q2 = _strip_outer_quotes(trimmed.rstrip(".!?;"))
        if was_q2:
            return unq2, True
    # Only strip outer ASR trailing sentence period when not inside quotes
    clean = _strip_edge_punctuation_preserve_quotes(trimmed)
    unq3, was_q3 = _strip_outer_quotes(clean)
    return (unq3, True) if was_q3 else (clean, False)


class ActionClassifier:
    """Stage-2 Smart Classifier mapping transcripts to versioned ACTION_CATALOG entries."""

    def classify(
        self,
        raw_text: str,
        *,
        yaml_commands: Iterable[str] | None = None,
        number_mode: bool = False,
        clarify_mode: bool = False,
        held_mode: bool = False,
    ) -> ClassifiedAction | None:
        raw_stripped = " ".join((raw_text or "").strip().split())
        if not raw_stripped:
            return None

        unquoted_masked = _QUOTE_SPAN_RE.sub(" ", raw_stripped).lower().strip()
        raw_without_lead = _strip_politeness_outside_payload(raw_stripped)
        low_full = raw_without_lead.lower()

        # 0. Explicit alias teaching
        if low_full.startswith("when i say "):
            return ClassifiedAction(
                action_id="teach_alias",
                kind="personalize_teach",
                category="personalization",
                action_canon="teach_alias",
                target=raw_stripped,
                confidence=1.0,
                matched_trigger="when i say",
                raw_text=raw_text,
            )

        # 0a. Literal word "wait" request ("insert the word wait" / "type the word wait") must stay literal!
        m_lit_wait = re.match(
            r"^(?:insert|type|write)\s+(?:the\s+)?word\s+['\"]?wait['\"]?$",
            low_full,
            flags=re.IGNORECASE,
        )
        if m_lit_wait:
            spec = ACTION_BY_ID["type_text"]
            return ClassifiedAction(
                action_id=spec.action_id,
                kind=spec.kind,
                category=spec.category,
                action_canon=spec.action_id,
                target="wait",
                target_hint="none",
                confidence=1.0,
                matched_trigger="insert the word wait",
                raw_text=raw_text,
                quoted_literal=True,
                payload_kind="literal",
            )

        # 0b. High-priority stop/hold ("wait wait wait", mid-utterance "... wait wait wait ...", "hold on")
        clean_hold_check = unquoted_masked.strip(".,!?;: ")
        if (
            clean_hold_check in {"wait", "wait wait", "wait wait wait", "hold on", "hold everything", "stop right there"}
            or re.search(r"\bwait(?:\s+wait)+\b", clean_hold_check)
        ) and not low_full.startswith(("type ", "write ", "enter text ", "draft ")):
            spec = ACTION_BY_ID["wait_hold"]
            return ClassifiedAction(
                action_id=spec.action_id,
                kind=spec.kind,
                category=spec.category,
                action_canon=spec.action_id,
                confidence=1.0,
                matched_trigger="wait_hold",
                raw_text=raw_text,
            )

        # 0c. Mid-utterance cancel escalation ("Save as ... actually cancel")
        if re.search(r"(?:\bactually\s+(?:cancel|stop|never\s*mind|abort)|cancel\s+the\s+whole\s+thing)$", clean_hold_check):
            act_id = "cancel_all" if "whole thing" in clean_hold_check else "cancel"
            spec = ACTION_BY_ID[act_id]
            return ClassifiedAction(
                action_id=spec.action_id,
                kind=spec.kind,
                category=spec.category,
                action_canon=spec.action_id,
                confidence=1.0,
                matched_trigger=act_id,
                raw_text=raw_text,
            )

        # 0d. Self-correction replacement ("close it ... no, minimize it" -> resolved replacement without closing!)
        m_self_corr = re.match(
            r"^(?:close|open|click|select|delete|minimize|maximize)\b.+?(?:\.\.\.|,|\s)+\bno[,:\s]+(?:actually[,\s]+)?(.+)$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        if m_self_corr:
            replacement_phrase = m_self_corr.group(1).strip()
            if replacement_phrase and replacement_phrase.lower() not in {"the other one", "other", "first", "second", "third"}:
                rep = self.classify(
                    replacement_phrase,
                    yaml_commands=yaml_commands,
                    number_mode=number_mode,
                    clarify_mode=clarify_mode,
                    held_mode=held_mode,
                )
                if rep is not None and not rep.negated:
                    return ClassifiedAction(
                        action_id=rep.action_id,
                        kind=rep.kind,
                        category=rep.category,
                        action_canon=rep.action_canon,
                        target=rep.target,
                        target_hint=rep.target_hint,
                        count=rep.count,
                        is_destructive=rep.is_destructive,
                        confidence=rep.confidence,
                        matched_trigger=rep.matched_trigger,
                        raw_text=raw_text,
                        quoted_literal=rep.quoted_literal,
                        destination=rep.destination,
                        object_role=rep.object_role,
                        submit=rep.submit,
                        payload_kind=rep.payload_kind,
                        modifiers=rep.modifiers,
                        self_correction=True,
                    )

        # 0e. HELD/Draft edits ("actually type Tuesday", "instead type ...")
        m_edit_draft = re.match(
            r"^(actually\s+type|actually\s+write|instead\s+type|change\s+draft\s+to|replace\s+draft\s+with)[:,]?\s+(.+)$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        if m_edit_draft:
            lit, was_q = _extract_literal_payload(m_edit_draft.group(2))
            if lit:
                spec = ACTION_BY_ID["edit_draft"]
                return ClassifiedAction(
                    action_id=spec.action_id,
                    kind=spec.kind,
                    category=spec.category,
                    action_canon=spec.action_id,
                    target=lit,
                    target_hint="chat",
                    confidence=0.98,
                    matched_trigger=m_edit_draft.group(1).lower(),
                    raw_text=raw_text,
                    quoted_literal=was_q,
                    object_role="message_composer",
                    submit=False,
                    payload_kind="literal",
                )

        # 0f. Explicit negation or pending clarification ordinal
        norm_info = normalize_utterance(raw_stripped)
        if norm_info.negated:
            return ClassifiedAction(
                action_id="negated",
                kind="negated",
                category="safety",
                action_canon="negated",
                confidence=1.0,
                matched_trigger="negation",
                raw_text=raw_text,
                negated=True,
            )

        if norm_info.is_correction:
            if clarify_mode:
                return ClassifiedAction(
                    action_id="clarify_reply",
                    kind="clarify_reply",
                    category="disambiguation",
                    action_canon="clarify_other" if norm_info.correction_index is None else "clarify_pick",
                    count=int(norm_info.correction_index or 0),
                    confidence=0.96,
                    matched_trigger="clarify_reply",
                    raw_text=raw_text,
                )
            return ClassifiedAction(
                action_id="negated",
                kind="negated",
                category="safety",
                action_canon="negated",
                confidence=1.0,
                matched_trigger="ungrounded_correction",
                raw_text=raw_text,
                negated=True,
            )

        # Reject bare target-requiring triggers unless also defined as an exact standalone phrase
        bare_triggers = {t for t, _ in _PREFIX_SPECS} - set(_EXACT_PHRASE_INDEX.keys())
        if low_full.strip(".,!? ") in bare_triggers:
            return None

        # 1. Word-order-invariant Chat Draft grammar (never submits/sends)
        chat_patterns = (
            r"^(in|into)\s+(?:the\s+)?(chat(?:\s+box)?|message\s+box|composer)[,:\s]+\s*(?:please\s+)?(?:type|write|draft|enter(?:\s+text)?|say)\s*[,:\s]*\s*(.+)$",
            r"^(?:type|write|draft|enter(?:\s+text)?)\s+(?:in|into)\s+(?:the\s+)?(chat(?:\s+box)?|message\s+box|composer)(?:\s+message)?\s*[,:\-\s]+\s*(.+)$",
            r"^draft\s+(?:a\s+message\s*[,:\-\s]+|message\s*[,:\-\s]+)?(.+)$",
        )
        for pat_idx, pat in enumerate(chat_patterns):
            m_chat = re.match(pat, raw_without_lead, flags=re.IGNORECASE)
            if m_chat:
                dest = "chat box" if pat_idx == 2 else m_chat.group(1 if pat_idx == 1 else 2).strip().lower()
                raw_msg = m_chat.group(1 if pat_idx == 2 else (2 if pat_idx == 1 else 3))
                # Strip accidental leading "message:" tag from "type in chat box message: X"
                raw_msg_clean = re.sub(r"^(?:message|text)\s*[:\-]\s*", "", raw_msg.strip(), flags=re.IGNORECASE)
                lit, was_q = _extract_literal_payload(raw_msg_clean)
                if lit:
                    spec = ACTION_BY_ID["chat_draft"]
                    return ClassifiedAction(
                        action_id=spec.action_id,
                        kind=spec.kind,
                        category=spec.category,
                        action_canon="chat_draft",
                        target=lit,
                        target_hint="chat",
                        confidence=0.98,
                        matched_trigger="chat_draft",
                        raw_text=raw_text,
                        quoted_literal=was_q,
                        destination=dest or "chat box",
                        object_role="message_composer",
                        submit=False,
                        payload_kind="literal",
                    )

        # 2. Word-order-invariant Search grammar:
        # 2a. Find in document/page (Ctrl+F, submit=False)
        m_doc_find = re.match(
            r"^(?:search|find)\s+(?:in|on)\s+(?:this\s+|the\s+)?(document|page|file|tab)\s+(?:for\s+)?(.+)$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        if m_doc_find:
            lit, was_q = _extract_literal_payload(m_doc_find.group(2))
            if lit:
                spec = ACTION_BY_ID["find_text"]
                return ClassifiedAction(
                    action_id=spec.action_id,
                    kind=spec.kind,
                    category=spec.category,
                    action_canon="find_text",
                    target=lit,
                    target_hint="none",
                    confidence=0.98,
                    matched_trigger="find_in_document",
                    raw_text=raw_text,
                    quoted_literal=was_q,
                    destination=m_doc_find.group(1).lower(),
                    object_role="find_bar",
                    submit=False,
                    payload_kind="literal",
                )

        # 2b. Explicit fill-only in search ("type rain tomorrow in search" / "in the search bar type X")
        m_search_fill_a = re.match(
            r"^(?:in|into)\s+(?:the\s+)?search(?:\s+(?:bar|box|field))?[,:\s]+\s*(?:please\s+)?(?:type|enter|write|put)\s+(.+)$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        m_search_fill_b = re.match(
            r"^(?:type|enter|write|put)\s+(.+?)\s+(?:in|into)\s+(?:the\s+)?search(?:\s+(?:bar|box|field))?$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        m_search_fill = m_search_fill_a or m_search_fill_b
        if m_search_fill:
            lit, was_q = _extract_literal_payload(m_search_fill.group(1))
            if lit:
                spec = ACTION_BY_ID["search_set_query"]
                return ClassifiedAction(
                    action_id=spec.action_id,
                    kind=spec.kind,
                    category=spec.category,
                    action_canon="search_set_query",
                    target=lit,
                    target_hint="search",
                    confidence=0.97,
                    matched_trigger="search_set_query",
                    raw_text=raw_text,
                    quoted_literal=was_q,
                    destination="search bar",
                    object_role="search_box",
                    submit=False,
                    payload_kind="literal",
                )

        # 2c. Submit current search ("submit search", "submit my search")
        if re.match(r"^submit\s+(?:my\s+|the\s+)?search$", low_full.strip(".,!? "), flags=re.IGNORECASE):
            spec = ACTION_BY_ID["search_submit"]
            return ClassifiedAction(
                action_id=spec.action_id,
                kind=spec.kind,
                category=spec.category,
                action_canon="search_submit",
                target="",
                target_hint="search",
                confidence=0.98,
                matched_trigger="submit search",
                raw_text=raw_text,
                destination="search bar",
                object_role="search_box",
                submit=True,
                payload_kind="none",
            )

        # 2d. Search in search bar / search web ("search for X in the search bar", "search in the search bar X", "in search bar search for X")
        m_search_sub_a = re.match(
            r"^(?:in|on|inside)\s+(?:the\s+)?search(?:\s+(?:bar|box|field))?[,:\s]+\s*(?:please\s+)?(?:search|look)(?:\s+(?:for|up))?\s+(.+)$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        m_search_sub_b = re.match(
            r"^(?:search|look)(?:\s+(?:for|up))?\s+(.+?)\s+(?:in|on|inside)\s+(?:the\s+)?search(?:\s+(?:bar|box|field))$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        m_search_sub_c = re.match(
            r"^(?:search|look)(?:\s+(?:in|on|inside))?\s+(?:the\s+)?search(?:\s+(?:bar|box|field))(?:\s+(?:for|up))?(?:[:,]?\s+|\s+)(.+)$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        m_search_sub = m_search_sub_a or m_search_sub_b or m_search_sub_c
        if m_search_sub:
            lit, was_q = _extract_literal_payload(m_search_sub.group(1))
            if lit:
                uncertain_q = (not was_q) and lit.strip().lower() in {"search", "bar", "search bar"}
                spec = ACTION_BY_ID["search_submit"]
                return ClassifiedAction(
                    action_id=spec.action_id,
                    kind=spec.kind,
                    category=spec.category,
                    action_canon="search_submit",
                    target=lit,
                    target_hint="search",
                    confidence=0.97 if not uncertain_q else 0.70,
                    matched_trigger="search_submit",
                    raw_text=raw_text,
                    quoted_literal=was_q,
                    uncertain_boundary=uncertain_q,
                    destination="search bar",
                    object_role="search_box",
                    submit=True,
                    payload_kind="literal",
                )

        # 2e. Literal typing / Find with case & punctuation preserved!
        m_lit_cmd = re.match(
            r"^(type|write|enter\s+text|find\s+on\s+this\s+page|find\s+on\s+page|find|search\s+web\s+for|search\s+for|search)(?:[:,]?\s+|\s+)(.+)$",
            raw_without_lead,
            flags=re.IGNORECASE,
        )
        if m_lit_cmd:
            verb = " ".join(m_lit_cmd.group(1).lower().split())
            lit, was_q = _extract_literal_payload(m_lit_cmd.group(2))
            if lit:
                if verb in {"find", "find on page", "find on this page"}:
                    spec = ACTION_BY_ID["find_text"]
                    return ClassifiedAction(
                        action_id=spec.action_id,
                        kind=spec.kind,
                        category=spec.category,
                        action_canon=spec.action_id,
                        target=lit,
                        target_hint="none",
                        confidence=0.98,
                        matched_trigger=verb,
                        raw_text=raw_text,
                        quoted_literal=was_q,
                        object_role="find_bar",
                        submit=False,
                        payload_kind="literal",
                    )
                if verb in {"search web for", "search for", "search"}:
                    spec = ACTION_BY_ID["search_submit"]
                    return ClassifiedAction(
                        action_id=spec.action_id,
                        kind=spec.kind,
                        category=spec.category,
                        action_canon=spec.action_id,
                        target=lit,
                        target_hint="search",
                        confidence=0.96,
                        matched_trigger=verb,
                        raw_text=raw_text,
                        quoted_literal=was_q,
                        destination="search bar",
                        object_role="search_box",
                        submit=True,
                        payload_kind="literal",
                    )
                spec = ACTION_BY_ID["type_text"]
                return ClassifiedAction(
                    action_id=spec.action_id,
                    kind=spec.kind,
                    category=spec.category,
                    action_canon=spec.action_id,
                    target=lit,
                    target_hint="none",
                    confidence=0.98,
                    matched_trigger=verb,
                    raw_text=raw_text,
                    quoted_literal=was_q,
                    object_role="text_field",
                    submit=False,
                    payload_kind="literal",
                )

        # 2f. Recipient-aware send extraction ("send it to Nisha", "send Riya the file")
        m_send_to = re.match(
            r"^send\s+(?:(it|this|message|email|that|file|the\s+file)\s+)?to\s+([a-z0-9][a-z0-9\s'.-]{0,40})$",
            raw_without_lead.strip(".,!? "),
            flags=re.IGNORECASE,
        )
        if m_send_to:
            recipient = " ".join(m_send_to.group(2).split())
            spec = ACTION_BY_ID["send_action"]
            return ClassifiedAction(
                action_id=spec.action_id,
                kind=spec.kind,
                category=spec.category,
                action_canon=spec.action_id,
                target=m_send_to.group(1) or "",
                target_hint="chat",
                confidence=0.95,
                matched_trigger="send_to",
                raw_text=raw_text,
                destination=recipient,
                object_role="message_composer",
                submit=True,
            )

        m_send_recip_obj = re.match(
            r"^send\s+([A-Za-z][a-zA-Z'.-]{1,24})\s+(the\s+file|this|that|it|a\s+message|message)$",
            raw_without_lead.strip(".,!? "),
            flags=re.IGNORECASE,
        )
        if m_send_recip_obj:
            spec = ACTION_BY_ID["send_action"]
            return ClassifiedAction(
                action_id=spec.action_id,
                kind=spec.kind,
                category=spec.category,
                action_canon=spec.action_id,
                target=m_send_recip_obj.group(2),
                target_hint="chat",
                confidence=0.93,
                matched_trigger="send_recipient",
                raw_text=raw_text,
                destination=m_send_recip_obj.group(1),
                object_role="message_composer",
                submit=True,
            )

        clean = norm_info.normalized
        if not clean:
            return None

        if clarify_mode and clean in _ORDINAL_WORDS:
            return ClassifiedAction(
                action_id="clarify_reply",
                kind="clarify_reply",
                category="disambiguation",
                action_canon="clarify_pick",
                count=int(_ORDINAL_WORDS[clean]),
                confidence=0.96,
                matched_trigger=clean,
                raw_text=raw_text,
            )

        # 3. Exact match against fixed actions in ACTION_CATALOG
        exact_spec = _EXACT_PHRASE_INDEX.get(clean)
        if exact_spec is not None:
            canon_act, cnt = _canonical_action(exact_spec)
            return ClassifiedAction(
                action_id=exact_spec.action_id,
                kind=exact_spec.kind,
                category=exact_spec.category,
                action_canon=canon_act,
                count=cnt,
                is_destructive=exact_spec.is_destructive,
                confidence=1.0,
                matched_trigger=clean,
                raw_text=raw_text,
            )

        # 4. Explicit or bare number selection ("pick two", "option 3", or "2" when badges active)
        m_num = re.match(r"^(?:pick|choose|number|option|select|click|press)\s+([a-z0-9]+)$", clean)
        if m_num:
            val = _parse_int_token(m_num.group(1))
            if val is not None:
                spec = ACTION_BY_ID["pick_number"]
                return ClassifiedAction(
                    action_id=spec.action_id,
                    kind=spec.kind,
                    category=spec.category,
                    action_canon="pick_number",
                    target=str(val),
                    target_hint="number",
                    count=val,
                    confidence=0.98,
                    matched_trigger="pick_number",
                    raw_text=raw_text,
                )

        if number_mode:
            val = _parse_int_token(clean)
            if val is not None:
                spec = ACTION_BY_ID["pick_number"]
                return ClassifiedAction(
                    action_id=spec.action_id,
                    kind=spec.kind,
                    category=spec.category,
                    action_canon="pick_number",
                    target=str(val),
                    target_hint="number",
                    count=val,
                    confidence=0.95,
                    matched_trigger="bare_number",
                    raw_text=raw_text,
                )

        # 5. Target-carrying action phrases sorted longest-trigger-first (runs before generic YAML aliases so open/switch resolve live & ambiguous candidates)
        bare_triggers = {t for t, _ in _PREFIX_SPECS}
        if clean in bare_triggers:
            return None
        for trig, spec in _PREFIX_SPECS:
            prefix = trig + " "
            if clean.startswith(prefix):
                rest = clean[len(prefix) :].strip()
                target, hint = _extract_target_and_hint(rest) if spec.target_domain != "text" else (rest, "none")
                if target:
                    canon_act, cnt = _canonical_action(spec)
                    return ClassifiedAction(
                        action_id=spec.action_id,
                        kind=spec.kind,
                        category=spec.category,
                        action_canon=canon_act,
                        target=target,
                        target_hint=hint,
                        count=cnt,
                        is_destructive=spec.is_destructive,
                        confidence=0.96,
                        matched_trigger=trig,
                        raw_text=raw_text,
                    )

        # 6. Profile-defined custom YAML commands (that aren't handled by Voice OS target resolution above)
        if yaml_commands is not None:
            yaml_set = {" ".join(c.lower().strip().split()) for c in yaml_commands}
            if clean in yaml_set:
                return ClassifiedAction(
                    action_id="yaml_command",
                    kind="raw_command",
                    category="profile_shortcut",
                    action_canon="yaml_command",
                    target=clean,
                    confidence=0.98,
                    matched_trigger=clean,
                    raw_text=raw_text,
                )

        # 7. Smart fuzzy fallback for slight ASR typos on action phrases or leading verb
        if 2 <= len(clean.split()) <= 4:
            best_phrase_spec: ActionDefinition | None = None
            best_ratio = 0.0
            best_trig = ""
            for trig, spec in _EXACT_PHRASE_INDEX.items():
                if len(trig) < 7:
                    continue
                ratio = SequenceMatcher(None, clean, trig).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_phrase_spec = spec
                    best_trig = trig
            if best_phrase_spec is not None and best_ratio >= 0.87:
                boundary_uncertain = (best_phrase_spec.action_id in {"save", "save_as"}) or (best_ratio < 0.92)
                canon_act, cnt = _canonical_action(best_phrase_spec)
                return ClassifiedAction(
                    action_id=best_phrase_spec.action_id,
                    kind=best_phrase_spec.kind,
                    category=best_phrase_spec.category,
                    action_canon=canon_act,
                    count=cnt,
                    is_destructive=best_phrase_spec.is_destructive,
                    confidence=round(best_ratio, 3),
                    matched_trigger=best_trig,
                    raw_text=raw_text,
                    uncertain_boundary=boundary_uncertain,
                )

        tokens = clean.split()
        if len(tokens) >= 2 and len(tokens[0]) >= 3:
            lead = tokens[0]
            best_verb_spec: ActionDefinition | None = None
            best_v_ratio = 0.0
            best_v_word = ""
            for verb, spec in _FUZZY_VERB_LIST:
                ratio = SequenceMatcher(None, lead, verb).ratio()
                if ratio > best_v_ratio:
                    best_v_ratio = ratio
                    best_verb_spec = spec
                    best_v_word = verb
            if best_verb_spec is not None and best_v_ratio >= 0.80:
                rest_tokens = tokens[1:]
                if best_verb_spec.action_id == "switch_app" and rest_tokens and rest_tokens[0] == "to":
                    rest_tokens = rest_tokens[1:]
                rest = " ".join(rest_tokens).strip()
                target, hint = _extract_target_and_hint(rest)
                if target:
                    canon_act, cnt = _canonical_action(best_verb_spec)
                    return ClassifiedAction(
                        action_id=best_verb_spec.action_id,
                        kind=best_verb_spec.kind,
                        category=best_verb_spec.category,
                        action_canon=canon_act,
                        target=target,
                        target_hint=hint,
                        count=cnt,
                        is_destructive=best_verb_spec.is_destructive,
                        confidence=round(best_v_ratio * 0.92, 3),
                        matched_trigger=best_v_word,
                        raw_text=raw_text,
                    )

        if clarify_mode:
            return ClassifiedAction(
                action_id="clarify_unknown",
                kind="clarify_reply",
                category="disambiguation",
                action_canon="clarify_unknown",
                count=0,
                confidence=0.0,
                matched_trigger="unrecognized",
                raw_text=raw_text,
            )

        return None
