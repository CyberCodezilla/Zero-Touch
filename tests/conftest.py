"""Shared test fixtures and deterministic fakes for Hands-Free Desktop tests."""

from __future__ import annotations

from dataclasses import dataclass, field
import ipaddress
import os
import socket
import pytest

from handsfree.config import AppConfig, load_config
from handsfree.vision.orientation import CanonicalFaceObservation

# Enforce offline Hugging Face mode across the entire test session.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Avoid ~30s Windows MSMF hardware transform stalls if cv2 is imported in tests.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-hardware",
        action="store_true",
        default=False,
        help="Run @pytest.mark.hardware tests that touch real devices.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-hardware") or os.environ.get("HANDSFREE_RUN_HARDWARE") == "1":
        return
    skip_hw = pytest.mark.skip(
        reason="hardware test skipped by default (pass --run-hardware or set HANDSFREE_RUN_HARDWARE=1)"
    )
    for item in items:
        if "hardware" in item.keywords:
            item.add_marker(skip_hw)


@pytest.fixture(scope="session", autouse=True)
def enforce_hf_hub_offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"


def _guarded_call(orig_fn: object, component: str):
    def _wrapper(*args: object, **kwargs: object) -> object:
        if os.environ.get("HANDSFREE_ALLOW_REAL_INPUT") == "1":
            return orig_fn(*args, **kwargs)  # type: ignore[operator]
        raise RuntimeError(
            f"Real hardware/desktop API blocked in pytest: {component}. "
            "Use a fake backend or set HANDSFREE_ALLOW_REAL_INPUT=1."
        )

    return _wrapper


@pytest.fixture(autouse=True)
def guard_real_input_and_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2
    from pynput import keyboard, mouse
    import sounddevice as sd

    from handsfree.audio import mic as mic_mod
    from handsfree.platform import app_indexer as app_indexer_mod
    from handsfree.platform import hotkeys as hotkeys_mod
    from handsfree.platform import input_injector as injector_mod
    from handsfree.vision import camera as camera_mod

    monkeypatch.setattr(
        injector_mod.PynputInputInjector,
        "__init__",
        _guarded_call(injector_mod.PynputInputInjector.__init__, "PynputInputInjector"),
    )
    monkeypatch.setattr(keyboard, "Listener", _guarded_call(keyboard.Listener, "pynput.keyboard.Listener"))
    monkeypatch.setattr(keyboard, "GlobalHotKeys", _guarded_call(keyboard.GlobalHotKeys, "pynput.keyboard.GlobalHotKeys"))
    monkeypatch.setattr(mouse, "Listener", _guarded_call(mouse.Listener, "pynput.mouse.Listener"))
    monkeypatch.setattr(
        hotkeys_mod.keyboard,
        "GlobalHotKeys",
        _guarded_call(hotkeys_mod.keyboard.GlobalHotKeys, "GlobalHotKeys"),
    )
    monkeypatch.setattr(
        hotkeys_mod.GlobalHotkeyManager,
        "start",
        _guarded_call(hotkeys_mod.GlobalHotkeyManager.start, "GlobalHotkeyManager.start"),
    )
    monkeypatch.setattr(
        app_indexer_mod.WindowsAppIndexer,
        "focus_window",
        _guarded_call(
            app_indexer_mod.WindowsAppIndexer.focus_window,
            "WindowsAppIndexer.focus_window (SetForegroundWindow/AttachThreadInput)",
        ),
    )
    monkeypatch.setattr(cv2, "VideoCapture", _guarded_call(cv2.VideoCapture, "cv2.VideoCapture"))
    monkeypatch.setattr(camera_mod.cv2, "VideoCapture", _guarded_call(camera_mod.cv2.VideoCapture, "cv2.VideoCapture"))
    monkeypatch.setattr(camera_mod.WebcamCapture, "start", _guarded_call(camera_mod.WebcamCapture.start, "WebcamCapture.start"))
    monkeypatch.setattr(sd, "InputStream", _guarded_call(sd.InputStream, "sounddevice.InputStream"))
    monkeypatch.setattr(mic_mod.sd, "InputStream", _guarded_call(mic_mod.sd.InputStream, "sounddevice.InputStream"))
    monkeypatch.setattr(mic_mod.MicrophoneStream, "start", _guarded_call(mic_mod.MicrophoneStream.start, "MicrophoneStream.start"))


def _is_loopback_host(host: object) -> bool:
    if host is None:
        return True
    if isinstance(host, (bytes, bytearray)):
        host = host.decode("ascii", errors="ignore")
    if not isinstance(host, str):
        return False
    cleaned = host.strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    if cleaned in {"", "localhost", "127.0.0.1", "::1", "::ffff:127.0.0.1"} or cleaned.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


@pytest.fixture(autouse=True)
def guard_outbound_sockets(monkeypatch: pytest.MonkeyPatch) -> None:
    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection
    orig_getaddrinfo = socket.getaddrinfo

    def _check_address(address: object) -> None:
        if isinstance(address, tuple) and len(address) >= 1 and not _is_loopback_host(address[0]):
            raise RuntimeError(f"Outbound socket connection blocked in pytest: {address[0]!r}")

    def guarded_connect(self: socket.socket, address: object) -> object:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check_address(address)
        return orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: object) -> int:
        if self.family in (socket.AF_INET, socket.AF_INET6):
            _check_address(address)
        return orig_connect_ex(self, address)

    def guarded_create_connection(address: tuple[object, int], *args: object, **kwargs: object) -> socket.socket:
        _check_address(address)
        return orig_create_connection(address, *args, **kwargs)  # type: ignore[arg-type]

    def guarded_getaddrinfo(host: object, port: object, *args: object, **kwargs: object) -> object:
        if not _is_loopback_host(host):
            raise RuntimeError(f"Outbound DNS lookup blocked in pytest: {host!r}")
        return orig_getaddrinfo(host, port, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)


@dataclass
class FakeInputBackend:
    """In-memory OS input recorder for deterministic testing without touching real mouse/keys."""

    cursor: tuple[int, int] = (960, 540)
    moves: list[tuple[int, int]] = field(default_factory=list)
    clicks: list[tuple[str, int, tuple[int, int]]] = field(default_factory=list)
    held_buttons: set[str] = field(default_factory=set)
    mouse_downs: list[tuple[str, tuple[int, int]]] = field(default_factory=list)
    mouse_ups: list[tuple[str, tuple[int, int]]] = field(default_factory=list)
    scrolls: list[tuple[int, int]] = field(default_factory=list)
    keys_pressed: list[str] = field(default_factory=list)
    hotkeys_pressed: list[list[str]] = field(default_factory=list)
    typed_texts: list[str] = field(default_factory=list)
    launched_apps: list[list[str]] = field(default_factory=list)
    release_all_calls: int = 0

    def get_cursor_pos(self) -> tuple[int, int]:
        return self.cursor

    def move_to(self, x: int, y: int) -> None:
        self.cursor = (int(x), int(y))
        self.moves.append(self.cursor)

    def click(self, button: str = "left", count: int = 1) -> None:
        self.clicks.append((button, count, self.cursor))

    def mouse_down(self, button: str = "left") -> None:
        self.held_buttons.add(button)
        self.mouse_downs.append((button, self.cursor))

    def mouse_up(self, button: str = "left") -> None:
        self.held_buttons.discard(button)
        self.mouse_ups.append((button, self.cursor))

    def scroll(self, dx: int = 0, dy: int = 0) -> None:
        self.scrolls.append((dx, dy))

    def press_key(self, key_name: str) -> None:
        self.keys_pressed.append(key_name)

    def hotkey(self, keys: list[str]) -> None:
        self.hotkeys_pressed.append(list(keys))

    def type_text(self, text: str) -> None:
        self.typed_texts.append(text)

    def launch_app(self, target_cmd: list[str]) -> bool:
        self.launched_apps.append(list(target_cmd))
        return True

    def release_all(self) -> None:
        self.release_all_calls += 1
        for btn in list(self.held_buttons):
            self.mouse_ups.append((btn, self.cursor))
        self.held_buttons.clear()


def make_face_obs(
    timestamp: float = 0.0,
    anchor_x: float = 0.5,
    anchor_y: float = 0.5,
    head_yaw: float = 0.0,
    head_pitch: float = 0.0,
    user_left_blink: float = 0.02,
    user_right_blink: float = 0.02,
    brow_inner_up: float = 0.02,
    user_left_brow_up: float = 0.02,
    user_right_brow_up: float = 0.02,
    user_left_smile: float = 0.02,
    user_right_smile: float = 0.02,
    jaw_open: float = 0.02,
    face_area: float = 0.25,
) -> CanonicalFaceObservation:
    return CanonicalFaceObservation(
        timestamp=timestamp,
        anchor_x=anchor_x,
        anchor_y=anchor_y,
        head_yaw=head_yaw,
        head_pitch=head_pitch,
        head_roll=0.0,
        user_left_blink=user_left_blink,
        user_right_blink=user_right_blink,
        user_left_brow_up=user_left_brow_up,
        user_right_brow_up=user_right_brow_up,
        brow_inner_up=brow_inner_up,
        user_left_smile=user_left_smile,
        user_right_smile=user_right_smile,
        jaw_open=jaw_open,
        face_area=face_area,
    )


@pytest.fixture
def default_cfg() -> AppConfig:
    return load_config("default")


@pytest.fixture
def fake_input() -> FakeInputBackend:
    return FakeInputBackend()
