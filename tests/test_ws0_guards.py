"""WS0 safety guard tests: ensure tests never touch real desktop input, hardware, or outbound network."""

from __future__ import annotations

import inspect
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys

import cv2
from pynput import keyboard, mouse
import pytest
import sounddevice as sd

from handsfree.app import HandsFreeApp
from handsfree.audio.mic import MicrophoneStream
from handsfree.platform.app_indexer import WindowInfo, WindowsAppIndexer
from handsfree.platform.hotkeys import GlobalHotkeyManager
from handsfree.platform.input_injector import PynputInputInjector
from handsfree.vision.camera import WebcamCapture


def test_real_pynput_input_injector_blocked_by_default() -> None:
    with pytest.raises(RuntimeError, match="HANDSFREE_ALLOW_REAL_INPUT"):
        PynputInputInjector()


def test_keyword_only_input_backend_is_enforced() -> None:
    param = inspect.signature(HandsFreeApp.__init__).parameters["input_backend"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


def test_default_app_path_builds_real_injector_when_opted_out_with_stub_pynput(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed: list[str] = []

    class _StubMouseController:
        def __init__(self) -> None:
            constructed.append("mouse")
            self.position = (0, 0)

    class _StubKeyboardController:
        def __init__(self) -> None:
            constructed.append("keyboard")

    monkeypatch.setenv("HANDSFREE_ALLOW_REAL_INPUT", "1")
    monkeypatch.setattr("handsfree.platform.input_injector.mouse.Controller", _StubMouseController)
    monkeypatch.setattr("handsfree.platform.input_injector.keyboard.Controller", _StubKeyboardController)

    app = HandsFreeApp(profile="hand_control", no_hud=True, no_voice=True, no_tutorial=True)
    assert isinstance(app.input_injector, PynputInputInjector)
    assert constructed == ["mouse", "keyboard"]


def test_camera_mic_hotkeys_and_focus_stealing_blocked_by_default() -> None:
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        cv2.VideoCapture(0)
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        WebcamCapture(0).start()
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        sd.InputStream()
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        MicrophoneStream().start()
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        keyboard.GlobalHotKeys({})
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        keyboard.Listener(on_press=lambda k: None)
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        mouse.Listener(on_click=lambda *a: None)
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        GlobalHotkeyManager(
            kill_switch_combo="<ctrl>+<shift>+q",
            recenter_combo="<ctrl>+<shift>+r",
            pause_toggle_combo="<ctrl>+<shift>+p",
            on_kill_switch=lambda: None,
            on_recenter=lambda: None,
            on_toggle_pause=lambda: None,
        ).start()
    with pytest.raises(RuntimeError, match="blocked in pytest"):
        WindowsAppIndexer().focus_window(WindowInfo(hwnd=1234, title="Fake IDE Window"))


def test_outbound_socket_and_dns_blocked_while_loopback_allowed() -> None:
    # Loopback TCP server + client connection + localhost getaddrinfo must stay functional.
    info = socket.getaddrinfo("localhost", 0, socket.AF_INET, socket.SOCK_STREAM)
    assert info

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    _, port = srv.getsockname()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0) as client:
            conn, _ = srv.accept()
            conn.sendall(b"ping")
            assert client.recv(4) == b"ping"
            conn.close()
    finally:
        srv.close()

    # Non-loopback RFC 5737 TEST-NET-1 connect, connect_ex, create_connection, and external DNS must fail fast.
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(RuntimeError, match="Outbound socket"):
            sock.connect(("192.0.2.1", 443))
        with pytest.raises(RuntimeError, match="Outbound socket"):
            sock.connect_ex(("192.0.2.1", 443))
    finally:
        sock.close()

    with pytest.raises(RuntimeError, match="Outbound socket"):
        socket.create_connection(("192.0.2.1", 443), timeout=0.5)

    with pytest.raises(RuntimeError, match="Outbound DNS"):
        socket.getaddrinfo("example.invalid", 443)


def test_hf_hub_offline_env_is_set_for_test_session() -> None:
    assert os.environ.get("HF_HUB_OFFLINE") == "1"


def test_hardware_marker_skipped_by_default_in_subprocess(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    shutil.copyfile(repo_root / "tests" / "conftest.py", tmp_path / "conftest.py")
    hw_test = tmp_path / "test_hw_marker_sample.py"
    hw_test.write_text(
        "import pytest\n\n"
        "@pytest.mark.hardware\n"
        "def test_requires_real_camera() -> None:\n"
        "    raise AssertionError('must be skipped unless --run-hardware is passed')\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-c",
            str(repo_root / "pyproject.toml"),
            f"--rootdir={tmp_path}",
            str(hw_test),
            "-rs",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "1 skipped" in proc.stdout
