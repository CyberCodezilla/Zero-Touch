"""System tray icon for profile switching, Pause/Resume, Calibration, and Quit (FR-4.5)."""

from __future__ import annotations

import logging
from typing import Callable

from PIL import Image, ImageDraw
import pystray

logger = logging.getLogger(__name__)


def _create_tray_image() -> Image.Image:
    img = Image.new("RGBA", (64, 64), (17, 24, 39, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse((8, 8, 56, 56), outline=(16, 185, 129, 255), width=5)
    draw.ellipse((24, 24, 40, 40), fill=(16, 185, 129, 255))
    return img


class TrayController:
    """Runs pystray icon in a background thread with live profile switching."""

    def __init__(
        self,
        profiles: list[str],
        active_profile: str,
        on_toggle_pause: Callable[[], None],
        on_recenter: Callable[[], None],
        on_switch_profile: Callable[[str], None],
        on_exit: Callable[[], None],
        on_calibrate: Callable[[], None] | None = None,
        on_open_tutorial: Callable[[], None] | None = None,
    ) -> None:
        self._profiles = profiles
        self._active_profile = active_profile
        self._on_toggle_pause = on_toggle_pause
        self._on_recenter = on_recenter
        self._on_switch_profile = on_switch_profile
        self._on_exit = on_exit
        self._on_calibrate = on_calibrate
        self._on_open_tutorial = on_open_tutorial
        self._icon: pystray.Icon | None = None

    def _build_menu(self) -> pystray.Menu:
        profile_items = []
        for prof in self._profiles:
            def _make_handler(p_name: str) -> Callable[[pystray.Icon, pystray.MenuItem], None]:
                def _cb(icon: pystray.Icon, item: pystray.MenuItem) -> None:
                    del icon, item
                    self._active_profile = p_name
                    self._on_switch_profile(p_name)
                return _cb

            def _make_checked(p_name: str) -> Callable[[pystray.MenuItem], bool]:
                def _chk(item: pystray.MenuItem) -> bool:
                    del item
                    return self._active_profile == p_name
                return _chk

            profile_items.append(
                pystray.MenuItem(prof, _make_handler(prof), checked=_make_checked(prof), radio=True)
            )

        items: list[pystray.MenuItem] = [
            pystray.MenuItem("Pause / Resume", lambda icon, item: self._on_toggle_pause()),
            pystray.MenuItem("Recenter Cursor", lambda icon, item: self._on_recenter()),
            pystray.MenuItem("Switch Profile", pystray.Menu(*profile_items)),
        ]
        if self._on_calibrate is not None:
            items.append(
                pystray.MenuItem("Run Calibration", lambda icon, item: self._on_calibrate())  # type: ignore[misc]
            )
        if self._on_open_tutorial is not None:
            items.append(
                pystray.MenuItem("Open Practice Tutorial", lambda icon, item: self._on_open_tutorial())  # type: ignore[misc]
            )
        items.extend(
            [
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit", lambda icon, item: self._on_exit()),
            ]
        )
        return pystray.Menu(*items)

    def start(self) -> None:
        if self._icon is not None:
            return
        try:
            self._icon = pystray.Icon(
                name="HandsFreeDesktop",
                icon=_create_tray_image(),
                title="Hands-Free Desktop Control",
                menu=self._build_menu(),
            )
            self._icon.run_detached()
        except Exception as exc:
            logger.warning("System tray unavailable: %s", exc)
            self._icon = None

    def stop(self) -> None:
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
            self._icon = None
