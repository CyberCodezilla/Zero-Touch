"""Single desktop input owner and persistent unexpected-exit detection on Windows."""

from contextlib import contextmanager
from pathlib import Path
import os


class SessionBusyError(RuntimeError):
    pass


@contextmanager
def desktop_session(directory: Path):
    import msvcrt

    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "desktop.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise SessionBusyError("Hands-Free Control is already running or the session lock is unavailable.") from exc
        try:
            marker = directory / "desktop.active"
            recovering = marker.exists()
            with marker.open("wb") as fh:
                fh.write(b"active")
                fh.flush()
                os.fsync(fh.fileno())
            yield recovering
            marker.unlink()
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
