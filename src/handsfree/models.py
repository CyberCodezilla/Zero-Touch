"""Offline model catalog and one-time downloader."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
import shutil
import urllib.request
import zipfile

from handsfree.paths import get_app_root


MODELS = {
    "face_landmarker": {
        "url": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "dest": Path("models/face_landmarker.task"),
        "archive": False,
        "required": True,
    },
    "hand_landmarker": {
        "url": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        "dest": Path("models/hand_landmarker.task"),
        "archive": False,
        "required": False,
    },
    "silero_vad": {
        "url": "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx",
        "dest": Path("models/silero_vad.onnx"),
        "archive": False,
        "required": True,
    },
    "vosk_en_us": {
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "dest": Path("models/vosk-model-small-en-us-0.15"),
        "archive": True,
        "required": True,
    },
    "vosk_en_in": {
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-in-0.4.zip",
        "dest": Path("models/vosk-model-small-en-in-0.4"),
        "archive": True,
        "required": False,
    },
}


# SHA-256 of the baseline assets. Directory hashes include relative names and file hashes.
MODEL_DIGESTS = {
    "face_landmarker": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "hand_landmarker": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
    "silero_vad": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    "vosk_en_in": "07ef482f9c4fd3b5597828d3c5d6670fdc780b6cce38a370a2201e10fc35223b",
    "vosk_en_us": "b42e54229873c6a3a59875cefb7fafa2d8a7d5aeabbaa82b7572fa897e0fb19b",
}


def _digest(path: Path) -> bytes:
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
    else:
        files = (p for p in path.rglob("*") if p.is_file())
        for item in sorted(files, key=lambda p: p.relative_to(path).as_posix()):
            digest.update(item.relative_to(path).as_posix().encode() + bytes(1) + _digest(item))
    return digest.digest()


def _verify(name: str, path: Path) -> None:
    if _digest(path).hex() != MODEL_DIGESTS[name]:
        raise ValueError(f"Model integrity check failed for {name}: {path}")


def _download_file(url: str, target: Path) -> None:
    offset = target.stat().st_size if target.exists() else 0
    headers = {"User-Agent": "HandsFreeDesktop/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    try:
        response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=90)
    except HTTPError as exc:
        if exc.code != 416 or not offset:
            raise
        exc.close()
        target.unlink()
        return _download_file(url, target)
    with response:
        append = response.status == 206
        if append and not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise OSError("Model server returned an unexpected byte range")
        with target.open("ab" if append else "wb") as out:
            shutil.copyfileobj(response, out)


def download_models(
    include_hand: bool = False,
    include_en_in: bool = False,
    include_vosk_us: bool = True,
    base_dir: Path | None = None,
) -> dict[str, Path]:
    """Download required/optional offline model artifacts once."""
    root = base_dir if base_dir is not None else get_app_root()
    downloaded: dict[str, Path] = {}
    selected = ["face_landmarker", "silero_vad"]
    if include_vosk_us:
        selected.append("vosk_en_us")
    if include_hand:
        selected.append("hand_landmarker")
    if include_en_in:
        selected.append("vosk_en_in")

    for name in selected:
        spec = MODELS[name]
        dest = root / spec["dest"]
        if dest.exists():
            _verify(name, dest)
            print(f"[skip] {name} already exists at {dest}")
            downloaded[name] = dest
            continue

        print(f"[fetch] {name} <- {spec['url']}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        partial = dest.with_name(dest.name + ".part")
        _download_file(str(spec["url"]), partial)
        try:
            if spec["archive"]:
                with TemporaryDirectory(dir=dest.parent) as staging:
                    with zipfile.ZipFile(partial) as archive:
                        archive.extractall(staging)
                    unpacked = Path(staging) / dest.name
                    _verify(name, unpacked)
                    unpacked.rename(dest)
                partial.unlink()
            else:
                _verify(name, partial)
                partial.rename(dest)
        except (ValueError, zipfile.BadZipFile):
            partial.unlink(missing_ok=True)
            raise
        print(f"[done] {name} -> {dest}")
        downloaded[name] = dest

    return downloaded


def download_dictation_model(model_name: str = "tiny.en", compute_type: str = "int8") -> str:
    """Pre-download optional faster-whisper dictation weights once for offline use (FR-6.2)."""
    from faster_whisper import WhisperModel

    print(f"[fetch] faster-whisper {model_name} ({compute_type})...")
    model = WhisperModel(model_name, device="cpu", compute_type=compute_type)
    del model
    print(f"[done] Dictation model '{model_name}' cached locally for offline use.")
    return model_name
