"""Offline model catalog and one-time downloader."""

from __future__ import annotations

from pathlib import Path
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


def _download_file(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "HandsFreeDesktop/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out)
    tmp.replace(target)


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
            print(f"[skip] {name} already exists at {dest}")
            downloaded[name] = dest
            continue

        print(f"[fetch] {name} <- {spec['url']}")
        if spec["archive"]:
            zip_path = dest.parent / f"{dest.name}.zip"
            _download_file(str(spec["url"]), zip_path)
            print(f"[unzip] {zip_path} -> {dest.parent}")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(dest.parent)
            zip_path.unlink(missing_ok=True)
        else:
            _download_file(str(spec["url"]), dest)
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
