# Third-Party Licenses & Audit

**Hands-Free Desktop Control** is licensed under the **MIT License** ([LICENSE](LICENSE)).
Below is the complete license audit of all bundled runtime libraries and offline models verified against the installed Python 3.12 environment:

| Component | Tested Version | License | Role & Distribution Notes |
| :--- | :--- | :--- | :--- |
| **MediaPipe** (`mediapipe`) | `1.3.0` | Apache-2.0 | Face Landmarker & optional Hand Landmarker (`face_landmarker.task`, `hand_landmarker.task`) |
| **ONNX Runtime** (`onnxruntime`) | `1.32.0` | MIT | CPU execution provider for Silero VAD (no PyTorch) |
| **Silero VAD** (`silero_vad.onnx`) | v5 ONNX (`snakers4/silero-vad`) | MIT | Offline Voice Activity Detection |
| **Vosk** (`vosk`) | `0.3.45` | Apache-2.0 | Offline closed-grammar ASR (`vosk-model-small-en-us-0.15`, `vosk-model-small-en-in-0.4`) |
| **sherpa-onnx** *(optional)* | `2.0.3` | Apache-2.0 | Optional ONNX ASR / KWS runtime |
| **faster-whisper** *(optional)* | `1.2.1` | MIT | Lazy-loaded `tiny.en` (`int8`) dictation ASR |
| **CTranslate2** (`ctranslate2`, *optional*) | `4.9.1` | MIT | Quantized `int8` CPU backend used by `faster-whisper` |
| **OpenCV** (`opencv-contrib-python`) | `5.1.0.95` | Apache-2.0 | Webcam capture & Y-channel CLAHE luminance enhancement |
| **NumPy** (`numpy`) | `2.5.5` | BSD-3-Clause | Array processing & percentile calibration math |
| **pynput** | `1.8.2` | LGPL-3.0 | Windows mouse/keyboard injection & global hotkeys *(see LGPL notice below)* |
| **pystray** | `0.19.5` | LGPL-3.0 | Windows system tray menu *(see LGPL notice below)* |
| **Pillow** (`pillow`) | `13.0.0` | MIT-CMU | In-memory tray icon rendering |
| **PyYAML** (`PyYAML`) | `6.0.4` | MIT | YAML configuration & calibration profile serialization |
| **sounddevice** | `0.5.6` | MIT | Non-blocking 16 kHz mono PortAudio microphone capture |
| **psutil** | `7.2.2` | BSD-3-Clause | CPU % and RSS RAM telemetry |
| **comtypes** | `1.5.0` | MIT | Windows `IUIAutomation` COM client for Voice OS screen grounding |
| **OneEuroFilter** | Built-in (`src/handsfree/vision/filters.py`) | MIT | Implemented directly from Casiez et al. (2012) |

### LGPL-3.0 Notice (`pynput`, `pystray`)
`pynput` and `pystray` are licensed under the GNU Lesser General Public License v3.0 (LGPL-3.0). In our `--onedir` standalone release (`HandsFreeControl-v1.0-win64`), source links and full license notices are included in `THIRD_PARTY_LICENSES.md` and `LICENSE`, and users remain able to inspect or replace modules in the distribution directory or rebuild from source:
- `pynput`: https://github.com/moses-palmer/pynput
- `pystray`: https://github.com/moses-palmer/pystray

### Silero VAD (`silero_vad.onnx`) License Verification
The bundled Silero VAD v5 ONNX model (`snakers4/silero-vad`, ~2.2 MB) is distributed upstream under the **MIT License** (`https://github.com/snakers4/silero-vad`), which is permissive and directly compatible with this repository's MIT License.

### Packaging & Development Tooling (Not Redistributed in Core Runtime)
- `pyinstaller==6.22.3` (GPL-2.0 with Bootloader Exception — standalone `--onedir` packager)
- `pytest==9.2.0` (MIT — test runner)
