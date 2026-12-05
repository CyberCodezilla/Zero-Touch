# Hands-Free Desktop Control

**A free, zero-account Windows accessibility tool unifying head tracking, calibrated facial gestures, and local voice control under a deterministic conflict-aware arbiter — 100% offline at runtime after a one-time local model download.**

Engineered specifically for **CPU-only, low-end Windows laptops** (Windows 11 primary target; compatible with Windows 10 x64 past Microsoft's Oct 2025 EOL): `< 35%` CPU, `< 800 MB` RAM (`146–276 MB` command mode; `408.1 MB` peak resident RAM with `faster-whisper tiny.en int8` loaded), and `< 100 ms` software pipeline latency (`3.8–36.6 ms` measured; physical motion-to-cursor hardware latency depends on webcam exposure/USB transport and requires live human validation). No GPU, no PyTorch, no cloud accounts, and no external telemetry.

---

## Quick Start (Under 5 Minutes)

### Option A: Standalone Windows Release (Zero Python Install)
1. Download and extract `HandsFreeControl-v1.0-win64.zip`.
2. Open the extracted folder (`HandsFreeControl-v1.0-win64\`) and run **calibration**:
   ```powershell
   .\HandsFreeControl.exe calibrate
   ```
3. Launch Hands-Free Desktop Control:
   ```powershell
   .\HandsFreeControl.exe
   ```
4. *(Optional)* Pre-download offline free-form dictation weights (`faster-whisper tiny.en int8`, requires one-time internet access; if Hugging Face XetHub CAS stalls behind an ISP/proxy, set `$env:HF_HUB_DISABLE_XET="1"`):
   ```powershell
   .\HandsFreeControl.exe --download-dictation-model
   ```

### Option B: Run From Source (Python 3.11 or 3.12)
> Strictly avoid Python 3.13 due to MediaPipe wheel compatibility.
```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\activate
uv pip install -e ".[dictation]"
python scripts\download_models.py --with-en-in --with-hand
handsfree calibrate
handsfree run --profile default
```

---

## Default Controls Cheat Sheet

### Facial Gestures (`configs/default.yaml`)
| Gesture | Default Action | Trigger Type | Notes |
| :--- | :--- | :--- | :--- |
| **Eyebrow Raise** | Left-Click | Single-shot (150 ms cursor rewind/latch) | Least disturbed by speech |
| **Right Wink** (`>= 250 ms`) | Right-Click | Single-shot (150 ms cursor rewind/latch) | Opposing-eye guarded against natural blinks |
| **Left Wink** (`>= 250 ms`) | Double-Click | Single-shot (150 ms cursor rewind/latch) | Opposing-eye guarded against natural blinks |
| **Mouth Open** (`>= 350 ms`) | Drag Toggle | Latching toggle | VAD-gated (locked while speaking + 300 ms tail) |
| **Smile** (`>= 350 ms`) | Scroll Mode Toggle | Latching toggle | Head up/down scrolls wheel; VAD-gated |
| **Both Eyes Closed** (`>= 1000 ms`) | Pause / Wake Toggle | Latching toggle | Safe hands-free emergency pause |

### Global Hotkeys (Always Active)
- `Ctrl + Shift + Q`: **Kill Switch** (immediately stops cursor injection, closes threads cleanly, and exits)
- `Ctrl + Shift + R`: **Recenter** neutral head origin and snap cursor to screen center
- `Ctrl + Shift + P`: **Pause / Resume** head tracking
- `Ctrl + Alt + Esc`: **Emergency Pause** (releases held buttons/keys and enters `PAUSED`)

### Closed-Grammar Voice Commands
- **Mouse & Modes:** `"click"`, `"left click"`, `"right click"`, `"double click"`, `"drag"`, `"drop"`, `"scroll mode"`, `"stop scrolling"`, `"scroll up"`, `"scroll down"`, `"recenter"`, `"center mouse"`, `"start dictation"`, `"stop dictation"`, `"wake"`, `"sleep"`
- **Shortcuts & Apps:** `"copy"`, `"paste"`, `"cut"`, `"undo"`, `"select all"`, `"enter"`, `"escape"`, `"backspace"`, `"back space"`, `"open browser"`, `"open chrome"`, `"open notepad"`, `"open explorer"`, `"open terminal"`
- **Whole-Utterance Guard & Destructive Confirmation:** `match_closed_phrase()` enforces strict whole-utterance matching (`whole_utterance_only=True`) so embedded command words inside normal sentences (e.g., `"please click that right now"`) do not execute. `"close window"`, `"close tab"`, and `"delete"` require saying `"confirm"` or `"yes"` within 4 seconds (any other phrase or timeout cancels safely).

---

## Customizing YAML Profiles

`config.yaml` and `profiles/` sit directly outside the executable so you can edit them in Notepad without rebuilding. Example snippet in `profiles/custom.yaml`:

```yaml
profile_name: custom
pointer:
  sensitivity_x: 2.5
  sensitivity_y: 2.5
  dead_zone_px: 3.0

audio:
  commands:
    save file:
      type: hotkey
      keys: ["ctrl", "s"]
    close tab:
      type: hotkey
      keys: ["ctrl", "w"]
      confirm: true
```

Run with `handsfree run --profile custom` or switch live via the System Tray (`Switch Profile`).

---

## Comparison with Alternatives

| Feature | Hands-Free Desktop (v1.0) | Windows 11 Voice Access | Project Gameface |
| :--- | :--- | :--- | :--- |
| **Status & License** | Active, Open-Source (**MIT**) | Closed (Built into Win 11 22H2+) | **Archived (Sept 2025)**, Apache-2.0 |
| **Windows 10 Compatibility** | **Yes** (Win 11 primary; Win 10 past-EOL supported) | No (Windows 11 only) | Yes |
| **Head Tracking + Facial Gestures** | **Yes** (`OneEuroFilter` + 150 ms Latch/Rewind) | No | Yes (no voice control) |
| **Offline Voice Commands & Dictation** | **Yes** (Silero VAD ONNX + Vosk + Lazy Whisper; offline at runtime) | Yes | No |
| **Conflict Arbiter & Visual-First HUD** | **Yes** (5-mode Matrix + 200 ms channel lock; optional audio cues in v1.1) | N/A | No |

---

## Benchmarks & Evaluation

### Measured Hardware Benchmarks (Intel Core i5-7200U, 2 Cores / 4 Threads, 7.88 GB RAM)
Recorded on this development laptop with synthetic `640x480` frames (`logs/benchmark_results.json` & `logs/phase5_soak.csv`):
- **Phase 1 Lean Baseline (30 FPS, Face Landmarker, no Vosk):** `29.5 FPS`, `3.79 ms` MediaPipe, `6.2%` CPU, `146.1 MB` RSS RAM.
- **Full Stack Command Mode (30 FPS, Face Landmarker + Silero VAD + Vosk US):** `29.5 FPS`, `3.84 ms` MediaPipe, `0.535 ms` Silero VAD, `5.8%` CPU, `276.0 MB` RSS RAM.
- **2-Core Affinity + Dim CLAHE + 5 Synthetic Dictation Cycles (`scripts/stress_test.py`):** `16.0 FPS` avg, `30.62 ms` avg (`69.27 ms` p95) software pipeline latency, `7.5%` avg CPU, `304.9 MB` peak RSS (32 MB committed-page stub measured while resident), `+5.61 MB` flat delta across unload cycles 2–5.
- **2-Core Affinity + Dim CLAHE + 3 Real `faster-whisper tiny.en int8` Cycles (`scripts/stress_test.py --real-whisper`):** `11.7 FPS` avg during consecutive cold/warm model reloads, `18.35 ms` avg (`36.60 ms` p95) software pipeline latency, `17.0%` avg CPU, **`408.1 MB` peak resident RSS** (`< 800 MB` budget), `+50.58..+60.42 MB` post-unload runtime RSS delta (returning below baseline to `202.2 MB` on working-set trim).
- **Vosk Models (`en-us` vs `en-in`, 3-trial warmed-up medians):** `vosk-model-small-en-us-0.15` (`1271.0 ms` load, `63.9 ms` / 1s utterance, `+112.5 MB` RSS delta) vs `vosk-model-small-en-in-0.4` (`1019.4 ms` load, `60.4 ms` / 1s utterance, `+80.5 MB` RSS delta).

> **Latency & Accuracy Scope Note:** Software pipeline numbers above measure frame capture-to-injection in Python/C++ on synthetic frames (`< 100 ms`). Physical **motion-to-cursor hardware latency** (including webcam exposure/USB transport), **real-room lighting/blink stability**, and **live voice accuracy** remain **Validate** targets pending human tester sessions below.

### Multi-User Evaluation Table (Phase 6 Protocol: `scripts/eval_session.py`)
| Metric | Target | Tester 1 (Dev PC Bench) | Tester 2 | Tester 3 | Tester 4 | Tester 5 | Average |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Calibration Time** | `< 60 s` | `30.0 s` *(synthetic/cfg)* | *Pending* | *Pending* | *Pending* | *Pending* | — |
| **Active FPS** | `>= 15 FPS` | `29.5 FPS` | *Pending* | *Pending* | *Pending* | *Pending* | — |
| **Software Pipeline Latency** | `< 100 ms` | `18.35 ms` avg (`36.6 ms` p95, 2-core Whisper) | *Pending* | *Pending* | *Pending* | *Pending* | — |
| **Average CPU %** | `< 35%` | `5.8%` (cmd) / `17.0%` (2-core Whisper reloads) | *Pending* | *Pending* | *Pending* | *Pending* | — |
| **Peak RAM (Command / Dictation)** | `< 800 MB` | `276.0 MB` cmd / `408.1 MB` `tiny.en` loaded | *Pending* | *Pending* | *Pending* | *Pending* | — |
| **False Clicks / 10 min** | `<= 1` | `0` *(10-min synthetic blink/speech/jitter check)* | *Pending* | *Pending* | *Pending* | *Pending* | — |
| **Voice Command Accuracy** | `>= 95%` | *Live human test pending* | *Pending* | *Pending* | *Pending* | *Pending* | — |

Run a standardized 15-minute tester session and regenerate the Markdown table with:
```powershell
python scripts\eval_session.py --tester tester2 --hardware "Laptop specs"
python scripts\eval_session.py --summarize
```

---

## Known Limitations & Troubleshooting

- **Windows UIPI (Elevated / Admin Windows):** Windows silently blocks synthetic mouse and keyboard input on elevated windows (Task Manager, Admin PowerShell, UAC prompts) for OS security unless the executable is digitally signed and deployed with `uiAccess=true`.
- **Dim Lighting:** When mean frame luminance drops below `65`, Y-channel CLAHE activates automatically (`LOW LIGHT (BOOST ON)` shown on HUD when `< 35`). Ensure your monitor brightness illuminates your face.
- **Noisy Laptop Microphones:** Heavy fan noise degrades VAD/ASR accuracy; a basic headset or lapel microphone is recommended in noisy environments.
- **2-Minute Demo Script:** See [docs/demo_script.md](docs/demo_script.md) for the step-by-step recording guide.

---

## Packaging & Licensing

Build the portable Windows `--onedir` release package (`dist\HandsFreeControl-v1.0-win64.zip` and its matching `.sha256` checksum file):
```powershell
.\scripts\build_release.ps1
```
Verify archive integrity before distribution:
```powershell
Get-Content .\dist\HandsFreeControl-v1.0-win64.zip.sha256
(Get-FileHash .\dist\HandsFreeControl-v1.0-win64.zip -Algorithm SHA256).Hash.ToLowerInvariant()
```
See [LICENSE](LICENSE) (MIT) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for the complete license audit.
