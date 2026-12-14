# Agent Sprint Engineering Log

All file references below use repository-relative paths. Every change follows [Antigravity Agent Guide](https://antigravity.google/docs/models/) sprint invariants (thread-only, offline runtime, `HF_HUB_OFFLINE=1`, `FakeInputBackend` in tests, zero behavior changes without benchmark evidence).

---

## Hardware & Environment Baseline (`v1.0-baseline`)

| Field | Baseline Value |
| :--- | :--- |
| **Git Tag / Commit** | `v1.0-baseline` (`cf2fc7b`) |
| **CPU** | `Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz` (`2` physical / `4` logical cores) |
| **System Memory** | `7.88 GB` |
| **OS** | `Microsoft Windows 10 Pro (10.0.19045, Build 19045)` (`Windows-10-10.0.19045-SP0`) |
| **Power Plan** | `Power Scheme GUID: 4fe47c77-0656-4692-ada6-d0a8aed91bc7 (My Custom Plan 1)` |
| **Python & Env** | `Python 3.12.6`, `64` frozen packages in `benchmarks/baseline_v1.0.json` (`HF_HUB_OFFLINE=1`) |

---

## WS0: Test Guard & Baseline (`ws0-test-guard`)

### Decisions & Scope
1. **Untouched Baseline Freeze First:** Created `.gitignore` exclusions for local calibration YAMLs (`configs/calibration.yaml`, `profiles/user_calibrated.yaml`) while keeping `benchmarks/` tracked, committed initial baseline on `main`, and tagged `v1.0-baseline` before editing any source or test files.
2. **Code Audit Grep (`SetCursorPos|SendInput|mouse_event|keybd_event|SetForegroundWindow|AttachThreadInput|SetWindowsHookEx|GlobalHotKeys|keyboard.Listener|cv2.VideoCapture|InputStream`):**
   - `src/handsfree/audio/mic.py:31,53` — `sd.InputStream`
   - `src/handsfree/platform/app_indexer.py:332,335,338,342` — `user32.AttachThreadInput`, `user32.SetForegroundWindow` (inside `WindowsAppIndexer.focus_window`)
   - `src/handsfree/platform/hotkeys.py:38,44` — `keyboard.GlobalHotKeys`
   - `src/handsfree/vision/camera.py:137,142,144,147,150,152` — `cv2.VideoCapture`
   - `src/handsfree/app.py:47,91` & `src/handsfree/platform/input_injector.py:85` — `PynputInputInjector` (`mouse.Controller` / `keyboard.Controller`)
   - Zero occurrences across `tests/` and `scripts/`; `tests/test_tutorial_and_hand_cursor.py` previously constructed `HandsFreeApp(...)` without injecting `FakeInputBackend`.
3. **Strict Test Isolation (`tests/conftest.py` & `pyproject.toml`):**
   - Registered `hardware` marker exclusively in `pyproject.toml` with `addopts = "-v --strict-markers"`; `tests/conftest.py` skips `@pytest.mark.hardware` unless `--run-hardware` or `HANDSFREE_RUN_HARDWARE=1` is supplied.
   - Enabled `HF_HUB_OFFLINE=1` session-wide in `tests/conftest.py`.
   - Added autouse `guard_real_input_and_hardware` blocking `PynputInputInjector.__init__`, `pynput.keyboard.Listener`, `pynput.keyboard.GlobalHotKeys`, `pynput.mouse.Listener`, `GlobalHotkeyManager.start`, `WindowsAppIndexer.focus_window`, `cv2.VideoCapture`, `WebcamCapture.start`, `sounddevice.InputStream`, and `MicrophoneStream.start` unless `HANDSFREE_ALLOW_REAL_INPUT=1`.
   - Added autouse `guard_outbound_sockets` blocking non-loopback `socket.socket.connect`, `connect_ex`, `socket.create_connection`, and `socket.getaddrinfo` while permitting localhost / loopback addresses.
   - Added trailing keyword-only `*, input_backend: InputBackend | None = None` to `HandsFreeApp.__init__` in `src/handsfree/app.py` (no behavior change; default `None` builds `PynputInputInjector()`) and updated `tests/test_tutorial_and_hand_cursor.py` to pass `input_backend=fake`.
   - Added `tests/test_ws0_guards.py` covering default real-input block, keyword-only signature enforcement, opt-out default `HandsFreeApp` path with stubbed `pynput`, camera/mic/hotkey/focus guards, RFC 5737 `192.0.2.1` + DNS blocking vs loopback allow, `HF_HUB_OFFLINE=1`, and subprocess `--strict-markers` `@pytest.mark.hardware` skip verification.

### Measured Pre-Change Baselines (`benchmarks/baseline_v1.0.json`, 1 discarded warm-up + 3 trials)

| Benchmark Workload | Key Metric | Median (Min .. Max) |
| :--- | :--- | :--- |
| **`run_benchmarks.py` — `phase1_paced_30fps_no_voice`** | FPS / RAM / CPU | `29.5` FPS (`27.8 .. 29.6`) · `147.0 MB` (`146.7 .. 147.1`) · `5.0%` CPU (`3.5 .. 7.2%`) |
| **`run_benchmarks.py` — `paced_30fps_active_all_cores`** | FPS / MP ms / RAM / CPU | `29.3` FPS (`29.3 .. 29.4`) · `5.00 ms` (`3.76 .. 5.47`) · `276.7 MB` (`276.0 .. 277.0`) · `5.8%` CPU (`5.4 .. 6.5%`) |
| **`run_benchmarks.py` — `unpaced_throttled_2_cores_dim_clahe`** | FPS / Frame ms / RAM | `80.0` FPS (`76.3 .. 130.6`) · `12.51 ms` (`7.66 .. 13.11`) · `279.5 MB` (`279.2 .. 280.6`) |
| **`stress_test.py --two-cores --dim-lighting --dictation-cycles 5 --duration-sec 15 --real-whisper`** | Cycles / Avg FPS / Avg e2e / p95 e2e / Peak RAM | `5.0` cycles · `11.1` FPS (`7.6 .. 11.3`) · `9.93 ms` (`8.72 .. 19.83`) · `16.61 ms` (`13.53 .. 65.90`) · **`419.2 MB`** (`418.7 .. 420.2`) |
| **`voice_mode_rss` (`voice_control` + Vosk + warm `tiny.en`)** | Resident RSS RAM | **`339.42 MB`** (`338.77 .. 340.94`) |
| **Test Suite (`v1.0-baseline` -> post-WS0)** | `pytest` pass count | `73 passed` (`v1.0-baseline`) -> **`80 passed`** (`0` failed, `0` skipped, `--strict-markers`) |

### Operator Handoff Before WS2
- Placeholder target-test files created at:
  - `benchmarks/target_test_hand_run1.json`, `benchmarks/target_test_hand_run2.json`, `benchmarks/target_test_hand_run3.json`
  - `benchmarks/target_test_face_run1.json`, `benchmarks/target_test_face_run2.json`, `benchmarks/target_test_face_run3.json`
- See `benchmarks/README.md` for instructions to record the 6 human target-test runs before WS2 begins.

---

### Operator Handoff Before WS2
- Placeholder target-test files created at:
  - `benchmarks/target_test_hand_run1.json`, `benchmarks/target_test_hand_run2.json`, `benchmarks/target_test_hand_run3.json`
  - `benchmarks/target_test_face_run1.json`, `benchmarks/target_test_face_run2.json`, `benchmarks/target_test_face_run3.json`
- See `benchmarks/README.md` for instructions to record the 6 human target-test runs before WS2 begins.

---

## Hand Pinch Mapping Upgrade (`ws2-hand-pinch`)

### Decisions & Scope
- Switched default hand clicking from Z-depth/wrist curl flexing to unambiguous 2D tip-to-tip contact behind `hand.gesture_scheme: pinch_click` (`profiles/hand_control.yaml`, `configs/default.yaml`; legacy `curl_tap` retained via config flag).
  - **Thumb + Index Pinch (`pinch_distance`):** Immediate 1st `left_click` (`hand.click_hold_ms: 55`, `double_tap_mode: immediate_second_click`); a quick 2nd pinch within `double_tap_window_ms` (`320 ms`) snaps to Tap 1's coordinates (`<= 45 px` move tolerance) for crisp OS double-click.
  - **Thumb + Middle Pinch Hold (`middle_pinch_distance`):** Enters `drag_toggle` (`mouse_down("left")`) after `hold_ms` (`100 ms`), unlatches immediately to track the hand smoothly, and releases cleanly on unpinch with a `180 ms` post-drag index/ring click suppression lock.
  - **Thumb + Ring Pinch (`ring_pinch_distance`, `lms[16]`):** Fires `right_click` (`hold_ms = 70 ms`, `cooldown_ms = 320 ms`).
- **Onset Cursor Latch (`hand.rewind_ms: 100.0`):** Wired `CursorRingBuffer.latch()` + `_double_pinch_anchor()` inside `src/handsfree/arbiter/engine.py` and `src/handsfree/vision/filters.py` so finger closure jitter never pulls the cursor off targets.
- Updated `src/handsfree/app.py` (`_on_hand_result` skip target update while latched, sticky tutorial click/drop label feedback) and `src/handsfree/ui/tutorial.py` (`ring_xy`, live index & middle pinch readouts, updated gesture instructions).

### Files Touched & Tests Added
- `src/handsfree/config.py`, `configs/default.yaml`, `profiles/hand_control.yaml`
- `src/handsfree/vision/hand_tracker.py`, `src/handsfree/vision/filters.py`, `src/handsfree/vision/gestures.py`
- `src/handsfree/arbiter/engine.py`, `src/handsfree/app.py`, `src/handsfree/ui/tutorial.py`
- `tests/test_tutorial_and_hand_cursor.py`: added `test_pinch_click_scheme_index_click_double_middle_hold_drag_and_ring_right` and `test_pinch_onset_cursor_latch_rewinds_pre_pinch_drift`; updated `test_tutorial_sandbox_isolates_os_input_and_updates_virtual_cursor`; verified `curl_tap` backward compatibility.
- `tests/test_config.py`: added `hand.gesture_scheme` and `hand` pinch hysteresis validation checks.

### Benchmarks vs `v1.0-baseline` (`scripts/run_benchmarks.py`, `HF_HUB_OFFLINE=1`)
- `phase1_paced_30fps_no_voice`: `29.5` FPS (`29.5` baseline), `3.9%` CPU (`5.0%` baseline), `147.1 MB` RSS (`147.0 MB` baseline).
- `paced_30fps_active_all_cores`: `29.4` FPS (`29.3` baseline), `4.88 ms` MP (`5.00 ms` baseline), `3.5%` CPU (`5.8%` baseline), `276.8 MB` RSS (`276.7 MB` baseline).
- `unpaced_throttled_2_cores_dim_clahe`: `120.7` FPS (`80.0` baseline), `8.28 ms` frame (`12.51 ms` baseline), `280.0 MB` RSS (`279.5 MB` baseline).
- `pytest -v` (`--strict-markers`): **`82 passed`** (`0` failed, `0` skipped).

---

## CPU & RAM Optimizations (`ws3-perf-optimizations`)

### Root Causes Profiled Before Changes
- Idle/paused `_cursor_loop` burned **`3.70%` system CPU (`14.8%` of 1 logical core)** via permanent `245 Hz` wakeups + `time.sleep(0)` spin and permanent `winmm.timeBeginPeriod(1)`.
- `CursorHaloOverlay` polled `4 ms` (`250 Hz`) continuously and `TutorialWindow` polled `5 ms` rebuilding PIL/PhotoImage frames even when unchanged or in `voice` mode.
- `profiles/hand_control.yaml` opened camera at `1280x720` (4x pixels resized every frame) with `idle_fps: 30` (adaptive throttling off).
- `_audio_worker_loop` walked COM UIA & `EnumWindows` every `0.75 s` unconditionally.

### Changes Implemented
- **Event-Driven Adaptive Pump (`src/handsfree/platform/windows_dpi.py`, `src/handsfree/app.py`):**
  - Added `get_display_refresh_hz()` (`EnumDisplaySettingsW`), `compute_adaptive_pump_hz()` (`clamp(2 * refresh, 90, cap_hz)` = `120 Hz` on `60 Hz` displays), matched `set_high_resolution_timer()` ref-guard, and `trim_working_set()` (`SetProcessWorkingSetSize`).
  - `_cursor_loop()` sleeps cleanly on `_cursor_wake_event.wait(0.5)` whenever paused, sandboxed, in `voice` mode, latched, or settled `< 0.25 px` (`150 ms` settle window), releasing `timeBeginPeriod(1)` after `2.0 s` idle and removing the `time.sleep(0)` busy spin.
- **UI & Pipeline Efficiency (`src/handsfree/ui/hud.py`, `src/handsfree/ui/tutorial.py`, `profiles/hand_control.yaml`, `profiles/hand_lite.yaml`):**
  - Added `ui.halo_mode` (`full | click_only | off`), `8 ms` active -> `60 ms` idle -> `200 ms` voice halo polling.
  - Added `frame_seq` caching and Voice-card equality caching in `TutorialWindow` plus buffer clearing on close (`_latest_frame_bgr = None`, `_cam_photo = None`).
  - Switched `profiles/hand_control.yaml` to `640x360` direct wide capture (`4x` fewer pixels) + `idle_fps: 10`; gated `_refresh_live_audio_context` on `_get_foreground_hwnd_win32()` HWND changes (`4.0 s` refresh cooldown on same window).
  - Lowered `AudioConfig.dictation_cpu_threads` to `1` and called `trim_working_set()` on model unload; added pure-hand `profiles/hand_lite.yaml` (`audio.enabled: false`).

### Measured Results (`scripts/run_benchmarks.py`, `HF_HUB_OFFLINE=1`)
- **Idle/Paused `_cursor_loop` CPU:** `3.70%` system (`14.8%` of 1 core) -> **`0.00%`** (`0.0%` of 1 core).
- **`hand_lite` Resident RSS (with `HandLandmarker` loaded):** **`145.5 MB`** (vs `270.3 MB` with Vosk loaded, `374.6 MB` with Whisper loaded).
- **`run_benchmarks.py` (`paced_30fps_active_all_cores`):** `29.5` FPS (`29.3` baseline), `4.58 ms` MP (`5.00 ms` baseline), **`5.0%` CPU** (`5.8%` baseline), `275.8 MB` RSS (`276.7 MB` baseline).
- **Tests (`tests/test_perf_optimizations.py` added):** **`87 passed`** (`0` failed, `0` skipped, `--strict-markers`).


