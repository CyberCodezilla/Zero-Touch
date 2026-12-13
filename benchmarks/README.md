# Benchmarks & Baseline Records

All paths inside this directory use repository-relative references and contain no runtime logs, captured images, or audio.

## Files

- `baseline_v1.0.json`: Reproducible v1.0 baseline captured directly on untouched Git tag `v1.0-baseline` (`HF_HUB_OFFLINE=1`; 1 discarded warm-up run followed by 3 measured runs reporting `median`, `min`, and `max`). Covers:
  - `run_benchmarks.py` across all 5 synthetic Vision + VAD + Vosk scenarios
  - `stress_test.py --two-cores --dim-lighting --dictation-cycles 5 --duration-sec 15 --real-whisper`
  - `voice_control` mode resident RAM (`SileroVadONNX` + open-vocab `vosk-model-small-en-us-0.15` + warmed `faster-whisper tiny.en int8`)
- `target_test_hand_run{1,2,3}.json` & `target_test_face_run{1,2,3}.json`: Placeholder templates waiting for **3 human-operated runs in Hand mode (`hand_control`)** and **3 runs in Face mode (`default`)** before WS2 begins.

## Recording Human `target-test` Baselines (Before WS2)

1. Start Hands-Free Desktop Control in one terminal (disable tutorial so the cursor drives the benchmark window):
   ```powershell
   .venv\Scripts\python.exe -m handsfree.main run --profile hand_control --no-tutorial
   ```
   *(Repeat with `--profile default --no-tutorial` for Face mode runs.)*
2. Run the command below three times per route, changing `hand` to `face` for the face profile. Each attempt writes a new JSON file and prints its path. Escape or close the window to record an incomplete run.

   ```powershell
   .venv\Scripts\python.exe -m handsfree.main target-test --radius 16 --drag-trials 5 --output-dir benchmarks/trials/hand
   ```

3. Keep all attempts, including aborted trials. Record observed accidental actions and participant-reported fatigue alongside the run ID. The click task measures misses at the target. Only the participant or observer can identify an unintended action.

Generate the target summary with `.venv\Scripts\python.exe scripts/eval_session.py --target-trials benchmarks/trials`. Each row links misses and failed drops to its run ID.

## Frozen build for the six human baseline trials

The local distribution is `dist/zero-touch-human-baseline/HandsFreeControl-human-baseline.zip`. Its SHA-256 is `c5b4613d777bf47519df531115b48c61d9b9b9bbe9decbe27bbc25e2731cbaa4`. Keep the archive outside disposable build directories if cleaning this checkout. It contains the executable, its runtime, models and profiles. The source snapshot, base commit, working tree status and environment inventory are beside the archive. The base commit alone omits the recorder changes.

From two PowerShell terminals in the repository root, run the following. The unpacked copy supplied beside the ZIP is ready to use. When restoring from the ZIP, extract its entire HandsFreeControl directory and point both commands to that executable.

Terminal one, for the hand route:

```powershell
& ".\dist\zero-touch-human-baseline\packaged\HandsFreeControl\HandsFreeControl.exe" run --profile hand_control --no-tutorial
```

Terminal two, once per attempt:

```powershell
& ".\dist\zero-touch-human-baseline\packaged\HandsFreeControl\HandsFreeControl.exe" target-test --targets 20 --radius 16 --drag-trials 5 --output-dir benchmarks/trials/hand
```

Complete three hand trials. Exit the controller using the tray, restart terminal one's command with `--profile default`, and repeat terminal two's command three times with `--output-dir benchmarks/trials/face`. Keep aborted attempts too. Record fatigue and accidental actions alongside the printed run ID.

## Manual Windows drag recovery check

Use the development checkout for this check. Close any running baseline controller. Open an empty Notepad window, restore it to a movable size, and start the controller from the repository root:

```powershell
.\.venv\Scripts\python.exe -m handsfree.main run --profile hand_control --no-tutorial --no-voice
```

1. Aim at the Notepad title bar, hold thumb and middle finger together, and move until the window follows.
2. While holding the pinch, unplug the USB camera. Check that the HUD says paused. Move the physical mouse without pressing a button. The pointer should move independently of the window.
3. Reconnect the camera with the pinch held. Press Ctrl+Shift+P. The controller should stay paused and moving your hand should neither move the pointer nor click.
4. Open your hand with thumb separated from index, middle and ring fingers. Wait for the HUD to report a neutral pose. Move your open hand before resuming and check that the pointer stays still.
5. With the open hand visible, press Ctrl+Shift+P. Verify that pointing works again and that the window stays put until you deliberately begin a new drag.
6. Repeat steps 1-5 by moving your hand out of view and bringing it back. Record this check separately from the six baseline trials.
