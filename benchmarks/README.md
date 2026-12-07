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
2. Run 3 trials in a second terminal, overwriting the corresponding placeholder JSON:
   ```powershell
   .venv\Scripts\python.exe -m handsfree.main target-test --radius 16 --drag-trials 5 > benchmarks/target_test_hand_run1.json
   ```
   Do not set `"status": "pending_human_run"` once overwritten; the real CLI prints pure target/drag JSON metrics directly.
