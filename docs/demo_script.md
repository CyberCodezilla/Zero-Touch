# 2-Minute Demo Video Recording Guide (FR-6.5)

Target: 1080p or 720p, unedited 2-minute continuous recording on low-end hardware (e.g., Intel i5-7200U).

## Shot List (0:00 – 2:00)

1. **0:00 – 0:25 | Startup & Live Resource Telemetry**
   - Launch `HandsFreeControl.exe` (or `handsfree run`) with Windows Task Manager visible alongside the top-right HUD pill.
   - Highlight `< 35%` CPU and `< 800 MB` RAM while MediaPipe Face Landmarker + Silero VAD + Vosk are active.
2. **0:25 – 0:55 | Head Pointer, Eyebrow Click & Scroll**
   - Open a browser (`"open browser"`), aim cursor over a link, raise eyebrows to left-click, toggle scroll mode (`"scroll mode"` or smile), and scroll smoothly via head tilt.
3. **0:55 – 1:15 | Conflict Immunity: Speaking While Aiming**
   - Aim at a button and read a sentence aloud while the HUD displays `MOUTH LOCKED (SPEAKING)`.
   - Confirm zero accidental mouth-open drags or false clicks occur.
4. **1:15 – 1:40 | Voice Shortcuts & Lazy Dictation**
   - Say `"open notepad"`, `"start dictation"`, dictate a short 1–2 sentence note (`"Please review the offline build today."`), then say `"stop dictation"`.
   - Say `"copy"` / `"paste"` or demonstrate `"close window"` confirmation guard (`"cancel"` or `"confirm"`).
5. **1:40 – 2:00 | Emergency Stop & Safe Recovery**
   - Say `"sleep"` (or hold both eyes closed for `1.0 s`, or press `Ctrl+Shift+Q` kill switch) to prove instant stop and clean thread shutdown.
