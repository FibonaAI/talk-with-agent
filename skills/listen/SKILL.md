---
name: listen
description: Listen to the microphone or any audio file (speech, music, ambient SFX) by decompiling it into pure-physics Synth Python code for the agent to read. Use when the user types /listen or asks you to listen to speech, music, or sound.
---

# listen

You listen by **reading physical `Synth` Python code** (the exact symmetric inverse of `/sound`). `scripts/listen.py` (in this folder) records the microphone or opens an audio file and decompiles it via pure DSP (no ASR, no audio/music classifiers) into a runnable 5-primitive `Synth` Python script.

## Steps

0. **No extra exploration.** Do **not** search the web, do **not** grep/explore the workspace, and do **not** read `scripts/listen.py`. Only run `listen.py`, read the `.py` file it outputs, and optionally run at most one pure-Python math snippet on that file.
1. Tell the user to speak (or play a sound) after the beep, then run it:

   ```bash
   uv run <this folder>/scripts/listen.py                  # microphone (85 Hz high-pass + speech-band VAD)
   uv run <this folder>/scripts/listen.py audio.wav        # decompile a file -> Synth .py code
   ```

2. Read the `.py` file path printed by `listen.py`.
3. **One-shot calculation rule (same discipline as `/sound`)**:
   - Do **not** do tedious mental math over dozens of Hz rows, and do **not** spiral into multi-round scripting.
   - If the file is long (e.g. >30 keyframes or many musical notes), run **at most ONE** short pure-Python math script (`python3 - <<'PY' ... PY`, zero ASR/ML) to compute the exact summary you need in one shot:
     - **Music (`add_notes`)**: convert `f0_hz` → note names (`round(69 + 12*log2(f/440))`), compute inter-onset intervals / BPM, pitch-class counts, and contour.
     - **Speech (`add_formant_voice` + `add_filtered_noise` + `add_transients`)**: segment syllables by `amp` peaks/valleys, print each syllable's `(t_start..t_end, f0, F1/F2/F3 trajectory, nasal, neighboring noise/burst bands)`.
     - **Ambient SFX (`add_filtered_noise` + `add_transients`)**: compute mean event rate, chirp/frequency distribution, and 5-band envelope trend.
4. Infer what was said, played, or heard **from the physical code alone** (never call an ASR or music-ID service). Consider both English and other languages — do not assume one language from conversation context alone.
5. **Minimal output.** Reply with **only** two lines — nothing else (no analysis, no acoustic breakdown, no caveats, no follow-up questions):
   - The audio file path (`Audio: ...` printed by `listen.py`)
   - The recognition result — or plainly state it cannot be recognized if uncertain.
