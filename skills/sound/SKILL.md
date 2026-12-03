---
name: sound
description: Synthesize and play any sound out loud (speech in any language, singing, ambient SFX like rain/wind, drums, piano/music, or combined scenes) by writing a pure-physics Python script using the zero-preset Synth 5-primitive canvas. Use when the user types /sound or asks you to speak, sing, or play any sound.
---

# sound

Generate audio in **one single shell call** using the zero-preset 5-primitive canvas `Synth` (`scripts/sound.py` in this folder). **No external TTS, no recordings, no downloads.**

## Hard Rules (Read First)

1. **Zero exploration / zero web search.** Do **not** search the web, do **not** grep/explore the workspace, and do **not** read `scripts/` or `examples/`. Everything you need is in the API spec below — use your own acoustic and musical knowledge directly.
2. **One shell call only.** Write one self-contained Python script (keep clips to **1.0–5.0 s**) and pipe it straight into `sound.py`:

   ```bash
   uv run <this folder>/scripts/sound.py <<'PY'
   s = Synth(dur=1.2, polish="bigvgan")
   s.add_formant_voice(...)
   play(s)
   PY
   ```

   - `polish="bigvgan"`: use for **speech / singing**.
   - `polish="raw"`: use for **rain, wind, drums, piano/music, or pure SFX** (and when mixing `polish_bigvgan(v.y)` with `raw` SFX/music).

3. **Minimal output after playing.** Once `sound.py` succeeds, reply with **only** the saved `.wav` file path printed by `sound.py` (nothing else — no explanations, no caveats, no follow-up questions).

## Injected Runtime Namespace (No Imports Needed Unless Using `scipy`)

- `Synth(dur, polish, seed=42)` — 24 kHz linear-superposition canvas (`s.y`). `polish` must be `"bigvgan"` or `"raw"`.
- `play(s, polish=None)` — renders `s` (or a 1D 24 kHz `np.ndarray`), saves WAV, plays through speakers.
- `polish_bigvgan(wave)` — polishes a 1D 24 kHz voice waveform via BigVGAN-v2 (use when mixing voice + `raw` rain/music before `play(mix, polish="raw")`).
- `pchip(x, pts)` — monotone cubic interpolation. `SR = 24000`, `np`.

## The 5 Pure-Physics Primitives (All Parameters Explicit)

1. **`s.add_formant_voice(keyframes, bw, tilt_hz, breath, nasal_hz=None, nasal_bw=None)`**
   - Periodic harmonic source × `N` cascaded complex resonator poles (`N = len(bw)`).
   - `keyframes`: strictly increasing `t_s`, rows `[t_s, f0_hz, amp, Fc_1, ..., Fc_N, nasal_mix]`.
   - Pass `nasal_hz` and `nasal_bw` if any row has `nasal_mix > 0`.
   - Quick reference: adult male `f0≈95–130`, `bw=[58,86,132,200,280]`, `tilt_hz=1100`; female/child scale formants `1.18–1.25×`, keep `F1 > f0`.
2. **`s.add_filtered_noise(keyframes, bands)`**
   - White noise shaped by `bands=[(lo_hz, hi_hz), ...]`; `keyframes`: `[t_s, gain_0, gain_1, ...]`.
3. **`s.add_transients(events)`**
   - Damped chirped sinusoid + bandpass burst; `events`: `[t_s, dur_s, f_hz, chirp, decay_modal, amp_modal, band_lo_hz, band_hi_hz, amp_burst, decay_burst]`.
   - Great for stop bursts, raindrops (`chirp>0`), kicks (`f=110, chirp=-3.2`), rims, hi-hats (`amp_modal=0, 6500–11500 Hz`).
4. **`s.add_notes(notes, B, strike, bright, decay, detune_cents, thump, gain=1.0)`**
   - Stiff-string / modal polyphony; `notes`: `[t_s, f0_hz, dur_hold_s, vel, sustain_0_or_1]` (`hz = 440 * 2**((midi-69)/12)`).
   - Reference string constants: piano `B=4e-5, strike=0.135, bright=1.18, decay=1.0, detune_cents=0.9, thump=0.14`.
5. **`s.apply_reverb(rt60, wet, damping_hz)`**
   - Space reverb applied in-place to `s.y` (e.g. room `rt60=0.45, wet=0.16, damping_hz=3000`).
