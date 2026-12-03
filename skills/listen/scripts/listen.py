# /// script
# requires-python = ">=3.12"
# dependencies = ["librosa>=1.0", "numpy>=2.5", "praat-parselmouth>=0.4.7", "scipy>=1.18", "sounddevice>=0.5.6", "soundfile>=0.14"]
# ///
"""listen: microphone (or sound file) -> pure-physics Synth Python code for an agent to read.

    uv run skills/listen/scripts/listen.py              # beeps, records mic, prints Synth .py path
    uv run skills/listen/scripts/listen.py audio.wav    # decompile a file -> runnable Synth .py code

Performs ZERO speech recognition (no ASR) and ZERO audio/music classification models.
Uses pure signal analysis (Praat F0/formants, 5-band noise, spectral-flux transients, CQT note onsets)
to decompile audio into the exact same 5-primitive `Synth` code used by `/sound`.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import parselmouth
import sounddevice as sd
import soundfile as sf
from scipy.signal import butter, find_peaks, sosfilt

SR_REC = 16000
SR_WORK = 24000
BLOCK = SR_REC // 10  # 100 ms
WAIT, PAUSE, MAX_SPEECH = 6.0, 0.8, 5.0

NOISE_BANDS: list[tuple[float, float]] = [
    (120.0, 1000.0),
    (900.0, 2600.0),
    (2200.0, 4800.0),
    (4400.0, 8200.0),
    (7600.0, 11800.0),
]


def _highpass(wave: np.ndarray, sr: int, cutoff: float) -> np.ndarray:
    sos = butter(3, cutoff, btype="highpass", fs=sr, output="sos")
    return sosfilt(sos, wave.astype(np.float64)).astype(np.float32)


def _beep(freq: float, dur: float = 0.14) -> None:
    sr = SR_WORK
    t = np.arange(round(sr * dur), dtype=np.float32) / sr
    env = np.minimum(1.0, np.minimum(t / 0.01, (dur - t) / 0.015))
    tone = (0.25 * env * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    pad_pre = np.zeros(round(sr * 0.04), dtype=np.float32)
    pad_post = np.zeros(round(sr * 0.16), dtype=np.float32)
    sd.play(np.concatenate([pad_pre, tone, pad_post]), sr, blocking=True)


def record(max_sec: float = MAX_SPEECH) -> np.ndarray:
    """Wait for live mic frames (handles Bluetooth HFP warmup), beep (880 Hz), record up to max_sec, then end-beep (660 Hz)."""
    bp_sos = butter(3, [250.0, 3500.0], btype="bandpass", fs=SR_REC, output="sos")
    blocks: list[np.ndarray] = []
    max_speech_blocks = max(10, round(max_sec * 10))
    wait_blocks = round(WAIT * 10)
    pause_blocks = round(PAUSE * 10)
    with sd.InputStream(samplerate=SR_REC, channels=1, dtype="float32") as mic:
        # Wait until the audio hardware/Bluetooth HFP actually delivers non-zero samples (up to 3 s)
        for _ in range(30):
            if float(np.abs(mic.read(BLOCK)[0]).max()) > 1e-5:
                break
        _ = mic.read(BLOCK * 2)  # 200 ms AGC settle on live audio
        room = sosfilt(bp_sos, mic.read(BLOCK * 3)[0][:, 0])
        loud = max(3.2 * float(np.sqrt(np.mean(room**2))), 0.004)
        _beep(880.0)
        if mic.read_available > 0:
            _ = mic.read(mic.read_available)  # drain frames buffered during beep
        _ = mic.read(BLOCK)  # flush residual beep echo
        first_speech: int | None = None
        last_speech: int | None = None
        while True:
            if first_speech is None and len(blocks) >= wait_blocks:
                break
            if first_speech is not None and len(blocks) - first_speech >= max_speech_blocks:
                break
            blk = mic.read(BLOCK)[0][:, 0]
            blocks.append(blk)
            if float(np.sqrt(np.mean(sosfilt(bp_sos, blk) ** 2))) > loud:
                if first_speech is None:
                    first_speech = max(0, len(blocks) - 2)
                last_speech = len(blocks)
            elif last_speech is not None and len(blocks) - last_speech >= pause_blocks:
                break
    _beep(660.0)

    wave = np.concatenate(blocks)
    if np.abs(wave).max() < 1e-4:
        sys.exit("Recorded only silence: the terminal may not have permission to use the microphone.")
    if last_speech is None or first_speech is None:
        sys.exit(f"Heard no speech in {WAIT:.0f} s.")
    end_idx = min(len(wave), (last_speech + 2) * BLOCK, first_speech * BLOCK + round(max_sec * SR_REC))
    trimmed = wave[first_speech * BLOCK : end_idx]
    y = _highpass(trimmed, SR_REC, 85.0)
    return y * (0.9 / (float(np.abs(y).max()) + 1e-9))  # loud enough to replay the saved WAV


def _band_energies(stft_mag: np.ndarray, freqs: np.ndarray, pct: float) -> np.ndarray:
    """Normalized 5-band RMS energy [5, T] from an already-computed STFT magnitude."""
    masks = [(freqs >= lo) & (freqs <= hi) for lo, hi in NOISE_BANDS]
    band_e = np.stack([np.sqrt(np.mean(stft_mag[m] ** 2, axis=0)) for m in masks], axis=0)
    return band_e / (float(np.percentile(band_e, pct)) + 1e-6)


def _emit(lines: list[str], comment: str, head: str, rows: list[list[float]], tail: list[str]) -> None:
    lines.append(comment)
    lines.append(head)
    for r in rows:
        lines.append(f"    {r},")
    lines.extend(tail)
    lines.append("")


def _extract_transients(y: np.ndarray, sr: int) -> list[list[float]]:
    """Pure DSP transient burst / modal bubble extractor."""
    hp = sosfilt(butter(2, 900.0, btype="highpass", fs=sr, output="sos"), y)
    hop_d = 64
    z = np.abs(librosa.stft(hp.astype(np.float32), n_fft=256, hop_length=hop_d))
    flux = np.maximum(0.0, np.diff(np.log1p(10.0 * z), axis=1, prepend=0.0)).mean(axis=0)
    novelty = np.maximum(0.0, flux - np.convolve(flux, np.ones(15) / 15.0, mode="same") * 1.25)
    peaks, props = find_peaks(novelty, distance=int(0.035 * sr / hop_d), prominence=float(np.std(novelty) * 1.1))
    if len(peaks) > 45:
        peaks = np.sort(peaks[np.argsort(props["prominences"])[::-1][:45]])

    bg_med = np.median(np.abs(librosa.stft(y, n_fft=512, hop_length=128)), axis=1)
    freqs_loc = np.fft.rfftfreq(512, d=1.0 / sr)
    win512 = np.hanning(512)
    win256 = np.hanning(256)
    f256 = np.fft.rfftfreq(256, d=1.0 / sr)
    mask_m = (freqs_loc >= 450.0) & (freqs_loc <= 4800.0)
    m_hi = freqs_loc >= 500.0
    f_sub = freqs_loc[m_hi]
    events: list[list[float]] = []

    for pk in peaks:
        t_s = float(pk * hop_d / sr)
        idx = round(t_s * sr)
        seg = y[idx : idx + 512]
        if len(seg) < 512:
            continue
        sp = np.maximum(0.0, np.abs(np.fft.rfft(seg * win512)) - bg_med)
        sp_m = sp[mask_m]
        peak_i = int(np.argmax(sp_m))
        f_peak = float(freqs_loc[mask_m][peak_i])
        tonality = float(sp_m[peak_i] / (np.mean(sp_m) + 1e-6))

        amp_tot = float(np.sqrt(np.mean(seg**2)))
        amp_m = round(amp_tot * 0.6, 3) if tonality > 5.5 else 0.0
        chirp = 0.0
        if amp_m > 0.0 and idx + 768 <= len(y):
            sp1 = np.abs(np.fft.rfft(y[idx : idx + 256] * win256))
            sp2 = np.abs(np.fft.rfft(y[idx + 256 : idx + 512] * win256))
            m2 = (f256 >= max(400.0, f_peak * 0.7)) & (f256 <= min(5500.0, f_peak * 1.5))
            if np.any(m2):
                f1 = float(f256[m2][np.argmax(sp1[m2])])
                f2 = float(f256[m2][np.argmax(sp2[m2])])
                chirp = round(float(np.clip((f2 - f1) / max(f1 * 0.011, 1.0), -3.0, 6.0)), 2)

        cdf = np.cumsum(sp[m_hi] ** 2)
        if cdf[-1] > 1e-9:
            cdf /= cdf[-1]
            b_lo = round(float(f_sub[np.searchsorted(cdf, 0.20)]))
            b_hi = round(float(f_sub[np.searchsorted(cdf, 0.85)]))
        else:
            b_lo, b_hi = 1000, 4500
        if b_hi <= b_lo + 400:
            b_hi = min(round(sr * 0.46), b_lo + 1200)

        events.append(
            [
                round(t_s, 3),
                0.045,
                round(f_peak) if amp_m > 0 else 0,
                chirp,
                85.0 if amp_m > 0 else 0.0,
                amp_m,
                b_lo,
                b_hi,
                round(amp_tot * 0.5, 3),
                170.0,
            ]
        )
    return events


def _extract_voice_and_noise(
    y: np.ndarray,
    sr: int,
    snd: parselmouth.Sound,
    pitch: parselmouth.Pitch,
    stft_mag: np.ndarray,
    freqs: np.ndarray,
    stft_times: np.ndarray,
) -> tuple[list[list[float]], list[list[float]], list[list[float]]]:
    """Extract formant keyframes, 5-band non-harmonic noise, and stop/click bursts reusing precomputed STFT & Praat."""
    dur = len(y) / sr
    times = np.arange(0.0, dur + 1e-6, 0.035)
    formant = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5400.0)

    flat_t = librosa.feature.spectral_flatness(S=stft_mag)[0]
    rms_t = librosa.feature.rms(S=stft_mag, frame_length=1024)[0]
    rms_scale = float(np.percentile(rms_t, 98)) + 1e-6
    band_norm = _band_energies(stft_mag, freqs, pct=99.0)

    nas_lo = (freqs >= 150.0) & (freqs <= 400.0)
    nas_hi = (freqs >= 600.0) & (freqs <= 3500.0)
    bounds = [(200.0, 1050.0), (620.0, 2800.0), (1550.0, 3600.0), (2700.0, 4600.0)]
    defaults = [500.0, 1500.0, 2500.0, 3500.0]

    voice_rows: list[list[float]] = []
    noise_rows: list[list[float]] = []
    for t in times:
        ti = int(np.argmin(np.abs(stft_times - t)))
        amp = float(np.clip(rms_t[ti] / rms_scale, 0.0, 1.2))
        pv = pitch.get_value_at_time(float(t))
        f0 = float(pv) if (pv and np.isfinite(pv) and 65.0 <= pv <= 480.0) else 0.0

        if f0 > 0 and amp >= 0.05:
            fvals = []
            for j, (lo, hi) in enumerate(bounds):
                fv = formant.get_value_at_time(j + 1, float(t))
                fvals.append(round(float(fv)) if (fv and np.isfinite(fv) and lo <= fv <= hi) else round(defaults[j]))
            for j in range(1, 4):
                if fvals[j] <= fvals[j - 1] + 120:
                    fvals[j] = fvals[j - 1] + 250
            e_lo = float(np.mean(stft_mag[nas_lo, ti]))
            e_hi = float(np.mean(stft_mag[nas_hi, ti])) + 1e-6
            nasal = (
                round(float(np.clip((e_lo / e_hi - 5.5) / 6.0, 0.0, 0.95)), 2)
                if (fvals[0] < 360 and amp < 0.58)
                else 0.0
            )
            voice_rows.append([round(float(t), 3), round(f0), round(amp, 2), *fvals, nasal])
        else:
            voice_rows.append([round(float(t), 3), 0, 0.0, 0, 0, 0, 0, 0.0])

        is_noisy = (f0 == 0 and amp >= 0.03) or (float(flat_t[ti]) > 0.06)
        b_vals = [round(float(band_norm[b, ti]), 2) if is_noisy else 0.0 for b in range(5)]
        if any(v >= 0.05 for v in b_vals):
            noise_rows.append([round(float(t), 3), *b_vals])

    compact_v: list[list[float]] = []
    for i, row in enumerate(voice_rows):
        if row[2] > 0.0:
            compact_v.append(row)
        else:
            prev_on = i > 0 and voice_rows[i - 1][2] > 0.0
            next_on = i + 1 < len(voice_rows) and voice_rows[i + 1][2] > 0.0
            if prev_on or next_on:
                ref = voice_rows[i - 1] if prev_on else voice_rows[i + 1]
                compact_v.append([row[0], ref[1], 0.0, ref[3], ref[4], ref[5], ref[6], 0.0])

    transients = []
    for ev in _extract_transients(y, sr):
        ti_prev = int(np.argmin(np.abs(stft_times - max(0.0, ev[0] - 0.025))))
        ti_now = int(np.argmin(np.abs(stft_times - ev[0])))
        if (rms_t[ti_prev] / rms_scale) < 0.25 or float(flat_t[ti_now]) > 0.05:
            transients.append(ev)
    return compact_v, noise_rows, transients


def _extract_music_notes(cqt: np.ndarray, sr: int) -> list[list[float]]:
    """Pure DSP log-CQT spectral-flux note extractor reusing the already-computed CQT."""
    hop = 256
    log_cqt = np.log1p(25.0 * cqt / (float(np.percentile(cqt, 99.5)) + 1e-6))
    flux = np.maximum(0.0, np.diff(log_cqt[24:, :], axis=1, prepend=log_cqt[24:, :1])).mean(axis=0)
    novelty = np.maximum(0.0, flux - np.convolve(flux, np.ones(11) / 11.0, mode="same") * 0.85)
    onset_frames, _ = find_peaks(novelty, distance=6, prominence=float(np.std(novelty) * 0.65))
    if len(onset_frames) == 0:
        return []

    global_peak = float(np.percentile(log_cqt, 99.5)) + 1e-6
    notes: list[list[float]] = []
    for idx_i, fr in enumerate(onset_frames[:180]):
        t_s = float(fr * hop / sr)
        next_fr = int(onset_frames[idx_i + 1]) if idx_i + 1 < len(onset_frames) else cqt.shape[1]
        win_end = min(cqt.shape[1], fr + 4)
        if win_end <= fr:
            continue
        cur_spec = log_cqt[:, fr:win_end].max(axis=1)
        prev_spec = log_cqt[:, max(0, fr - 2) : fr].mean(axis=1) if fr >= 2 else np.zeros_like(cur_spec)
        delta_spec = np.maximum(0.0, cur_spec - 0.72 * prev_spec)

        picked: list[int] = []
        if float(delta_spec[24:].max()) > 0.16 * global_peak:
            b_mel = 24 + int(np.argmax(delta_spec[24:]))
            if b_mel >= 36 and delta_spec[b_mel - 12] > 0.75 * delta_spec[b_mel]:
                b_mel -= 12
            picked.append(b_mel)
        if float(delta_spec[:24].max()) > 0.28 * global_peak:
            picked.append(int(np.argmax(delta_spec[:24])))

        hold_s = round(float(np.clip((next_fr - fr) * hop / sr, 0.06, 1.5)), 3)
        for b in sorted(set(picked)):
            f0_hz = round(float(440.0 * (2.0 ** (((36 + b) - 69) / 12.0))), 1)
            vel = round(float(np.clip(delta_spec[b] / global_peak, 0.2, 1.0)), 2)
            notes.append([round(t_s, 3), f0_hz, hold_s, vel, 0])
    return notes


def decompile_to_code(wave: np.ndarray, sr: int, out_py: Path) -> tuple[float, list[str]]:
    """Decompile audio into a runnable pure-physics Synth script (single-pass STFT/CQT/Praat)."""
    y = (
        librosa.resample(wave.astype(np.float32), orig_sr=sr, target_sr=SR_WORK)
        if sr != SR_WORK
        else wave.astype(np.float32)
    )
    y = _highpass(y, SR_WORK, 65.0)
    y = y / (float(np.abs(y).max()) + 1e-6) * 0.90
    dur = len(y) / SR_WORK

    # Single-pass shared analyses (reused directly by downstream extractors!)
    stft_mag = np.abs(librosa.stft(y, n_fft=1024, hop_length=256, window="hann"))
    freqs = librosa.fft_frequencies(sr=SR_WORK, n_fft=1024)
    stft_times = librosa.frames_to_time(np.arange(stft_mag.shape[1]), sr=SR_WORK, hop_length=256)
    h_stft, _ = librosa.decompose.hpss(stft_mag)
    h_ratio = float(np.sum(h_stft**2) / (np.sum(stft_mag**2) + 1e-9))

    cqt = np.abs(
        librosa.cqt(y, sr=SR_WORK, hop_length=256, fmin=librosa.note_to_hz("C2"), n_bins=84, bins_per_octave=12)
    )
    peak_sharpness = float(np.percentile((cqt / (np.mean(cqt, axis=0, keepdims=True) + 1e-6)).max(axis=0), 85))

    snd = parselmouth.Sound(y.astype(np.float64), sampling_frequency=float(SR_WORK))
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=600.0)
    f0_all = pitch.selected_array["frequency"]
    voiced_vals = f0_all[f0_all > 0]
    voiced_frac = len(voiced_vals) / max(len(f0_all), 1)
    f0_span_st = (
        float(12.0 * np.log2(np.percentile(voiced_vals, 95) / max(np.percentile(voiced_vals, 5), 1.0)))
        if len(voiced_vals) > 8
        else 0.0
    )

    has_music = peak_sharpness > 6.5 and f0_span_st > 10.0 and h_ratio > 0.55
    has_voice = (not has_music) and voiced_frac >= 0.12

    lines = [
        f'"""Decompiled pure-physics Synth script ({dur:.2f} s @ {SR_WORK} Hz).',
        "Generated via pure DSP analysis (zero ASR, zero audio classification models).",
        '"""',
        "",
        f's = Synth(dur={dur:.3f}, polish="{"bigvgan" if has_voice else "raw"}")',
        "",
    ]
    tracks: list[str] = []
    n_rows: list[list[float]] = []
    tr_rows: list[list[float]] = []

    if has_music:
        notes = _extract_music_notes(cqt, SR_WORK)
        tracks.append(f"notes({len(notes)})")
        _emit(
            lines,
            "# Primitive 4: Detected pitched notes [t_s, f0_hz, hold_s, vel, sustain]",
            "s.add_notes(\n    notes=[",
            notes,
            ["    ],", "    B=0.00004, strike=0.135, bright=1.18, decay=1.0, detune_cents=0.9, thump=0.14,", ")"],
        )
    elif has_voice:
        v_rows, n_rows, tr_rows = _extract_voice_and_noise(y, SR_WORK, snd, pitch, stft_mag, freqs, stft_times)
        tracks.append(f"voice({len(v_rows)} kf)")
        _emit(
            lines,
            "# Primitive 1: Formant voice keyframes [t_s, f0_hz, amp, F1, F2, F3, F4, nasal]",
            "s.add_formant_voice(\n    keyframes=[",
            v_rows,
            ["    ],", "    bw=[65, 95, 145, 220], tilt_hz=1100, breath=0.015, nasal_hz=260, nasal_bw=75,", ")"],
        )
    else:
        band_norm = _band_energies(stft_mag, freqs, pct=98.0)
        ts = np.linspace(0.0, dur, max(12, round(dur * 5)))
        n_rows = [
            [round(float(t), 3)]
            + [round(float(band_norm[b, int(np.argmin(np.abs(stft_times - t)))]), 2) for b in range(5)]
            for t in ts
        ]
        tr_rows = _extract_transients(y, SR_WORK)

    if n_rows:
        tracks.append(f"noise({len(n_rows)} kf)")
        _emit(
            lines,
            "# Primitive 2: 5-band noise [t_s, low(0.1-1k), mid(0.9-2.6k), pres(2.2-4.8k), sib(4.4-8.2k), air(7.6-11.8k)]",
            "s.add_filtered_noise(\n    keyframes=[",
            n_rows,
            ["    ],", f"    bands={NOISE_BANDS},", ")"],
        )
    if tr_rows:
        tracks.append(f"transients({len(tr_rows)})")
        _emit(
            lines,
            "# Primitive 3: Discrete burst/impact transients [t, dur, f_mod, chirp, dec_m, amp_m, lo, hi, amp_b, dec_b]",
            "s.add_transients([",
            tr_rows,
            ["])"],
        )

    lines.append("play(s)")
    out_py.write_text("\n".join(lines) + "\n")
    return dur, tracks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="Audio file path; records from microphone if omitted")
    ap.add_argument(
        "--max-sec", type=float, default=MAX_SPEECH, help=f"Hard max speech duration in seconds (default: {MAX_SPEECH})"
    )
    args = ap.parse_args()

    out_dir = Path(tempfile.gettempdir()) / "listen"
    out_dir.mkdir(exist_ok=True)
    base_out = out_dir / time.strftime("%Y%m%d-%H%M%S")

    if args.source:
        audio_path = Path(args.source).resolve()
        wave, sr = sf.read(audio_path, dtype="float32", always_2d=True)
        wave = wave.mean(axis=1)
    else:
        audio_path = base_out.with_suffix(".wav")
        wave, sr = record(max_sec=args.max_sec), SR_REC
        sf.write(audio_path, wave, sr)

    out_py = base_out.with_suffix(".py")
    dur, tracks = decompile_to_code(wave, sr, out_py)
    print(
        f"Listened {dur:.2f} s [{', '.join(tracks) if tracks else 'silence'}]. Audio: {audio_path} | Read code: {out_py}"
    )


if __name__ == "__main__":
    main()
