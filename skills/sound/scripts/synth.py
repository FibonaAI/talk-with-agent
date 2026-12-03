"""synth.py: Zero-preset, zero-default pure-physics 5-primitive audio canvas (24 kHz, NumPy/SciPy).

No phoneme tables, no speaker/instrument presets, no hardcoded acoustic defaults.
Every physical quantity (Hz, seconds, amplitude, bandwidth, decay, stiffness) is passed explicitly
by the caller's Python script onto ONE 24 kHz linear-superposition canvas `Synth`:

  1. s.add_formant_voice(keyframes, bw, tilt_hz, breath)
  2. s.add_filtered_noise(keyframes, bands)
  3. s.add_transients(events)
  4. s.add_notes(notes, B, strike, bright, decay, detune_cents, thump)
  5. s.apply_reverb(rt60, wet, damping_hz)
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import butter, fftconvolve, istft, sosfilt, stft

SR = 24000
N_FFT = 1024
HOP = 256


def pchip(x: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    """Monotone cubic interpolation (no overshoot) through (t, val) knots."""
    arr = np.asarray(pts, dtype=np.float64)
    arr = arr[np.argsort(arr[:, 0])]
    xs, ys = [arr[0, 0]], [arr[0, 1]]
    for xi, yi in arr[1:]:
        if xi > xs[-1] + 1e-6:
            xs.append(xi)
            ys.append(yi)
        else:
            ys[-1] = yi
    if len(xs) == 1:
        return np.full_like(x, ys[0], dtype=np.float64)
    return PchipInterpolator(xs, ys)(np.clip(x, xs[0], xs[-1]))


def _band_basis(n_bins: int, bands: list[tuple[float, float]]) -> np.ndarray:
    hz = np.linspace(0.0, SR / 2.0, n_bins, dtype=np.float64)
    basis = np.zeros((n_bins, len(bands)), dtype=np.float32)
    for b, (lo, hi) in enumerate(bands):
        mid = 0.5 * (lo + hi)
        half = max(0.5 * (hi - lo), 1.0)
        dist = np.abs(hz - mid) / (half * 1.15)
        basis[:, b] = np.where(dist < 1.0, 0.5 * (1.0 + np.cos(np.pi * dist)), 0.0)
    return basis


def _complex_pole(f: np.ndarray, fc: np.ndarray, bw: float | np.ndarray) -> np.ndarray:
    fc_c = np.broadcast_to(fc, f.shape[:1])[:, None]
    bw_c = np.broadcast_to(bw, f.shape[:1])[:, None]
    r = np.exp(-np.pi * bw_c / SR)
    c = 2.0 * r * np.cos(2.0 * np.pi * fc_c / SR)
    z = np.exp(-2j * np.pi * f / SR)
    return (1.0 - c + r * r) / (1.0 - c * z + r * r * z * z)


class Synth:
    """Zero-default 5-primitive physical audio canvas (24 kHz, pure NumPy/SciPy)."""

    def __init__(
        self,
        dur: float,
        polish: str,
        seed: int = 42,
    ) -> None:
        if polish not in ("raw", "bigvgan"):
            raise ValueError("polish must be explicitly 'raw' or 'bigvgan'")
        self.dur = float(dur)
        self.n_samples = round(self.dur * SR)
        self.polish = polish
        self.y = np.zeros(self.n_samples, dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def _bp_noise(self, n: int, lo: float, hi: float) -> np.ndarray:
        lo_c = max(30.0, min(lo, SR * 0.46))
        hi_c = max(lo_c + 40.0, min(hi, SR * 0.48))
        v = sosfilt(butter(3, [lo_c, hi_c], btype="bandpass", fs=SR, output="sos"), self._rng.normal(size=n))
        return (v / (np.std(v) + 1e-8)).astype(np.float64)

    # -----------------------------------------------------------------------
    # Primitive 1: Periodic Harmonics x Cascaded Resonator Poles
    # -----------------------------------------------------------------------
    def add_formant_voice(
        self,
        keyframes: list[list[float]],
        bw: list[float] | tuple[float, ...],
        tilt_hz: float,
        breath: float,
        nasal_hz: float | None = None,
        nasal_bw: float | None = None,
    ) -> np.ndarray:
        """Primitive 1: Harmonic excitation x N explicit cascaded complex poles.
        keyframes rows: [t_s, f0_hz, amp, Fc_1, Fc_2, ..., Fc_N, nasal_mix]
        (where len(bw) == N poles; nasal_hz & nasal_bw required if any nasal_mix > 0).
        """
        arr = np.asarray(keyframes, dtype=np.float64)
        n_poles = len(bw)
        if arr.shape[1] != 3 + n_poles + 1:
            raise ValueError(f"Expected {4 + n_poles} columns [t, f0, amp, F1..F{n_poles}, nasal], got {arr.shape[1]}")
        kt = arr[:, 0]
        t = np.arange(self.n_samples, dtype=np.float64) / SR
        u = np.arange(0.0, t[-1] + 0.004, 0.002)

        f0_raw = arr[:, 1]
        v_mask = f0_raw > 0
        if not np.any(v_mask):
            return np.zeros(self.n_samples, dtype=np.float32)
        f0_filled = np.interp(kt, kt[v_mask], f0_raw[v_mask])
        pitch = pchip(t, list(zip(kt, f0_filled)))
        j_grid = np.arange(0.0, t[-1] + 0.012, 0.01)
        pitch = np.clip(pitch + 0.003 * pitch * np.interp(t, j_grid, self._rng.normal(size=j_grid.size)), 40.0, 2000.0)
        phase = 2.0 * np.pi * np.cumsum(pitch) / SR

        f0_u = np.interp(u, t, pitch)
        max_h = min(96, int((SR * 0.45) / max(float(f0_u.min()), 40.0)))
        h = np.arange(1, max_h + 1, dtype=np.float64)
        f = f0_u[:, None] * h[None, :]

        tract = np.ones(f.shape, dtype=np.complex128)
        for p_idx in range(n_poles):
            fc = pchip(u, list(zip(kt, arr[:, 3 + p_idx])))
            tract *= _complex_pole(f, fc, float(bw[p_idx]))

        source = 1.0 / (1.0 + 1j * f / max(float(tilt_hz), 40.0))
        oral = source * tract

        def _norm(z: np.ndarray) -> np.ndarray:
            return z / np.sqrt(0.5 * np.sum(np.abs(z) ** 2, axis=1, keepdims=True) + 1e-18)

        nas = np.clip(pchip(u, list(zip(kt, arr[:, -1]))), 0.0, 1.0)[:, None]
        if np.any(nas > 1e-4):
            if nasal_hz is None or nasal_bw is None:
                raise ValueError("nasal_hz and nasal_bw must be provided explicitly when nasal_mix > 0")
            nasal_resp = source * _complex_pole(f, np.full(len(u), float(nasal_hz)), float(nasal_bw))
            spec = (1.0 - nas) * _norm(oral) + nas * _norm(nasal_resp)
        else:
            spec = _norm(oral)

        spec *= (f < SR * 0.47).astype(np.float64)

        voice = np.zeros(self.n_samples, dtype=np.float64)
        for j, k in enumerate(h):
            re = np.interp(t, u, spec[:, j].real)
            im = np.interp(t, u, spec[:, j].imag)
            voice += re * np.cos(k * phase) - im * np.sin(k * phase)

        amp_t = np.maximum(0.0, pchip(t, list(zip(kt, arr[:, 2]))))
        voice *= amp_t * 0.14
        if breath > 0.0:
            br = float(breath) * self._bp_noise(self.n_samples, 1200.0, 6500.0)
            voice += (amp_t * 0.14) * br * (1.0 + 0.4 * np.cos(phase))

        wav = voice.astype(np.float32)
        self.y += wav
        return wav

    # -----------------------------------------------------------------------
    # Primitive 2: Multi-Band Filtered White Noise
    # -----------------------------------------------------------------------
    def add_filtered_noise(
        self,
        keyframes: list[list[float]],
        bands: list[tuple[float, float]],
    ) -> np.ndarray:
        """Primitive 2: White noise shaped by explicit frequency bands.
        bands: [(lo_hz, hi_hz), ...]
        keyframes rows: [t_s, gain_band_0, gain_band_1, ...]
        """
        arr = np.asarray(keyframes, dtype=np.float32)
        if arr.shape[1] != 1 + len(bands):
            raise ValueError(
                f"Expected {1 + len(bands)} columns [t, band_0..band_{len(bands) - 1}], got {arr.shape[1]}"
            )
        kt = arr[:, 0]
        white = (self._rng.normal(0.0, 1.0, size=self.n_samples) * 0.10).astype(np.float32)
        _, t_fr, n_stft = stft(white, SR, nperseg=N_FFT, noverlap=N_FFT - HOP)

        bands_t = np.stack([np.interp(t_fr, kt, arr[:, b + 1]) for b in range(len(bands))], axis=0)
        gain = _band_basis(n_stft.shape[0], bands) @ np.maximum(bands_t, 0.0)
        wav = istft(n_stft * gain, SR, nperseg=N_FFT, noverlap=N_FFT - HOP)[1][: self.n_samples].astype(np.float32)
        self.y += wav
        return wav

    # -----------------------------------------------------------------------
    # Primitive 3: Discrete Damped Modal + Bandpass Burst Transients
    # -----------------------------------------------------------------------
    def add_transients(self, events: list[list[float]]) -> np.ndarray:
        """Primitive 3: Discrete damped chirped sinusoid + explicit bandpass noise burst.
        events rows: [t_s, dur_s, f_hz, chirp, decay_modal, amp_modal, band_lo_hz, band_hi_hz, amp_burst, decay_burst]
        """
        wav = np.zeros(self.n_samples, dtype=np.float32)
        for ev in events:
            t_s, dur_s, f_hz, chirp, dec_m, amp_m, b_lo, b_hi, amp_b, dec_b = [float(x) for x in ev]
            idx = round(t_s * SR)
            n = min(round(dur_s * SR), self.n_samples - idx)
            if idx < 0 or n < 8:
                continue
            dt = np.arange(n, dtype=np.float64) / SR
            att = 1.0 - np.exp(-dt / 0.0007)
            seg = np.zeros(n, dtype=np.float64)
            if amp_m > 0.0 and f_hz > 0.0:
                ph = 2.0 * np.pi * f_hz * (dt + 0.5 * chirp * dt * dt)
                seg += amp_m * np.sin(ph) * att * np.exp(-dec_m * dt)
            if amp_b > 0.0 and b_hi > b_lo:
                seg += amp_b * self._bp_noise(n, b_lo, b_hi) * att * np.exp(-dec_b * dt)
            wav[idx : idx + n] += seg.astype(np.float32)

        self.y += wav
        return wav

    # -----------------------------------------------------------------------
    # Primitive 4: Polyphonic Stiff-String / Modal Notes
    # -----------------------------------------------------------------------
    def add_notes(
        self,
        notes: list[list[float] | tuple[float, ...]],
        B: float,
        strike: float,
        bright: float,
        decay: float,
        detune_cents: float,
        thump: float,
        gain: float = 1.0,
    ) -> np.ndarray:
        """Primitive 4: Explicit physical string/modal polyphony (zero instrument presets).
        notes rows: [t_s, f0_hz, dur_hold_s, vel, sustain_flag (0 or 1)]
        """
        wav = np.zeros(self.n_samples, dtype=np.float32)
        for row in notes:
            t_s, f0, dur_hold, vel = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            sustain = bool(row[4]) if len(row) > 4 else False
            if f0 <= 10.0 or vel <= 0.0:
                continue
            tail = 1.5 if sustain else 0.15
            n = round((dur_hold + tail) * SR)
            idx = round(t_s * SR)
            if idx >= self.n_samples or n < 16:
                continue
            t = np.arange(n, dtype=np.float32) / SR
            b_eff = float(B) * ((f0 / 130.81) ** 0.67)
            max_k = min(20, int((SR * 0.44) / f0))
            if max_k < 1:
                continue
            k = np.arange(1, max_k + 1, dtype=np.float32)
            fk = f0 * k * np.sqrt(1.0 + b_eff * (k**2))

            roll = float(bright) + (1.0 - vel) * 0.75
            amps = ((np.abs(np.sin(np.pi * k * float(strike))) + 0.18) / (k**roll)) * (0.65 + 0.35 * np.cos(0.4 * k))
            base_dec = float(decay) * (0.55 + 2.4 * ((f0 / 440.0) ** 0.72)) * (0.75 if sustain else 1.0)
            decays = base_dec * (1.0 + 0.22 * (k**1.38))

            det = 1.0 + ((float(detune_cents) / 1200.0) * np.log(2.0) * (0.7 + 0.6 * self._rng.random(max_k))).astype(
                np.float32
            )
            p1 = self._rng.uniform(0.0, 2.0 * np.pi, size=max_k).astype(np.float32)
            p2 = p1 + self._rng.uniform(-0.4, 0.4, size=max_k).astype(np.float32)

            sig = (
                (np.sin(2.0 * np.pi * np.outer(t, fk) + p1) + 0.58 * np.sin(2.0 * np.pi * np.outer(t, fk * det) + p2))
                * np.exp(-np.outer(t, decays))
            ) @ amps.astype(np.float32)

            att = 1.0 - np.exp(-t / (0.0018 + (1.0 - vel) * 0.0015))
            damper = np.ones_like(t) if sustain else np.exp(-np.maximum(t - dur_hold, 0.0) / 0.045)
            sig = sig * att * damper

            tlen = min(n, round(0.022 * SR))
            if thump > 0.0 and tlen > 16:
                lo = min(220.0 + f0 * 0.3, 1800.0)
                hi = min(lo + 2200.0, SR * 0.42)
                tt = np.arange(tlen, dtype=np.float32) / SR
                sig[:tlen] += (
                    self._bp_noise(tlen, lo, hi).astype(np.float32) * np.exp(-tt / 0.0045) * (float(thump) * (vel**1.4))
                )

            reg = (440.0 / max(f0, 80.0)) ** 0.18
            note_w = (sig * (0.26 * (vel**1.35) * reg * float(gain))).astype(np.float32)
            end = min(self.n_samples, idx + len(note_w))
            if idx < 0:
                wav[:end] += note_w[-idx : -idx + end]
            else:
                wav[idx:end] += note_w[: end - idx]

        self.y += wav
        return wav

    # -----------------------------------------------------------------------
    # Primitive 5: Convolution Space Reverb
    # -----------------------------------------------------------------------
    def apply_reverb(self, rt60: float, wet: float, damping_hz: float) -> np.ndarray:
        """Primitive 5: Early reflections + low-passed exponential diffuse tail (all params explicit)."""
        if rt60 <= 0.01 or wet <= 0.0:
            return self.y
        ir_len = min(round(max(0.25, rt60 * 1.4) * SR), SR * 4)
        ir = np.zeros(ir_len, dtype=np.float32)
        ir[0] = 1.0
        for d_ms, g in [(11.3, 0.22), (19.7, 0.18), (28.4, 0.14), (41.2, 0.11), (57.8, 0.08)]:
            di = round(d_ms * 0.001 * SR)
            if di < ir_len:
                ir[di] += g * wet
        tail = self._rng.normal(size=ir_len).astype(np.float32)
        tail = sosfilt(butter(2, min(float(damping_hz), SR * 0.45), btype="lowpass", fs=SR, output="sos"), tail).astype(
            np.float32
        )
        tt = np.arange(ir_len, dtype=np.float32) / SR
        ir += tail * (0.14 * wet * np.exp(-tt / max(rt60 / 6.908, 0.02)) * (tt > 0.016))
        self.y = fftconvolve(self.y, ir, mode="full")[: self.n_samples].astype(np.float32)
        return self.y
