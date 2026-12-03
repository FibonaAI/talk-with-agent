# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "huggingface-hub>=0.36,<1.0",  # 1.x breaks BigVGAN.from_pretrained
#     "librosa>=1.0",
#     "matplotlib>=3.11",  # imported by BigVGAN's utils.py
#     "numpy>=2.5",
#     "scipy>=1.18",
#     "soundfile>=0.14",
#     "torch>=2.15",
# ]
# ///
"""sound: execute a one-shot pure-physics Python audio script using Synth -> BigVGAN-v2 (or raw) -> speakers.

    uv run skills/sound/scripts/sound.py <<'PY'
    s = Synth(dur=1.15, polish="bigvgan")
    s.add_formant_voice(...)
    play(s)
    PY

    uv run skills/sound/scripts/sound.py skills/sound/examples/speech.py [--no-play]

Injected into the script namespace: Synth, play, polish_bigvgan, pchip, SR (24000), np.
"""

from __future__ import annotations

import argparse
import functools
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synth import HOP, N_FFT, SR, Synth, pchip

REPO, REVISION = "nvidia/bigvgan_v2_24khz_100band_256x", "c329ede9e9bbc100ddf5c91e2330a61921262370"
MEL_FLOOR = 1e-5
MAX_SECONDS = 32


@functools.cache
def _mel_basis() -> np.ndarray:
    basis: np.ndarray = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=100, fmin=0.0, fmax=SR / 2.0)
    return basis.astype(np.float32)


@functools.cache
def _bigvgan():  # type: ignore[no-untyped-def]
    import torch
    from huggingface_hub import snapshot_download

    src = snapshot_download(REPO, revision=REVISION, allow_patterns=["*.py", "config.json", "bigvgan_generator.pt"])
    sys.path.insert(0, src)
    import bigvgan

    model = bigvgan.BigVGAN.from_pretrained(src, use_cuda_kernel=False)
    model.remove_weight_norm()
    return model.eval().to("mps" if torch.backends.mps.is_available() else "cpu")


def polish_bigvgan(y: np.ndarray) -> np.ndarray:
    """1D 24 kHz waveform -> BigVGAN-matched 100-band log-mel -> BigVGAN-v2 polished waveform."""
    import torch

    pad = (N_FFT - HOP) // 2
    yp = np.pad(y, (pad, pad), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(yp, N_FFT)[::HOP]
    win = np.hanning(N_FFT + 1)[:-1].astype(np.float32)
    mag = np.abs(np.fft.rfft(frames * win, axis=1)).T.astype(np.float32)
    mel = np.log(np.clip(_mel_basis() @ mag, MEL_FLOOR, None)).astype(np.float32)
    model = _bigvgan()
    with torch.inference_mode():
        wav: np.ndarray = model(torch.from_numpy(mel)[None].to(next(model.parameters()).device))[0, 0].cpu().numpy()
    return wav.astype(np.float32)


def play_wav(path: Path) -> None:
    """Play WAV through the system speakers (afplay on macOS, paplay/aplay on Linux)."""
    players = ("afplay",) if platform.system() == "Darwin" else ("paplay", "aplay")
    for player in players:
        if shutil.which(player):
            subprocess.run([player, str(path)], check=False)
            return
    print("(no audio player found; WAV saved only)", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", help="Python script path; reads stdin if omitted")
    ap.add_argument("--no-play", action="store_true", help="write WAV without playing through speakers")
    args = ap.parse_args()

    code = Path(args.source).read_text() if args.source else sys.stdin.read()
    if not code.strip():
        sys.exit("Empty input: pipe a Python script or pass a .py file path.")

    out_dir = Path(tempfile.gettempdir()) / "sound"
    out_dir.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    script = out_dir / f"{stamp}.py"
    script.write_text(code)
    played = 0

    def play(source_obj: Synth | np.ndarray, polish: str | None = None) -> str:
        """Render a Synth canvas (or 1D 24 kHz waveform) -> BigVGAN-v2/raw -> WAV + speakers."""
        nonlocal played
        if isinstance(source_obj, Synth):
            y = source_obj.y.astype(np.float32).reshape(-1)
            eff_polish = polish or source_obj.polish
        else:
            y = np.asarray(source_obj, dtype=np.float32).reshape(-1)
            eff_polish = polish or "bigvgan"

        if not 0 < y.size <= MAX_SECONDS * SR or not np.isfinite(y).all():
            raise ValueError(
                f"wave must be finite, 1-D and at most {MAX_SECONDS} s at {SR} Hz: got {y.size / SR:.2f} s"
            )

        peak_in = float(np.abs(y).max())
        y_proc = y * (0.45 / peak_in) if (eff_polish == "bigvgan" and 1e-4 < peak_in < 0.20) else y
        wav = y_proc if eff_polish == "raw" else polish_bigvgan(y_proc)

        peak = float(np.abs(wav).max())
        if peak > 0.96:
            wav = wav * (0.92 / peak)
            peak = float(np.abs(wav).max())
        elif eff_polish == "raw" and 1e-4 < peak < 0.40:
            wav = wav * (0.75 / peak)
            peak = float(np.abs(wav).max())

        played += 1
        out = out_dir / f"{stamp}-{played}.wav"
        sf.write(out, wav, SR)
        quiet = " ALMOST SILENT: the amplitude is too low." if peak < 0.05 else ""
        line = f"Played {len(wav) / SR:.2f} s ({eff_polish}, peak {peak:.2f}).{quiet} Kept as {out}"
        print(line, flush=True)
        if not args.no_play:
            play_wav(out)
        return line

    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "SR": SR,
        "np": np,
        "Synth": Synth,
        "play": play,
        "polish_bigvgan": polish_bigvgan,
        "pchip": pchip,
    }
    exec(compile(code, str(script), "exec"), namespace)  # noqa: S102
    if not played:
        sys.exit("The script finished without calling play(s).")


if __name__ == "__main__":
    main()
