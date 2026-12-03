"""Example pure-physics speech script: "We go now." (1.12 s).
Zero engine presets or defaults — every physical parameter is chosen explicitly in the script.

Run with:
    uv run skills/sound/scripts/sound.py skills/sound/examples/speech.py
"""

s = Synth(dur=1.12, polish="bigvgan")

# Explicit physical vocal-tract poles: [t_s, f0_hz, amp, F1, F2, F3, F4, F5, nasal]
# All acoustic knowledge (Hz, timing, prosody) lives in the script, not hidden in the engine.
s.add_formant_voice(
    keyframes=[
        # "We" (/w/ -> /i/)
        [0.02, 108, 0.00, 250, 620, 2180, 3300, 4400, 0.0],
        [0.06, 111, 0.52, 260, 660, 2220, 3320, 4400, 0.0],
        [0.13, 119, 0.90, 275, 2180, 2900, 3440, 4420, 0.0],
        [0.21, 116, 0.84, 280, 2240, 2960, 3460, 4420, 0.0],
        # /g/ closure (voiced murmur dip before release burst at 0.312 s)
        [0.25, 112, 0.14, 210, 1520, 2360, 3350, 4380, 0.0],
        [0.31, 110, 0.06, 220, 1480, 2260, 3340, 4380, 0.0],
        # "go" (/oʊ/ diphthong)
        [0.36, 116, 0.92, 476, 938, 2320, 3380, 4400, 0.0],
        [0.44, 113, 0.88, 445, 880, 2340, 3360, 4400, 0.0],
        [0.50, 107, 0.72, 360, 800, 2280, 3310, 4380, 0.0],
        # /n/ nasal
        [0.55, 105, 0.44, 260, 1520, 2560, 3430, 4400, 0.95],
        [0.61, 106, 0.46, 275, 1570, 2560, 3440, 4400, 0.95],
        # "now" (/aʊ/ diphthong, falling statement pitch)
        [0.68, 115, 1.00, 740, 1300, 2460, 3440, 4420, 0.0],
        [0.76, 111, 0.96, 730, 1240, 2470, 3450, 4420, 0.0],
        [0.86, 101, 0.72, 510, 990, 2360, 3350, 4380, 0.0],
        [0.95, 93, 0.36, 380, 820, 2240, 3300, 4360, 0.0],
        [1.03, 91, 0.00, 340, 770, 2200, 3260, 4350, 0.0],
    ],
    bw=[58, 86, 132, 200, 280],
    tilt_hz=1200,
    breath=0.012,
    nasal_hz=260,
    nasal_bw=72,
)

# Velar /g/ release burst transient: [t, dur, f_mod, chirp, dec_m, amp_m, lo, hi, amp_b, dec_b]
s.add_transients(
    [
        [0.312, 0.025, 0.0, 0.0, 0.0, 0.0, 1000, 2600, 0.095, 160.0],
    ]
)

play(s)
