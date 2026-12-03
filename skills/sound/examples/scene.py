"""Example multi-track pure-physics scene: rain curtain + Poisson drops + A-minor piano + reverb (3.6 s).
Zero engine presets or defaults — every physical constant is written explicitly in the script.

Run with:
    uv run skills/sound/scripts/sound.py skills/sound/examples/scene.py
"""

s = Synth(dur=3.6, polish="raw")

# 1) Rain curtain with wind gust (Primitive 2: explicit frequency bands & keyframes)
rain_bands = [(120, 1000), (900, 2600), (2200, 4800), (4400, 8200), (7600, 11800)]
s.add_filtered_noise(
    keyframes=[
        [0.0, 0.40, 0.45, 0.42, 0.50, 0.12],
        [1.8, 0.46, 0.88, 0.85, 0.65, 0.18],  # wind swell peak
        [3.6, 0.36, 0.40, 0.38, 0.45, 0.10],
    ],
    bands=rain_bands,
)

# 2) Poisson raindrops (Primitive 3: script generates random drops explicitly!)
rng = np.random.default_rng(7)
drops = []
t_cur = 0.08
while t_cur < 3.45:
    t_cur += float(rng.exponential(1.0 / 10.0))
    if t_cur < 3.45:
        a = float(rng.uniform(0.10, 0.28))
        drops.append(
            [
                t_cur,
                0.055,
                float(rng.uniform(700, 3000)),
                float(rng.uniform(2.0, 5.0)),
                float(rng.uniform(60, 140)),
                a * 0.55,
                1800,
                6200,
                a * 0.40,
                180.0,
            ]
        )
s.add_transients(drops)


# 3) Soft A-minor piano arpeggio (Primitive 4: explicit Hz & physical string parameters)
def hz(midi_num):
    return 440.0 * (2.0 ** ((midi_num - 69) / 12.0))


s.add_notes(
    notes=[
        [0.15, hz(57), 0.8, 0.48, 1],  # A3
        [0.45, hz(64), 0.8, 0.45, 1],  # E4
        [0.75, hz(69), 0.9, 0.52, 1],  # A4
        [1.05, hz(72), 1.1, 0.50, 1],  # C5
        [1.50, hz(71), 0.9, 0.44, 1],  # B4
        [1.95, hz(69), 1.2, 0.46, 1],  # A4
    ],
    B=0.00004,
    strike=0.135,
    bright=1.18,
    decay=1.0,
    detune_cents=0.9,
    thump=0.14,
    gain=0.65,
)

# 4) Warm room reverb (Primitive 5: explicit rt60, wet, damping_hz)
s.apply_reverb(rt60=0.65, wet=0.22, damping_hz=2400)

play(s)
