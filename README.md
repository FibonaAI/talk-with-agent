# talk-with-agent

**LLM is all you need.** Frontier models already understand how sound works; all they lack is guidance to use it. These skills provide that guidance: the model speaks by writing synthesis code and listens by reading it, zero-shot, with no TTS or ASR.

The synthesis code builds on Stanford's sines + transients + noise model of sound ([Levine & Smith, 1998](https://ccrma.stanford.edu/~scottl/papers.html); [Verma & Meng, 1998](https://www.dafx.de/paper-archive/1998/VER34.PS.pdf)).

| Skill                              | What it does                                                                                                                                                         |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [`sound`](skills/sound/SKILL.md)   | The agent writes a short Python script on a 5-primitive `Synth` canvas (formant voice, filtered noise, transients, notes, reverb) and plays it through the speakers. |
| [`listen`](skills/listen/SKILL.md) | Records the microphone or opens an audio file and decompiles it, by signal analysis only, into the same `Synth` code for the agent to read.                          |

## Requirements

[uv](https://docs.astral.sh/uv/), speakers and a microphone, on macOS or Linux. Speech downloads the BigVGAN-v2 vocoder on first use.

## Install

Any agent (Codex, Cursor, OpenCode, Claude Code, …) via the [skills CLI](https://github.com/vercel-labs/skills):

```bash
npx skills add FibonaAI/talk-with-agent
```

Claude Code plugin:

```
/plugin marketplace add FibonaAI/talk-with-agent
/plugin install talk-with-agent@talk-with-agent
```

Or copy `skills/sound` and `skills/listen` into your agent's skills folder (`.agents/skills/`, `.claude/skills/`, …).

## Try it without an agent

```bash
uv run skills/sound/scripts/sound.py skills/sound/examples/speech.py   # "We go now."
uv run skills/sound/scripts/sound.py skills/sound/examples/scene.py    # rain + piano + reverb
uv run skills/listen/scripts/listen.py audio.wav                       # audio -> Synth code
```

## Development

```bash
uvx ruff format . && uvx ruff check .
```

## License

[MIT](LICENSE)
