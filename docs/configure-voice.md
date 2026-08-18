# Voice Mode

Voice mode is the same agent, the same tools, and the same memory as text mode — only the input
and output change. Speech comes in through Whisper, the reply goes out through a text-to-speech
engine, and everything in between is the ordinary turn loop.

Implementation: [src/voice/](../src/voice/). Entry point: `start_voice_session()` in
[src/voice/voice_cli.py](../src/voice/voice_cli.py).

## Starting it

```bash
python3 main.py --voice     # start directly in voice mode
```

Or switch at any time from a running session with `/mode voice`, and back with `/mode text`.
On a Jetson set up by [scripts/setup_jetson.sh](../scripts/setup_jetson.sh), `tuffy --voice` does
the same thing from anywhere.

## Installing the dependencies

Voice is an optional extra, so a text-only install never pays for it:

```bash
uv sync --extra voice
```

That covers `pywhispercpp`, `piper-tts`, `sounddevice`, `soundfile`, and `numpy`. You also need
system audio libraries — on Debian/Ubuntu/JetPack, `libportaudio2`, `libsndfile1`, and
`alsa-utils`. On a Jetson, `setup_jetson.sh` installs all of these and builds the CUDA versions;
see [../README.md](../README.md) section 8.

If a voice component fails to load, voice mode prints the actual exception
(`Error initializing voice components: ...`) and returns you to text mode rather than crashing
the session. That message is the fastest way to tell what's missing.

## How a voice turn works

At the prompt, press **Enter on an empty line** to start recording, and **Enter again** to stop.
Anything you type instead is handled as normal text — a typed message runs a normal turn with no
spoken reply, and slash commands work exactly as in text mode.

1. **Record** — microphone capture via `sounddevice`. If those libraries are missing or fail to
   initialize, it falls back to driving the system's own audio tools as subprocesses (`arecord` /
   `aplay` on Linux, `afplay` on macOS), so voice still works on a board with no working PortAudio
   ([src/voice/audio.py](../src/voice/audio.py)).
2. **Transcribe** — Whisper (`small.en` by default) through `pywhispercpp`
   ([src/voice/stt.py](../src/voice/stt.py)).
3. **Run the turn** — the ordinary agent loop. The session is flagged `voice_mode = True` so the
   system prompt tells the model its reply will be *spoken aloud, not read on screen*, which
   changes how it writes (see `describe()` in [src/identity.py](../src/identity.py)). The flag is
   cleared on every exit path, so a later text turn never inherits voice phrasing.
4. **Clean for speech** — `clean_text_for_speech()` strips markdown that would otherwise be read
   out literally: code blocks become "[code block omitted]", and backticks, bold/italic markers,
   headers, and link syntax are removed while keeping the link text.
5. **Speak** — the reply is streamed to the TTS engine and played back. Press **Enter while it's
   speaking** to cut playback short.

## The two TTS engines

Which engine speaks is decided by the network mode, not by a separate setting — the same
online/offline switch that governs models and tools ([cli-reference.md](cli-reference.md#network)).
See [src/voice/tts_factory.py](../src/voice/tts_factory.py).

| Mode | Engine | Notes |
|---|---|---|
| `offline` | **Piper** ([src/voice/tts.py](../src/voice/tts.py)) | Fully on-device. Maya is never even attempted, matching how offline blocks API models and network tools. Uses the GPU when onnxruntime reports a CUDA provider. |
| `online` | **Maya Research** ([src/voice/maya_tts.py](../src/voice/maya_tts.py)) | Cloud TTS, 24 kHz. Falls back to Piper if `MAYA_API_KEY` is missing or the API is unreachable. |

Both expose the identical interface — `synthesize()` yielding mono PCM16 chunks, plus
`sample_rate` / `sample_width` / `channels` — so playback code never branches on which one is
active. The startup line reports which engine actually ended up loaded, which is the one to trust
if you expected Maya and silently got Piper.

Changing mode with `/network` mid-session re-resolves the engine immediately, so a live Maya
session stops calling the network the moment you go offline.

### Maya configuration

Put the key in `.env` at the repo root (gitignored) or export it:

```bash
MAYA_API_KEY=...
MAYA_VOICE=Arjun      # optional: "Arjun" (male, default) or "Ananya" (female)
MAYA_LANGUAGE=en      # optional: any of Maya's eleven supported languages
```

Both voices speak every supported language, so voice and language are chosen independently.

## Model weights

Voice weights live under `src/voice/weights/` and are **gitignored**:

- `whisper/ggml-small.en.bin` — the STT model
- `piper/en_US-lessac-medium.onnx` + `.onnx.json` — the local TTS voice

They download automatically on first use ([src/voice/assets.py](../src/voice/assets.py)), which
means first use needs a network. On an air-gapped machine, or one set up by copying the repo from
a pendrive rather than a fresh install, copy `src/voice/weights/` across too — otherwise the first
voice turn tries to download and fails.

## Changing the models

Both defaults are constructor arguments, so a different Whisper size or Piper voice is a one-line
change:

```python
WhisperSTT(model_name="base.en")           # src/voice/stt.py, DEFAULT_MODEL = "small.en"
PiperTTS(voice_id="en_US-ryan-high")       # src/voice/tts.py, DEFAULT_VOICE = "en_US-lessac-medium"
```

Any name `pywhispercpp` or Piper recognizes is downloaded and cached on first use.

## Using voice from outside the CLI

[tuffy_core](../tuffy_core/README.md) exposes `WhisperSTT`, `PiperTTS`, `MayaTTS`, and
`create_tts_engine()` — the last picks the right engine for the current network mode and never
raises for a missing key. Voice imports are lazy, so a text-only consumer can import `tuffy_core`
without any voice dependencies installed.
