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

At the prompt, press **Enter on an empty line** and speak: recording ends by itself when you
pause (Enter also stops it). Anything you type instead is handled as normal text, and slash
commands work as in text mode. Typed messages are spoken back too.

1. **Listen** — microphone capture via `sounddevice` with pause detection. If it is missing, it
   falls back to `arecord` / `afplay` ([src/voice/audio.py](../src/voice/audio.py)). A silent
   capture is reported as a dead microphone (check OS mic permission), not as "no speech".
2. **Transcribe** — Whisper (`small.en`) through `pywhispercpp`, loaded once and kept resident
   ([src/voice/stt.py](../src/voice/stt.py)).
3. **Run the turn** — the ordinary agent loop. The session is flagged `voice_mode = True` so the
   system prompt asks for spoken-style replies (see `describe()` in
   [src/identity.py](../src/identity.py)); the flag is cleared on every exit path.
4. **Speak while generating** — answer tokens are cut into sentences, synthesized by Piper and
   played on separate threads, so speech starts at the first sentence and overlaps generation.
   Markdown is stripped first ([src/voice/pipeline.py](../src/voice/pipeline.py)). Press
   **Enter while Tuffy is thinking or speaking** to interrupt it.

## Text-to-speech

Speech is always **Piper** ([src/voice/tts.py](../src/voice/tts.py)), fully on-device, using the
GPU when onnxruntime reports a CUDA provider. There is no cloud TTS and no API key to set.

## Model weights

Voice weights live under `src/voice/weights/` and are **gitignored**:

- `whisper/ggml-small.en.bin` — the STT model
- `piper/en_US-lessac-medium.onnx` + `.onnx.json` — the local TTS voice

They download automatically on first use ([src/voice/stt.py](../src/voice/stt.py), [src/voice/tts.py](../src/voice/tts.py)), which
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

[tuffy_core](../tuffy_core/README.md) exposes `WhisperSTT` and `PiperTTS`. Voice imports are
lazy, so a text-only consumer can import `tuffy_core` without any voice dependencies installed.
