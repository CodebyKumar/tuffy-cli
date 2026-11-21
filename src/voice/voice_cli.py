"""Voice mode loop: listen, transcribe, run the turn, and speak the reply as it
streams (see pipeline.py). Enter interrupts generation and speech."""

import select
import sys
import threading

from src.cli.session import Session
from src.cli.repl import context_hint, dispatch, read_line
from src.cli.turn import run_turn
from src.cli.display import C_DIM, C_USER, C_RESET, C_WARN

from src.voice.audio import AudioInterface, Speaker
from src.voice.pipeline import SpeechPipeline, clean_text_for_speech  # noqa: F401 (re-export)
from src.voice.stt import WhisperSTT, suppress_stdout_stderr
from src.voice.tts import PiperTTS

# Below this the mic is returning silence (permission denied, wrong device, muted).
_DEAD_MIC_PEAK = 0.002


class _EnterWatcher:
    """Sets `pressed` when Enter is hit while active (barge-in). POSIX only."""

    def __init__(self):
        self.pressed = threading.Event()
        self._active = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            self._active.wait()
            try:
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    sys.stdin.readline()
                    self.pressed.set()
                    self._active.clear()
            except Exception:
                self._active.clear()    # no select() on this stdin: give up quietly

    def __enter__(self):
        self.pressed.clear()
        self._active.set()
        return self

    def __exit__(self, *exc):
        self._active.clear()


def _listen_and_transcribe(audio: AudioInterface, stt: WhisperSTT) -> str | None:
    """Returns the transcribed text, or None if nothing usable was heard."""
    print(f"{C_DIM}Listening... speak now (a pause sends it, or press Enter){C_RESET}", end="", flush=True)
    try:
        capture = audio.listen()
    except Exception as e:
        print(f"\r{C_WARN}Recording failed: {e}{' ' * 30}{C_RESET}\n")
        return None

    if capture.peak < _DEAD_MIC_PEAK:
        print(f"\r{C_WARN}The microphone returned silence. Check the input device and that this "
              f"terminal is allowed to use the mic (System Settings > Privacy > Microphone).{C_RESET}\n")
        return None
    if not capture.speech:
        print(f"\r{C_DIM}[Didn't hear speech - try again]{' ' * 30}{C_RESET}\n")
        return None

    print(f"\r{C_DIM}Transcribing...{' ' * 40}{C_RESET}", end="", flush=True)
    try:
        text = stt.transcribe(capture.pcm)
    except Exception as e:
        print(f"\r{C_WARN}Transcription failed: {e}{' ' * 30}{C_RESET}\n")
        return None
    print("\r" + " " * 60 + "\r", end="", flush=True)

    if not text:
        print(f"{C_DIM}[Couldn't make out any words - try again]{C_RESET}\n")
        return None
    print(f"{C_USER}You ❯{C_RESET} {text}")
    return text


def _speak_turn(session: Session, text: str, pipeline: SpeechPipeline, watcher: _EnterWatcher) -> None:
    """Runs one turn, speaking tokens as they stream."""
    pipeline.begin()
    ok = False
    with watcher:
        try:
            ok = run_turn(session, text, on_token=pipeline.feed, should_stop=watcher.pressed.is_set)
            if ok:
                pipeline.end()
                pipeline.wait(watcher.pressed)
        except KeyboardInterrupt:
            watcher.pressed.set()
        if watcher.pressed.is_set() or not ok:
            pipeline.stop()
            if watcher.pressed.is_set():
                print(f"{C_DIM}[Interrupted]{C_RESET}")


def start_voice_session(session: Session) -> str | None:
    """Voice loop. Returns "exit" to quit Tuffy, None to go back to text mode."""
    print(f"\n{C_DIM}Loading voice modules (Whisper STT & Piper TTS)...{C_RESET}")

    stt = None
    try:
        try:
            stt = WhisperSTT()
            stt.warm()
            tts = PiperTTS()
            audio = AudioInterface()
        except Exception as e:
            print(f"\n{C_WARN}Error initializing voice components: {e}{C_RESET}")
            print("Please check that your dependencies are installed: `uv sync --extra voice`")
            print("Falling back to standard text-only mode.")
            return

        pipeline = SpeechPipeline(tts, Speaker(audio))
        watcher = _EnterWatcher()

        # Makes the system prompt ask for spoken-style replies; reset in finally.
        session.voice_mode = True

        print(f"{C_DIM}Voice components loaded. Ready!{C_RESET}")
        print(f"{C_DIM}Press [Enter] on an empty line to talk. Press [Enter] while Tuffy is "
              f"replying to interrupt. Type a command or message any time.{C_RESET}\n")

        while True:
            try:
                line = read_line(f"{C_USER}You (Enter to talk, or type) ❯{C_RESET} ").strip()
            except EOFError:
                print()
                return "exit"

            # Drop leftover pasted lines, or they would read as an empty Enter (start recording).
            try:
                while select.select([sys.stdin], [], [], 0)[0]:
                    if not sys.stdin.readline():
                        break
            except Exception:
                pass

            action = dispatch(session, line, "voice") if line else "listen"
            if action == "exit":
                return "exit"
            if action == "text":
                print(f"{C_DIM}Switching to text mode.{C_RESET}\n")
                return None
            if action not in ("chat", "listen"):
                continue
            text = line if action == "chat" else _listen_and_transcribe(audio, stt)
            if text:
                _speak_turn(session, text, pipeline, watcher)
                context_hint(session)
                print()
    finally:
        session.voice_mode = False
        if stt is not None:
            with suppress_stdout_stderr():
                del stt
