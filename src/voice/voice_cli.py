"""Voice mode loop: listen, transcribe, run the turn, and speak the reply as it
streams (see pipeline.py). Enter interrupts generation and speech."""

import select
import sys
import threading

from src.cli.session import Session
from src.cli.commands import handle_command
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


def start_voice_session(session: Session) -> None:
    """Starts the interactive voice-based conversation loop."""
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
                user_input = input(f"{C_USER}You (Enter to talk, or type) ❯{C_RESET} ")
            except (KeyboardInterrupt, EOFError):
                print()
                session.end()
                print(f"{C_DIM}Goodbye!{C_RESET}")
                return "exit"

            # Drop leftover pasted lines, or they would read as an empty Enter (start recording).
            try:
                while select.select([sys.stdin], [], [], 0)[0]:
                    if not sys.stdin.readline():
                        break
            except Exception:
                pass

            stripped = user_input.strip()

            if stripped.startswith("/"):
                cmd_lower = stripped.lower()
                if cmd_lower == "/mode" or cmd_lower.startswith("/mode "):
                    mode = cmd_lower[len("/mode"):].strip()
                    if not mode:
                        print(f"{C_DIM}Current mode: voice. Use '/mode text' to switch.{C_RESET}\n")
                    elif mode == "text":
                        print(f"{C_DIM}Switching to text mode.{C_RESET}\n")
                        return
                    elif mode == "voice":
                        print(f"{C_DIM}Already in voice mode.{C_RESET}\n")
                    else:
                        print(f"{C_DIM}Unknown mode: {mode}. Use '/mode voice' or '/mode text'.{C_RESET}\n")
                    continue

                result = handle_command(session, stripped)
                if result == "exit":
                    session.end()
                    print(f"{C_DIM}Goodbye!{C_RESET}")
                    return "exit"
                if result == "handled":
                    continue
                print(f"{C_DIM}Unknown command: {stripped}. Type /help for a list.{C_RESET}\n")
                continue

            text = stripped or _listen_and_transcribe(audio, stt)
            if text:
                _speak_turn(session, text, pipeline, watcher)
                print()
    finally:
        session.voice_mode = False
        if stt is not None:
            with suppress_stdout_stderr():
                del stt
