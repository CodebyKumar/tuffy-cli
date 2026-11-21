"""Dual-driver audio utilities for capturing mic input and playing speaker output.

Compatible with macOS and Linux (including Jetson Orin Nano).
Probes for sounddevice/soundfile libraries, falling back to subprocess calls
to native ALSA utilities (arecord, aplay) on Linux or afplay on macOS.
"""

import os
import queue
import select
import sys
import tempfile
import subprocess
import time
from dataclasses import dataclass

try:
    import sounddevice as sd
    import numpy as np
    import soundfile as sf
    HAS_AUDIO_LIBS = True
except ImportError:
    HAS_AUDIO_LIBS = False

_SAMPLE_RATE = 16000  # Whisper STT expected sample rate
_BLOCK = 512          # 32 ms per capture block

# Endpointing
_END_SILENCE_S = 0.9
_MIN_SPEECH_S = 0.25      # voiced audio needed before a pause ends the turn
_NO_SPEECH_TIMEOUT_S = 10.0
_MAX_RECORD_S = 45.0
_PRE_ROLL_S = 0.3         # audio kept before the first voiced block
_VOICE_FLOOR = 0.012      # RMS below this is never speech
C_DIM = "\033[2m"
C_RESET = "\033[0m"


@dataclass
class Capture:
    pcm: "np.ndarray"   # float32 mono 16 kHz, trimmed to the speech
    peak: float         # ~0 means the mic returned silence
    speech: bool        # a voiced stretch was detected


def _enter_pressed() -> bool:
    """True if Enter was pressed (consumes the line). POSIX only."""
    try:
        if select.select([sys.stdin], [], [], 0)[0]:
            sys.stdin.readline()
            return True
    except Exception:
        pass
    return False


class AudioInterface:
    def __init__(self):
        self.use_fallback = not HAS_AUDIO_LIBS
        if HAS_AUDIO_LIBS:
            try:
                # Test query of default device to confirm PortAudio is working
                sd.query_devices(kind='input')
            except Exception:
                print(f"{C_DIM}[audio] sounddevice initialization failed. Falling back to native system commands.{C_RESET}")
                self.use_fallback = True

    def listen(self) -> Capture:
        """Records until the speaker pauses or Enter is pressed."""
        if not self.use_fallback:
            try:
                return self._listen_sounddevice()
            except Exception as e:
                print(f"{C_DIM}[audio] sounddevice record error ({e}). Trying fallback...{C_RESET}")
                self.use_fallback = True
        pcm = self._record_fallback()
        peak = float(np.abs(pcm).max()) if len(pcm) else 0.0
        return Capture(pcm, peak, peak > _VOICE_FLOOR)

    def _listen_sounddevice(self) -> Capture:
        blocks: "queue.Queue" = queue.Queue()

        def callback(indata, frames, time_info, status):
            blocks.put(indata[:, 0].copy())

        audio = []                  # every block, so pre-roll is available
        peak = 0.0
        noise = None                # slow-tracking ambient RMS estimate
        first_voice = None          # sample index of the first voiced block
        last_voice = 0
        voiced = 0
        total = 0
        with sd.InputStream(samplerate=_SAMPLE_RATE, channels=1, dtype="float32",
                            blocksize=_BLOCK, callback=callback):
            while True:
                if _enter_pressed():
                    break
                try:
                    block = blocks.get(timeout=0.05)
                except queue.Empty:
                    continue
                audio.append(block)
                total += len(block)
                peak = max(peak, float(np.abs(block).max()))
                rms = float(np.sqrt(np.mean(block * block)))
                noise = rms if noise is None else min(rms, noise * 1.001)
                # Capped so speech in the first block cannot push the threshold out of reach.
                if rms > max(_VOICE_FLOOR, min(4 * noise, 0.05)):
                    if first_voice is None:
                        first_voice = total - len(block)
                    last_voice = total
                    voiced += len(block)
                if first_voice is None:
                    if total > _NO_SPEECH_TIMEOUT_S * _SAMPLE_RATE:
                        break
                elif (voiced > _MIN_SPEECH_S * _SAMPLE_RATE
                      and total - last_voice > _END_SILENCE_S * _SAMPLE_RATE):
                    break
                if total > _MAX_RECORD_S * _SAMPLE_RATE:
                    break

        if not audio:
            return Capture(np.array([], dtype=np.float32), 0.0, False)
        pcm = np.concatenate(audio)
        if first_voice is not None:
            pcm = pcm[max(0, first_voice - int(_PRE_ROLL_S * _SAMPLE_RATE)):]
        return Capture(pcm, peak, first_voice is not None)

    def _record_fallback(self) -> "np.ndarray":
        import numpy as np
        
        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        is_mac = sys.platform == "darwin"
        
        # Start recording subprocess
        if is_mac:
            # macOS has no default CLI recorder like arecord. Try 'rec' (from sox) if installed.
            print(f"{C_DIM}[audio] Fallback recording uses 'rec' (Sox). Press Enter to stop.{C_RESET}")
            cmd = ["rec", "-q", "-r", str(_SAMPLE_RATE), "-c", "1", "-b", "16", temp_path]
        else:
            # Linux/Jetson ALSA utility
            print(f"{C_DIM}[audio] Fallback recording uses ALSA 'arecord'. Press Enter to stop.{C_RESET}")
            cmd = ["arecord", "-q", "-f", "S16_LE", "-r", str(_SAMPLE_RATE), "-c", "1", temp_path]

        try:
            proc = subprocess.Popen(cmd)
        except FileNotFoundError:
            if is_mac:
                raise RuntimeError("No recording command available. Please install 'sox' or use sounddevice.")
            else:
                raise RuntimeError("ALSA 'arecord' command not found. Please install alsa-utils.")

        # Wait for Enter to stop recording
        try:
            input()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                proc.kill()

        # Load file and convert to float32 np.ndarray
        if not os.path.exists(temp_path) or os.path.getsize(temp_path) < 44:
            # WAV header is 44 bytes
            try:
                os.remove(temp_path)
            except OSError:
                pass
            return np.array([], dtype=np.float32)

        try:
            if HAS_AUDIO_LIBS:
                data, sr = sf.read(temp_path, dtype='float32')
                return data
            else:
                # Basic WAV parser if soundfile library is missing
                with open(temp_path, "rb") as f:
                    f.seek(44)  # Skip standard WAV header
                    pcm_data = f.read()
                int16 = np.frombuffer(pcm_data, dtype="<i2")
                return int16.astype(np.float32) / 32768.0
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

    def _play_fallback(self, pcm_chunks, sample_rate: int, stop_event=None) -> None:
        import numpy as np

        fd, temp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        # Buffer all chunks to write a single WAV file
        full_audio_list = []
        for chunk in pcm_chunks:
            if stop_event and stop_event.is_set():
                try:
                    os.remove(temp_path)
                except OSError:
                    pass
                return
            full_audio_list.append(chunk)

        full_audio = b"".join(full_audio_list)
        if not full_audio:
            try:
                os.remove(temp_path)
            except OSError:
                pass
            return

        # Write simple WAV file manually (so we don't depend on soundfile/sf)
        num_channels = 1
        bytes_per_sample = 2
        byte_rate = sample_rate * num_channels * bytes_per_sample
        block_align = num_channels * bytes_per_sample
        data_size = len(full_audio)
        
        # Build 44-byte WAV header
        header = bytearray(44)
        header[0:4] = b"RIFF"
        header[4:8] = (36 + data_size).to_bytes(4, "little")
        header[8:12] = b"WAVE"
        header[12:16] = b"fmt "
        header[16:20] = (16).to_bytes(4, "little")  # Subchunk1Size
        header[20:22] = (1).to_bytes(2, "little")   # AudioFormat (PCM)
        header[22:24] = (num_channels).to_bytes(2, "little")
        header[24:28] = (sample_rate).to_bytes(4, "little")
        header[28:32] = (byte_rate).to_bytes(4, "little")
        header[32:34] = (block_align).to_bytes(2, "little")
        header[34:36] = (bytes_per_sample * 8).to_bytes(2, "little")
        header[36:40] = b"data"
        header[40:44] = (data_size).to_bytes(4, "little")

        with open(temp_path, "wb") as f:
            f.write(header)
            f.write(full_audio)

        is_mac = sys.platform == "darwin"
        if is_mac:
            cmd = ["afplay", temp_path]
        else:
            # Linux/Jetson ALSA utility
            cmd = ["aplay", "-q", temp_path]

        try:
            proc = subprocess.Popen(cmd)
            while proc.poll() is None:
                if stop_event and stop_event.is_set():
                    proc.terminate()
                    proc.wait()
                    break
                time.sleep(0.05)
        except Exception as e:
            print(f"{C_DIM}[audio] Playback failed: {e}{C_RESET}", file=sys.stderr)
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass


class Speaker:
    """One output stream for the whole reply; abort() cuts the sound at once.
    Without sounddevice it plays each sentence through aplay/afplay instead."""

    def __init__(self, audio: AudioInterface):
        self._audio = audio
        self._stream = None
        self._rate = None
        self._pending: list = []

    def write(self, pcm: bytes, rate: int, stop_event) -> None:
        self._rate = rate
        if self._audio.use_fallback:
            self._pending.append(pcm)
            return
        try:
            if self._stream is None or self._stream.samplerate != rate:
                self.close()
                self._stream = sd.RawOutputStream(samplerate=rate, channels=1, dtype="int16", latency="low")
                self._stream.start()
            self._stream.write(pcm)
        except Exception as e:
            if not stop_event.is_set():     # abort() mid-write also lands here
                print(f"{C_DIM}[audio] sounddevice play error ({e}). Using fallback...{C_RESET}", file=sys.stderr)
                self._audio.use_fallback = True
            self.close()

    def end_sentence(self, stop_event) -> None:
        if self._pending:
            pending, self._pending = self._pending, []
            self._audio._play_fallback(pending, self._rate, stop_event)

    def abort(self) -> None:
        self._pending = []
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:
                pass

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
