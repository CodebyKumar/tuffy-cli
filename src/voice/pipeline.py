"""The speak half of voice mode: tokens -> sentences -> TTS thread -> player thread.

Generation, synthesis and playback overlap, so speech starts at the first
sentence rather than after the whole reply. stop() cuts all stages (barge-in)."""

import queue
import re
import threading

from src.cli.display import C_DIM, C_RESET, C_WARN

# --- text -> speakable segments -----------------------------------------------

_END = re.compile(r"[.!?…]+[\"'”’)\]]*(?:\s|$)|\n+")
_CLAUSE = re.compile(r"[,;:—](?=\s)")
_ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "prof", "st", "vs", "etc", "e.g", "i.e", "no", "approx"}
_FIRST_MIN = 12         # the opening segment may be short ("Sure.") for low latency
_MIN = 28               # later short sentences are merged so speech is not choppy
_FIRST_CLAUSE_AT = 30   # opening segment may end at a comma once this long
_MAX = 220              # cut at a space past this length


class Segmenter:
    """Cuts a token stream into segments to synthesize."""

    def __init__(self):
        self._buf = ""
        self._emitted = 0

    def feed(self, text: str) -> list[str]:
        self._buf += text
        return self._drain(final=False)

    def flush(self) -> list[str]:
        return self._drain(final=True)

    def _emit(self, out: list, cut: int) -> None:
        segment, self._buf = self._buf[:cut].strip(), self._buf[cut:]
        if segment:
            out.append(segment)
            self._emitted += 1

    def _drain(self, final: bool) -> list[str]:
        out: list[str] = []
        while True:
            cut = self._find_cut(final)
            if cut is None:
                break
            self._emit(out, cut)
        if final:
            self._emit(out, len(self._buf))
        return out

    def _find_cut(self, final: bool) -> int | None:
        floor = _FIRST_MIN if self._emitted == 0 else _MIN
        for m in _END.finditer(self._buf):
            if m.end() == len(self._buf) and not final and not m.group().endswith("\n"):
                continue    # more text may follow: "3." might become "3.5"
            if len(self._buf[:m.end()].strip()) < floor:
                continue
            words = self._buf[:m.start()].split()
            if m.group().startswith(".") and words and words[-1].lower().rstrip(".") in _ABBREVIATIONS:
                continue
            return m.end()
        if self._emitted == 0:
            for m in _CLAUSE.finditer(self._buf):
                if m.end() >= _FIRST_CLAUSE_AT:
                    return m.end()
        if len(self._buf) > _MAX:
            return self._buf.rfind(" ", 0, _MAX) + 1 or _MAX
        return None


def clean_text_for_speech(text: str) -> str:
    """Strips markdown and formatting so that text-to-speech sounds natural."""
    text = re.sub(r"```[\s\S]*?```", " [code block omitted] ", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"(?<!\w)__([^_]+)__(?!\w)", r"\1", text)
    text = re.sub(r"(?<!\w)_([^_]+)_(?!\w)", r"\1", text)
    text = re.sub(r"^#+\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "a link", text)
    return re.sub(r"\s+", " ", text).strip()


# --- the pipeline ---------------------------------------------------------------

_SENTENCE_END = object()


class SpeechPipeline:
    """begin(), then feed() per token, end(), wait(); stop() is the barge-in cut."""

    def __init__(self, tts, speaker):
        self.tts = tts              # replaced when '/network' changes the engine
        self._speaker = speaker
        self._segmenter = Segmenter()
        self._text_q: queue.Queue = queue.Queue()
        self._pcm_q: queue.Queue = queue.Queue(maxsize=64)   # keeps synthesis from running far ahead
        self._stop = threading.Event()
        self._epoch = 0             # bumped by begin()/stop() so stale work is dropped
        self._outstanding = 0       # segments queued but not yet played
        self._cv = threading.Condition()
        self._warned = False
        for target in (self._synth_loop, self._play_loop):
            threading.Thread(target=target, daemon=True).start()

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    def begin(self) -> None:
        with self._cv:
            self._epoch += 1
            self._outstanding = 0
        self._stop.clear()
        self._segmenter = Segmenter()
        self._warned = False

    def feed(self, text: str) -> None:
        self._enqueue(self._segmenter.feed(text))

    def end(self) -> None:
        self._enqueue(self._segmenter.flush())

    def _enqueue(self, segments: list[str]) -> None:
        for seg in segments:
            spoken = clean_text_for_speech(seg)
            if spoken and not self._stop.is_set():
                with self._cv:
                    self._outstanding += 1
                    self._text_q.put((self._epoch, spoken))

    def wait(self, interrupt: threading.Event | None = None) -> None:
        """Blocks until played, stopped, or `interrupt` is set."""
        with self._cv:
            while not (self._outstanding <= 0 or self._stop.is_set()
                       or (interrupt is not None and interrupt.is_set())):
                self._cv.wait(0.05)

    def stop(self) -> None:
        self._stop.set()
        with self._cv:
            self._epoch += 1
            self._outstanding = 0
            self._cv.notify_all()
        for q in (self._text_q, self._pcm_q):
            try:
                while True:
                    q.get_nowait()
            except queue.Empty:
                pass
        self._speaker.abort()

    # -- stages ---------------------------------------------------------------

    def _current(self, epoch: int) -> bool:
        return epoch == self._epoch and not self._stop.is_set()

    def _synth_loop(self) -> None:
        while True:
            epoch, text = self._text_q.get()
            if not self._current(epoch):
                continue
            try:
                for chunk in self.tts.synthesize(text):
                    if not self._current(epoch):
                        break
                    self._pcm_q.put((epoch, chunk, self.tts.sample_rate))
            except Exception as e:
                if not self._warned:
                    self._warned = True
                    print(f"\n{C_WARN}Speech synthesis failed: {e}{C_RESET}")
            self._pcm_q.put((epoch, _SENTENCE_END, 0))

    def _play_loop(self) -> None:
        while True:
            epoch, chunk, rate = self._pcm_q.get()
            if not self._current(epoch):
                continue
            if chunk is _SENTENCE_END:
                self._speaker.end_sentence(self._stop)
                with self._cv:
                    if epoch == self._epoch:
                        self._outstanding -= 1
                        self._cv.notify_all()
            else:
                self._speaker.write(chunk, rate, self._stop)
