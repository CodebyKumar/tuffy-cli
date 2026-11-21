"""Voice speak-pipeline: segmentation, overlap of synthesis and playback,
and barge-in. Uses a fake TTS and speaker - no audio hardware or models."""

import threading
import time

from src.voice.pipeline import Segmenter, SpeechPipeline, clean_text_for_speech


def _segments(tokens):
    seg, out = Segmenter(), []
    for t in tokens:
        out += seg.feed(t)
    return out + seg.flush()


def test_segments_on_sentence_ends_and_merges_short_ones():
    text = "Sure, I can help with that. It is 3.5 miles away. Yes. Dr. Smith agrees with this plan."
    out = _segments(list(text))      # one char at a time, like a worst-case token stream
    assert out[0] == "Sure, I can help with that."
    assert "3.5 miles" in out[1]
    assert any("Dr. Smith" in s for s in out)
    assert " ".join(out) == text


def test_first_segment_can_break_at_a_clause_for_low_latency():
    out = _segments(["The weather today is sunny and warm, ", "with a light breeze from the west."])
    assert out[0].endswith("warm,")


def test_long_run_without_punctuation_is_cut():
    assert all(len(s) <= 221 for s in _segments(["word " * 100]))


def test_clean_text_strips_markdown_but_keeps_snake_case():
    assert clean_text_for_speech("**Bold** and `code` see https://x.io/a") == "Bold and code see a link"
    assert "home_city_name" in clean_text_for_speech("the key home_city_name")


class _FakeTTS:
    sample_rate = 16000

    def __init__(self, delay=0.0):
        self.delay, self.spoken = delay, []

    def synthesize(self, text):
        self.spoken.append(text)
        time.sleep(self.delay)
        yield b"\0\0" * 10


class _FakeSpeaker:
    def __init__(self, play_time=0.0):
        self.play_time, self.written, self.aborted = play_time, 0, 0

    def write(self, pcm, rate, stop):
        time.sleep(self.play_time)
        self.written += 1

    def end_sentence(self, stop):
        pass

    def abort(self):
        self.aborted += 1


def test_speaks_everything_fed_and_wait_returns():
    tts, spk = _FakeTTS(), _FakeSpeaker()
    pipe = SpeechPipeline(tts, spk)
    pipe.begin()
    for tok in ["Hello there, how are you today? ", "I am doing very well, thank you for asking."]:
        pipe.feed(tok)
    pipe.end()
    pipe.wait()
    assert len(tts.spoken) == 2 and spk.written == 2


def test_synthesis_overlaps_playback():
    """3 sentences, 0.2s to synthesize and 0.2s to play each: serial = 1.2s,
    pipelined = ~0.8s."""
    tts, spk = _FakeTTS(delay=0.2), _FakeSpeaker(play_time=0.2)
    pipe = SpeechPipeline(tts, spk)
    pipe.begin()
    start = time.time()
    pipe.feed("This is the first sentence here. This is the second sentence here. This is the third one here.")
    pipe.end()
    pipe.wait()
    assert time.time() - start < 1.1


def test_stop_drops_queued_speech_and_aborts_audio():
    tts, spk = _FakeTTS(delay=0.1), _FakeSpeaker(play_time=0.1)
    pipe = SpeechPipeline(tts, spk)
    pipe.begin()
    pipe.feed("First sentence is long enough. Second sentence is long enough. Third sentence is long enough.")
    pipe.end()
    time.sleep(0.05)
    pipe.stop()
    pipe.wait()                      # must not hang
    assert spk.aborted == 1
    time.sleep(0.4)
    assert spk.written < 3
    pipe.begin()                     # reusable after a stop
    pipe.feed("Fresh reply after the interruption.")
    pipe.end()
    pipe.wait()
    assert tts.spoken[-1] == "Fresh reply after the interruption."


def test_wait_returns_when_interrupt_event_is_set():
    pipe = SpeechPipeline(_FakeTTS(delay=5), _FakeSpeaker())
    pipe.begin()
    pipe.feed("A very long sentence that takes forever to synthesize.")
    pipe.end()
    interrupt = threading.Event()
    threading.Timer(0.1, interrupt.set).start()
    start = time.time()
    pipe.wait(interrupt)
    assert time.time() - start < 1
    pipe.stop()
