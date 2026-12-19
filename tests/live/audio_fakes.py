"""Synthetic audio and fake speech providers for the audio tests."""

import asyncio
import math
import sys
from array import array

from vinagent.modalities.audio import (
    PCM16_MONO_16K,
    AudioFormat,
    STTProvider,
    Transcript,
    TTSProvider,
)

RATE = PCM16_MONO_16K.sample_rate


def tone(ms, amplitude=8000, freq=440.0, rate=RATE):
    """A sine wave: loud enough for the energy VAD to call it speech."""
    n = rate * ms // 1000
    samples = array(
        "h",
        (int(amplitude * math.sin(2 * math.pi * freq * i / rate)) for i in range(n)),
    )
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def silence(ms, rate=RATE):
    return bytes(rate * ms // 1000 * 2)


def noise(ms, amplitude=300, rate=RATE):
    """Low-level deterministic hiss (background noise)."""
    n = rate * ms // 1000
    samples = array(
        "h", (((i * 7919) % 2001 - 1000) * amplitude // 1000 for i in range(n))
    )
    if sys.byteorder == "big":
        samples.byteswap()
    return samples.tobytes()


def utterance(speech_ms=500, before_ms=300, after_ms=800):
    return silence(before_ms) + tone(speech_ms) + silence(after_ms)


async def stream_of(data, chunk=1000):
    for i in range(0, len(data), chunk):
        yield data[i : i + chunk]


class MicStream:
    """An async PCM stream the test feeds while the agent listens."""

    def __init__(self, chunk=640):
        self.queue = asyncio.Queue()
        self.chunk = chunk

    def push(self, data):
        for i in range(0, len(data), self.chunk):
            self.queue.put_nowait(data[i : i + self.chunk])

    def close(self):
        self.queue.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self):
        item = await self.queue.get()
        if item is None:
            raise StopAsyncIteration
        return item


class FakeSTT(STTProvider):
    """Returns scripted transcripts in order; records what it received."""

    def __init__(self, texts=("hello",), fail_on=()):
        self.texts = list(texts)
        self.fail_on = set(fail_on)
        self.calls = []

    async def transcribe(self, audio, format):
        index = len(self.calls)
        self.calls.append((len(audio), format))
        if index in self.fail_on:
            raise RuntimeError("stt unavailable")
        text = self.texts[index] if index < len(self.texts) else ""
        return Transcript(text=text, language="en")


class FakeTTS(TTSProvider):
    """Speaks each sentence as two chunks of fake PCM; can be made slow."""

    output_format = AudioFormat(24_000, 1, 2)

    def __init__(self, delay=0.0, gate=None):
        self.sentences = []
        self.delay = delay
        self.gate = gate
        self.started = asyncio.Event()

    async def synthesize(self, text):
        self.sentences.append(text)
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        for part in (b"\x01\x00" * 4, b"\x02\x00" * 4):
            if self.delay:
                await asyncio.sleep(self.delay)
            yield part
