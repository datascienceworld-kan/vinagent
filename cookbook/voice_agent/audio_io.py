"""Microphone and speaker for the voice agent.

The pipeline takes PCM16 mono 16 kHz in 20 ms frames and returns PCM16 mono
24 kHz. Both microphones share one interface (an async iterator of bytes):

* ``simulated_microphone``: plays existing audio at real-time pace, as if the
  user were speaking into the mic;
* ``live_microphone``: a real microphone through ``sounddevice``.

``Speaker`` plays each audio chunk as soon as it arrives.
"""

from __future__ import annotations

import asyncio
import queue
import threading
from pathlib import Path
from typing import AsyncIterator, Optional, Union

import numpy as np

from vinagent.modalities.audio import PCM16_MONO_16K, AudioFormat, wav_to_pcm
from vinagent.providers.f5_tts import float_to_pcm16, resample_linear


def to_pcm16_16k(pcm: bytes, fmt: AudioFormat) -> bytes:
    """PCM16 at any rate -> PCM16 mono 16 kHz (the pipeline input)."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    if fmt.channels > 1:
        samples = samples.reshape(-1, fmt.channels).mean(axis=1)
    return float_to_pcm16(resample_linear(samples, fmt.sample_rate, 16_000))


def load_wav_16k(path: Union[str, Path]) -> bytes:
    pcm, fmt = wav_to_pcm(Path(path).read_bytes())
    return to_pcm16_16k(pcm, fmt)


async def simulated_microphone(
    pcm: bytes,
    frame_ms: int = 20,
    trailing_silence_ms: int = 1200,
    realtime: bool = True,
) -> AsyncIterator[bytes]:
    """Play 16 kHz PCM like a microphone: 20 ms frames at real-time pace, then
    some silence so the pipeline knows the user has finished speaking."""
    frame = PCM16_MONO_16K.frame_bytes(frame_ms)
    audio = pcm + bytes(PCM16_MONO_16K.frame_bytes(trailing_silence_ms))
    for i in range(0, len(audio), frame):
        yield audio[i : i + frame]
        if realtime:
            await asyncio.sleep(frame_ms / 1000)


async def live_microphone(seconds: float, frame_ms: int = 20) -> AsyncIterator[bytes]:
    """A real microphone for ``seconds`` seconds (needs ``pip install sounddevice``).

    The sounddevice callback runs on its own thread; frames are handed to the
    event loop through an asyncio.Queue.
    """
    import sounddevice as sd

    loop = asyncio.get_running_loop()
    frames: asyncio.Queue = asyncio.Queue()
    samples_per_frame = PCM16_MONO_16K.sample_rate * frame_ms // 1000

    def callback(data, _frames, _time, status):
        loop.call_soon_threadsafe(frames.put_nowait, bytes(data))

    total = int(seconds * 1000 / frame_ms)
    with sd.RawInputStream(
        samplerate=PCM16_MONO_16K.sample_rate,
        channels=1,
        dtype="int16",
        blocksize=samples_per_frame,
        callback=callback,
    ):
        for _ in range(total):
            yield await frames.get()


class Speaker:
    """Play PCM as soon as it arrives, on a background thread.

    Without ``sounddevice`` (or with ``enabled=False``) playback is skipped;
    the audio is still kept in the result to listen to later.
    """

    def __init__(self, fmt: AudioFormat, enabled: bool = True):
        self.fmt = fmt
        self._queue: "queue.Queue[Optional[bytes]]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self.enabled = enabled
        if enabled:
            try:
                import sounddevice  # noqa: F401
            except (ImportError, OSError):  # OSError: PortAudio missing (e.g. Colab)
                print("(sounddevice not available: skipping live playback)")
                self.enabled = False

    def start(self) -> "Speaker":
        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def play(self, chunk: bytes) -> None:
        if self._thread is not None:
            self._queue.put(chunk)

    def flush(self) -> None:
        """Drop audio not played yet (the user talked over the agent)."""
        while not self._queue.empty():
            self._queue.get_nowait()

    def stop(self, interrupt: bool = False) -> None:
        """Wait until playback ends (or drop the rest if ``interrupt``)."""
        if self._thread is None:
            return
        if interrupt:
            self.flush()
        self._queue.put(None)
        self._thread.join()
        self._thread = None

    def _run(self) -> None:
        import sounddevice as sd

        with sd.RawOutputStream(
            samplerate=self.fmt.sample_rate, channels=self.fmt.channels, dtype="int16"
        ) as stream:
            while (chunk := self._queue.get()) is not None:
                stream.write(chunk)
