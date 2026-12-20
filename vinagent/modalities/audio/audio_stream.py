"""PCM audio primitives: formats, frames, levels and WAV encoding.

All audio is linear PCM, signed, little-endian. Pure Python (``array`` and
``wave``) keeps these helpers dependency-free; frames are small (20 ms), so
this is fast enough for real-time use.
"""

from __future__ import annotations

import io
import math
import sys
import wave
from array import array
from dataclasses import dataclass
from typing import AsyncIterable, AsyncIterator, Dict, List

_TYPECODES = {1: "b", 2: "h", 4: "i"}


@dataclass(frozen=True)
class AudioFormat:
    sample_rate: int = 16_000
    channels: int = 1
    sample_width: int = 2  # bytes per sample

    def __post_init__(self) -> None:
        if self.sample_width not in _TYPECODES:
            raise ValueError("sample_width must be 1, 2 or 4 bytes")
        if self.sample_rate <= 0 or self.channels <= 0:
            raise ValueError("sample_rate and channels must be positive")

    @property
    def bytes_per_second(self) -> int:
        return self.sample_rate * self.channels * self.sample_width

    @property
    def block_align(self) -> int:
        """Bytes per sample frame (one sample for every channel)."""
        return self.channels * self.sample_width

    def frame_bytes(self, frame_ms: int) -> int:
        return self.sample_rate * frame_ms // 1000 * self.block_align

    def duration_ms(self, num_bytes: int) -> float:
        return num_bytes * 1000.0 / self.bytes_per_second

    def to_dict(self) -> Dict[str, object]:
        return {
            "encoding": f"pcm_s{self.sample_width * 8}le",
            "sample_rate": self.sample_rate,
            "channels": self.channels,
        }


PCM16_MONO_16K = AudioFormat(16_000, 1, 2)
PCM16_MONO_24K = AudioFormat(24_000, 1, 2)


@dataclass(frozen=True)
class AudioFrame:
    data: bytes
    timestamp_ms: float
    format: AudioFormat = PCM16_MONO_16K

    @property
    def duration_ms(self) -> float:
        return self.format.duration_ms(len(self.data))


class FrameChunker:
    """Turns arbitrarily sized byte chunks into fixed-duration frames."""

    def __init__(self, format: AudioFormat = PCM16_MONO_16K, frame_ms: int = 20):
        self.format = format
        self.frame_ms = frame_ms
        self.frame_size = format.frame_bytes(frame_ms)
        if self.frame_size == 0:
            raise ValueError("frame_ms too small for this sample rate")
        self._buffer = bytearray()
        self._position_ms = 0.0

    def feed(self, chunk: bytes) -> List[AudioFrame]:
        self._buffer.extend(chunk)
        frames = []
        while len(self._buffer) >= self.frame_size:
            data = bytes(self._buffer[: self.frame_size])
            del self._buffer[: self.frame_size]
            frames.append(AudioFrame(data, self._position_ms, self.format))
            self._position_ms += self.frame_ms
        return frames

    def flush(self) -> List[AudioFrame]:
        """Emit the remainder padded with silence (if any)."""
        if not self._buffer:
            return []
        data = bytes(self._buffer) + bytes(self.frame_size - len(self._buffer))
        self._buffer.clear()
        frame = AudioFrame(data, self._position_ms, self.format)
        self._position_ms += self.frame_ms
        return [frame]


async def iter_frames(
    audio: AsyncIterable[bytes],
    format: AudioFormat = PCM16_MONO_16K,
    frame_ms: int = 20,
) -> AsyncIterator[AudioFrame]:
    chunker = FrameChunker(format, frame_ms)
    async for chunk in audio:
        for frame in chunker.feed(chunk):
            yield frame
    for frame in chunker.flush():
        yield frame


def _samples(data: bytes, sample_width: int) -> array:
    samples = array(_TYPECODES[sample_width])
    usable = len(data) - len(data) % sample_width
    samples.frombytes(data[:usable])
    if sys.byteorder == "big":
        samples.byteswap()
    return samples


def rms(data: bytes, sample_width: int = 2) -> float:
    samples = _samples(data, sample_width)
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def rms_dbfs(data: bytes, sample_width: int = 2, floor_db: float = -100.0) -> float:
    """Level relative to full scale: 0 dBFS is the loudest possible signal."""
    value = rms(data, sample_width)
    full_scale = float(2 ** (8 * sample_width - 1))
    if value <= 0:
        return floor_db
    return max(floor_db, 20.0 * math.log10(value / full_scale))


def pcm_to_wav(pcm: bytes, format: AudioFormat = PCM16_MONO_16K) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(format.channels)
        wav.setsampwidth(format.sample_width)
        wav.setframerate(format.sample_rate)
        wav.writeframes(pcm)
    return buffer.getvalue()


def wav_to_pcm(wav_bytes: bytes) -> "tuple[bytes, AudioFormat]":
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        format = AudioFormat(wav.getframerate(), wav.getnchannels(), wav.getsampwidth())
        return wav.readframes(wav.getnframes()), format
