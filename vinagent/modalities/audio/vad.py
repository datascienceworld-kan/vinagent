"""Voice activity detection: is this audio frame speech?"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from vinagent.modalities.audio.audio_stream import AudioFrame, rms_dbfs


class VoiceActivityDetector(ABC):
    """Classifies frames as speech or not. Instances keep per-stream state,
    so use one per audio stream."""

    @abstractmethod
    def is_speech(self, frame: AudioFrame) -> bool: ...

    def reset(self) -> None:
        """Forget state learned from earlier audio."""


class EnergyVAD(VoiceActivityDetector):
    """Speech when the frame is loud enough, relative to a learned noise floor.

    A frame is speech when its level exceeds both ``threshold_db`` and
    ``noise floor + margin_db``. The noise floor follows the quietest recent
    audio: it falls quickly towards quieter frames (``noise_fall``) and rises
    slowly towards louder ones (``noise_rise``, per 20 ms frame). Steady
    background noise louder than ``threshold_db`` (fans, traffic) is
    therefore learned within a few seconds instead of being taken for
    endless speech, while the pauses between words keep the floor low during
    conversation. The floor starts at ``threshold_db - margin_db`` so speech
    at the very start of a stream is detected.

    Simple and dependency-free; for noisy environments plug in a model-based
    detector (e.g. Silero, WebRTC VAD) implementing VoiceActivityDetector.
    """

    def __init__(
        self,
        threshold_db: float = -45.0,
        margin_db: float = 12.0,
        adaptive: bool = True,
        noise_rise: float = 0.005,
        noise_fall: float = 0.3,
    ):
        self.threshold_db = threshold_db
        self.margin_db = margin_db
        self.adaptive = adaptive
        self.noise_rise = noise_rise
        self.noise_fall = noise_fall
        self.reset()

    def threshold(self) -> float:
        if self.adaptive:
            return max(self.threshold_db, self.noise_floor_db + self.margin_db)
        return self.threshold_db

    def is_speech(self, frame: AudioFrame) -> bool:
        level = rms_dbfs(frame.data, frame.format.sample_width)
        self.last_level_db = level
        speech = level > self.threshold()
        if self.adaptive:
            rate = self.noise_fall if level < self.noise_floor_db else self.noise_rise
            self.noise_floor_db += rate * (level - self.noise_floor_db)
        return speech

    def reset(self) -> None:
        self.noise_floor_db: float = self.threshold_db - self.margin_db
        self.last_level_db: Optional[float] = None
