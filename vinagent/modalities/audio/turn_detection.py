"""Turn detection (endpointing): when does the user start and stop talking?

``TurnDetector`` consumes fixed-size frames, asks a VAD about each, and emits

* ``SpeechStarted`` once speech lasted ``min_speech_ms`` (brief clicks and
  bumps are ignored); voice agents use it for barge-in;
* ``SpeechEnded`` with the utterance audio after ``end_silence_ms`` of
  silence, after ``max_utterance_ms``, or when the stream ends.

The utterance includes ``pre_roll_ms`` of audio before the detected start
(so the first syllable is not clipped) and at most ``keep_silence_ms`` of the
trailing silence.
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Union

from vinagent.modalities.audio.audio_stream import AudioFormat, AudioFrame
from vinagent.modalities.audio.vad import VoiceActivityDetector


@dataclass(frozen=True)
class SpeechStarted:
    timestamp_ms: float


@dataclass(frozen=True)
class SpeechEnded:
    audio: bytes
    start_ms: float
    end_ms: float
    format: AudioFormat
    reason: str  # "silence", "max_duration" or "end_of_stream"

    @property
    def duration_ms(self) -> float:
        return self.format.duration_ms(len(self.audio))


TurnEvent = Union[SpeechStarted, SpeechEnded]


class _State(enum.Enum):
    SILENT = "silent"
    STARTING = "starting"
    SPEAKING = "speaking"


class TurnDetector:
    def __init__(
        self,
        vad: VoiceActivityDetector,
        frame_ms: int = 20,
        min_speech_ms: int = 200,
        end_silence_ms: int = 700,
        pre_roll_ms: int = 300,
        keep_silence_ms: int = 200,
        max_utterance_ms: int = 30_000,
        start_gap_ms: int = 100,
    ):
        if end_silence_ms < frame_ms or min_speech_ms < frame_ms:
            raise ValueError("durations must be at least one frame long")
        self.vad = vad
        self.frame_ms = frame_ms
        self.min_speech_ms = min_speech_ms
        self.end_silence_ms = end_silence_ms
        self.keep_silence_ms = keep_silence_ms
        self.max_utterance_ms = max_utterance_ms
        self.start_gap_ms = start_gap_ms
        self._pre_roll: Deque[AudioFrame] = deque(
            maxlen=max(1, pre_roll_ms // frame_ms)
        )
        self._reset()

    @property
    def speaking(self) -> bool:
        return self._state == _State.SPEAKING

    def _reset(self) -> None:
        self._state = _State.SILENT
        self._frames: List[AudioFrame] = []
        self._speech_ms = 0
        self._silence_ms = 0

    def process(self, frame: AudioFrame) -> List[TurnEvent]:
        speech = self.vad.is_speech(frame)
        if self._state == _State.SILENT:
            if speech:
                self._state = _State.STARTING
                self._frames = [frame]
                self._speech_ms = self.frame_ms
                self._silence_ms = 0
                return self._maybe_start()
            self._pre_roll.append(frame)
            return []

        self._frames.append(frame)
        if speech:
            self._speech_ms += self.frame_ms
            self._silence_ms = 0
        else:
            self._silence_ms += self.frame_ms

        if self._state == _State.STARTING:
            if self._silence_ms > self.start_gap_ms:
                # a blip, not speech: its frames become pre-roll
                for f in self._frames:
                    self._pre_roll.append(f)
                self._reset()
                return []
            return self._maybe_start()

        # SPEAKING
        if self._silence_ms >= self.end_silence_ms:
            return [self._end("silence")]
        if self._utterance_ms() >= self.max_utterance_ms:
            return [self._end("max_duration")]
        return []

    def flush(self) -> List[TurnEvent]:
        """End of stream: close an utterance in progress."""
        if self._state == _State.SPEAKING:
            return [self._end("end_of_stream")]
        self._reset()
        return []

    # ------------------------------------------------------------------
    def _maybe_start(self) -> List[TurnEvent]:
        if self._speech_ms < self.min_speech_ms:
            return []
        self._state = _State.SPEAKING
        self._frames = list(self._pre_roll) + self._frames
        self._pre_roll.clear()
        return [SpeechStarted(self._frames[0].timestamp_ms)]

    def _utterance_ms(self) -> int:
        return len(self._frames) * self.frame_ms

    def _end(self, reason: str) -> SpeechEnded:
        frames = self._frames
        trailing = self._silence_ms // self.frame_ms
        keep = self.keep_silence_ms // self.frame_ms
        if trailing > keep:
            frames = frames[: len(frames) - (trailing - keep)]
        event = SpeechEnded(
            audio=b"".join(f.data for f in frames),
            start_ms=frames[0].timestamp_ms,
            end_ms=frames[-1].timestamp_ms + self.frame_ms,
            format=frames[0].format,
            reason=reason,
        )
        self._reset()
        return event
