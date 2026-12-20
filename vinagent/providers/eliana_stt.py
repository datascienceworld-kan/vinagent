"""Vietnamese speech-to-text with Eliana-ASR (nhathoangdev/Eliana-ASR-1.0-vi).

Requires ``pip install eliana-asr``. The model is a 353M-parameter CTC
recogniser for Vietnamese; it returns lowercase text without punctuation and
accepts up to 28 seconds per call, so keep the pipeline's
``max_utterance_ms`` at or below 28000.

License: CC BY-NC-SA 4.0 (non-commercial), see the model card.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
from typing import Any, Optional

from vinagent.modalities.audio.audio_stream import AudioFormat, pcm_to_wav
from vinagent.modalities.audio.stt import STTProvider, Transcript

ELIANA_MAX_SECONDS = 28.0


class ElianaSTT(STTProvider):
    """STT provider backed by ``eliana_asr.ElianaASR``.

    Args:
        model_id: Hugging Face repo id or a local directory.
        device: e.g. "cuda"; None keeps the library default (CPU, fp32).
        model: An already loaded ElianaASR instance (skips loading).
    """

    def __init__(
        self,
        model_id: str = "nhathoangdev/Eliana-ASR-1.0-vi",
        device: Optional[str] = None,
        model: Any = None,
    ):
        self.model_id = model_id
        self.device = device
        self._model = model
        self._lock = threading.Lock()

    def load(self) -> Any:
        if self._model is None:
            try:
                from eliana_asr import ElianaASR
            except ImportError as e:
                raise ImportError("ElianaSTT needs: pip install eliana-asr") from e
            kwargs = {"device": self.device} if self.device else {}
            self._model = ElianaASR.from_pretrained(self.model_id, **kwargs)
        return self._model

    async def transcribe(self, audio: bytes, format: AudioFormat) -> Transcript:
        text = await asyncio.to_thread(self.transcribe_sync, audio, format)
        return Transcript(text=text, language="vi")

    def transcribe_sync(self, audio: bytes, format: AudioFormat) -> str:
        """Blocking transcription of PCM audio (any rate; resampled by the
        library to 16 kHz mono)."""
        if format.duration_ms(len(audio)) > ELIANA_MAX_SECONDS * 1000:
            raise ValueError(
                f"Eliana-ASR accepts at most {ELIANA_MAX_SECONDS:.0f} s per call; "
                "lower AudioPipeline(max_utterance_ms=...)"
            )
        handle, path = tempfile.mkstemp(suffix=".wav")
        try:
            with os.fdopen(handle, "wb") as f:
                f.write(pcm_to_wav(audio, format))
            with self._lock:
                result = self.load().transcribe(path)
        finally:
            os.unlink(path)
        text = (
            result if isinstance(result, str) else getattr(result, "text", str(result))
        )
        return text.strip()
