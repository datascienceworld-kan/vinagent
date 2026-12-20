"""Vietnamese text-to-speech with F5-TTS (hynt/F5-TTS-Vietnamese-ViVoice).

Requires the Vietnamese fork of F5-TTS (not the PyPI package)::

    git clone https://github.com/nguyenthienhy/F5-TTS-Vietnamese
    pip install -e ./F5-TTS-Vietnamese

F5-TTS clones the voice of a short reference recording, so it needs a
reference WAV and its exact transcript. Use your own voice or one you have
permission to use; the model card forbids impersonation.

The checkpoint repository has no ``vocab.txt``: its ``config.json`` is the
vocabulary (the card renames it). This provider copies it to ``vocab.txt``
in ``cache_dir`` and passes that to F5-TTS.

License: CC BY-NC-SA 4.0 (non-commercial), see the model card.
"""

from __future__ import annotations

import asyncio
import shutil
import sys
import threading
from array import array
from pathlib import Path
from typing import Any, AsyncIterator, Optional, Sequence, Union

from vinagent.modalities.audio.audio_stream import PCM16_MONO_24K, AudioFormat
from vinagent.modalities.audio.tts import TTSProvider
from vinagent.providers.device_lock import guard

F5_SAMPLE_RATE = 24_000


def float_to_pcm16(samples: Sequence[float]) -> bytes:
    """Float samples in [-1, 1] to little-endian 16-bit PCM."""
    try:
        import numpy as np

        data = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
        return (data * 32767.0).astype("<i2").tobytes()
    except ImportError:  # pragma: no cover - numpy is installed with F5-TTS
        pcm = array("h", (int(max(-1.0, min(1.0, s)) * 32767) for s in samples))
        if sys.byteorder == "big":
            pcm.byteswap()
        return pcm.tobytes()


def resample_linear(samples: Any, source_rate: int, target_rate: int) -> Any:
    if source_rate == target_rate:
        return samples
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32)
    duration = len(samples) / source_rate
    target = np.linspace(
        0, duration, int(round(duration * target_rate)), endpoint=False
    )
    source = np.arange(len(samples)) / source_rate
    return np.interp(target, source, samples).astype(np.float32)


class _SoundfileTorchaudio:
    """Stands in for ``torchaudio`` inside ``f5_tts.infer.utils_infer``.

    Recent torchaudio releases read audio files only through ``torchcodec``,
    whose build must match the installed torch exactly (a common breakage on
    Google Colab). F5-TTS only reads the reference WAV, so ``load`` uses
    soundfile instead; everything else (``transforms``...) is torchaudio's.
    """

    def __init__(self, torchaudio: Any):
        self._torchaudio = torchaudio

    def __getattr__(self, name: str) -> Any:
        return getattr(self._torchaudio, name)

    @staticmethod
    def load(path: Any, *args: Any, **kwargs: Any) -> "tuple[Any, int]":
        import soundfile as sf
        import torch

        data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sample_rate)


def _read_ref_audio_with_soundfile() -> None:
    from f5_tts.infer import utils_infer

    if not isinstance(utils_infer.torchaudio, _SoundfileTorchaudio):
        utils_infer.torchaudio = _SoundfileTorchaudio(utils_infer.torchaudio)


class F5TTSVietnamese(TTSProvider):
    """TTS provider backed by ``f5_tts.api.F5TTS`` with the ViVoice checkpoint.

    Args:
        ref_audio: Path to a 3-12 s reference WAV of the voice to use.
        ref_text: Exact transcript of ``ref_audio``.
        repo_id, ckpt_filename, vocab_filename: Checkpoint location: a Hub
            repo id or a local directory holding both files
            ("model_last_6000h.pt" with "config_6000h.json" selects the
            6000-hour variant).
        model: F5-TTS architecture name of the checkpoint.
        device: e.g. "cuda", "mps", "cpu"; None lets F5-TTS choose.
        speed, nfe_step: Speaking rate and diffusion steps (fewer steps are
            faster but rougher).
        lowercase: Lowercase input text, as in the training data.
        chunk_ms: Duration of each yielded PCM chunk.
        cache_dir: Where the generated ``vocab.txt`` is written.
        vocoder_local_path: Local directory of the Vocos vocoder
            (config.yaml, pytorch_model.bin); None downloads it from the Hub.
        engine: An already constructed F5TTS instance (skips loading).
    """

    output_format: AudioFormat = PCM16_MONO_24K

    def __init__(
        self,
        ref_audio: Union[str, Path],
        ref_text: str,
        repo_id: str = "hynt/F5-TTS-Vietnamese-ViVoice",
        ckpt_filename: str = "model_last.pt",
        vocab_filename: str = "config.json",
        model: str = "F5TTS_Base",
        device: Optional[str] = None,
        speed: float = 1.0,
        nfe_step: int = 32,
        lowercase: bool = True,
        chunk_ms: int = 100,
        cache_dir: Union[str, Path, None] = None,
        vocoder_local_path: Union[str, Path, None] = None,
        engine: Any = None,
    ):
        self.ref_audio = str(ref_audio)
        self.ref_text = ref_text
        self.repo_id = repo_id
        self.ckpt_filename = ckpt_filename
        self.vocab_filename = vocab_filename
        self.model = model
        self.device = device
        self.speed = speed
        self.nfe_step = nfe_step
        self.lowercase = lowercase
        self.chunk_ms = chunk_ms
        self.cache_dir = Path(
            cache_dir or Path.home() / ".cache" / "vinagent" / "f5-tts-vi"
        )
        self.vocoder_local_path = (
            str(vocoder_local_path) if vocoder_local_path else None
        )
        self._engine = engine
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def download(self) -> "tuple[str, str]":
        """Fetch the checkpoint and vocabulary; returns (ckpt_path, vocab_path)."""
        local = Path(self.repo_id)
        if local.is_dir():
            ckpt = str(local / self.ckpt_filename)
            vocab_source = str(local / self.vocab_filename)
        else:
            from huggingface_hub import hf_hub_download

            ckpt = hf_hub_download(self.repo_id, self.ckpt_filename)
            vocab_source = hf_hub_download(self.repo_id, self.vocab_filename)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(self.vocab_filename).stem
        vocab = self.cache_dir / (
            "vocab.txt" if stem == "config" else f"vocab_{stem}.txt"
        )
        if (
            not vocab.exists()
            or vocab.stat().st_size != Path(vocab_source).stat().st_size
        ):
            shutil.copyfile(vocab_source, vocab)
        return ckpt, str(vocab)

    def load(self) -> Any:
        if self._engine is None:
            try:
                from f5_tts.api import F5TTS
            except ImportError as e:
                raise ImportError(
                    "F5TTSVietnamese needs the F5-TTS Vietnamese fork: git clone "
                    "https://github.com/nguyenthienhy/F5-TTS-Vietnamese && "
                    "pip install -e ./F5-TTS-Vietnamese"
                ) from e
            _read_ref_audio_with_soundfile()
            ckpt, vocab = self.download()
            options = dict(ckpt_file=ckpt, vocab_file=vocab, device=self.device)
            if self.vocoder_local_path:
                options["vocoder_local_path"] = self.vocoder_local_path
            try:
                self._engine = F5TTS(model=self.model, **options)
            except TypeError:  # older F5-TTS releases name it model_type
                self._engine = F5TTS(model_type=self.model, **options)
        return self._engine

    # ------------------------------------------------------------------
    def prepare_text(self, text: str) -> str:
        text = " ".join(text.split())
        return text.lower() if self.lowercase else text

    def synthesize_sync(self, text: str) -> bytes:
        """Blocking synthesis of one sentence to 24 kHz PCM16."""
        text = self.prepare_text(text)
        if not text:
            return b""
        with self._lock, guard(self.device):
            wav, sample_rate, _ = self.load().infer(
                ref_file=self.ref_audio,
                ref_text=self.ref_text,
                gen_text=text,
                speed=self.speed,
                nfe_step=self.nfe_step,
                show_info=lambda *args, **kwargs: None,
            )
        wav = resample_linear(wav, int(sample_rate), self.output_format.sample_rate)
        return float_to_pcm16(wav)

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        pcm = await asyncio.to_thread(self.synthesize_sync, text)
        size = self.output_format.frame_bytes(self.chunk_ms)
        for start in range(0, len(pcm), size):
            yield pcm[start : start + size]
