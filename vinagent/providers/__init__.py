"""Concrete providers for modality interfaces and local models.

Heavy libraries (transformers, eliana-asr, f5-tts) are imported only when a
provider loads its model, so importing this package stays cheap.
"""

from vinagent.providers.eliana_stt import ElianaSTT
from vinagent.providers.f5_tts import F5TTSVietnamese
from vinagent.providers.huggingface_llm import HuggingFaceChatModel
from vinagent.providers.openai_audio import OpenAISTT, OpenAITTS

__all__ = [
    "OpenAISTT",
    "OpenAITTS",
    "HuggingFaceChatModel",
    "ElianaSTT",
    "F5TTSVietnamese",
]
