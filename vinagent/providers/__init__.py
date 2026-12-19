"""Concrete providers for modality interfaces (speech-to-text, text-to-speech)."""

from vinagent.providers.openai_audio import OpenAISTT, OpenAITTS

__all__ = ["OpenAISTT", "OpenAITTS"]
