"""Build the Agent (the brain) and the VoiceAgent (ears and mouth) around it."""

from __future__ import annotations

from vinagent.adapters import VoiceAgent
from vinagent.agent.agent import Agent
from vinagent.modalities.audio import AudioPipeline

from voice_agent.config import VoiceAgentConfig


def build_agent(llm, cfg: VoiceAgentConfig) -> Agent:
    """A plain vinagent Agent: astream yields each sentence as soon as the LLM finishes it."""
    return Agent(
        name=cfg.agent_name,
        llm=llm,
        description=cfg.description,
        agent_folder=str(cfg.agent_folder),
    )


def build_voice_agent(
    agent: Agent, stt, tts, cfg: VoiceAgentConfig, participant_id: str = "voice"
) -> VoiceAgent:
    """Wrap the Agent in an AudioPipeline: VAD + end-of-turn detection + STT + TTS.

    The VoiceAgent listens to the microphone continuously; each finished user
    turn becomes a TRANSCRIPT sent to the Agent, and the reply is spoken
    sentence by sentence. If the user talks over it, the reply being spoken is
    cancelled (barge-in).
    """
    pipeline = AudioPipeline(
        stt=stt,
        tts=tts,
        end_silence_ms=cfg.end_silence_ms,
        max_utterance_ms=cfg.max_utterance_ms,
    )
    return VoiceAgent(agent, pipeline=pipeline, participant_id=participant_id)
