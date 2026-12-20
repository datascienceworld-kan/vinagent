"""Run the voice agent: open the mic, listen to the user, answer by voice.

    cd cookbook
    python -m voice_agent.main --text "Thủ đô của Việt Nam là thành phố nào?"
    python -m voice_agent.main --wav question.wav
    python -m voice_agent.main --mic 15          # real microphone for 15 seconds

``--text`` needs no microphone: F5-TTS reads the question aloud, and that audio
is played into the pipeline at real-time pace, like a real microphone.

In a notebook (an event loop is already running)::

    from voice_agent.main import VoiceApp
    app = await VoiceApp().start()
    turns = await app.ask_text("Vì sao bầu trời có màu xanh?")
    await app.close()
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run directly: python voice_agent/main.py
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Dict, List, Optional

from vinagent.live import HumanParticipant, LiveChatRoom, LiveEvent, LiveEventType
from vinagent.modalities.audio import PCM16_MONO_16K, AudioFormat, pcm_to_wav

from voice_agent.agent import build_agent, build_voice_agent
from voice_agent.audio_io import (
    Speaker,
    live_microphone,
    load_wav_16k,
    simulated_microphone,
    to_pcm16_16k,
)
from voice_agent.config import VoiceAgentConfig
from voice_agent.models import load_models

T = LiveEventType


@dataclass
class VoiceTurn:
    """One exchange: what the user said, the reply, and latencies.

    ``latency`` is in seconds from the transcript (the user finished speaking
    and STT finished); ``speech_to_transcript`` is only known when we know
    when the user stopped speaking (simulated microphone).
    """

    turn_id: str
    transcript: Optional[str] = None
    reply: Optional[str] = None
    audio: bytes = b""
    output_format: Optional[AudioFormat] = None
    cancelled: bool = False
    latency: Dict[str, float] = field(default_factory=dict)

    def wav(self) -> bytes:
        return pcm_to_wav(self.audio, self.output_format)

    def report(self) -> str:
        lines = [
            f"User said   : {self.transcript!r}",
            f"Agent reply : {self.reply!r}"
            + (" (interrupted)" if self.cancelled else ""),
        ]
        labels = {
            "speech_to_transcript": "speech end -> transcript",
            "first_text": "transcript -> first sentence",
            "first_audio": "transcript -> first audio",
            "text_done": "transcript -> LLM done",
        }
        for key, label in labels.items():
            if key in self.latency:
                lines.append(f"  {label:<32} {self.latency[key]:6.2f} s")
        if self.output_format and self.audio:
            seconds = self.output_format.duration_ms(len(self.audio)) / 1000
            lines.append(f"  {'reply audio duration':<32} {seconds:6.2f} s")
        return "\n".join(lines)


class VoiceApp:
    """Load the models once, then hold a multi-turn conversation in a LiveChatRoom."""

    def __init__(self, cfg: Optional[VoiceAgentConfig] = None, user_id: str = "user"):
        self.cfg = cfg or VoiceAgentConfig()
        self.user = HumanParticipant(user_id)
        self.room: Optional[LiveChatRoom] = None
        self.session = None
        self.voice = None
        self.tts = None

    # ------------------------------------------------------------------
    async def start(self, verbose: bool = True) -> "VoiceApp":
        llm, stt, self.tts = await asyncio.to_thread(load_models, self.cfg, verbose)
        agent = build_agent(llm, self.cfg)
        self.voice = build_voice_agent(agent, stt, self.tts, self.cfg)
        self.room = LiveChatRoom(name="Voice agent")
        self.room.register(self.voice)
        self.session = await self.room.create_session(user=self.user)
        return self

    async def close(self) -> None:
        if self.room is not None:
            await self.room.close()
            self.room = None

    @property
    def output_format(self) -> AudioFormat:
        return self.voice.pipeline.output_format

    # ------------------------------------------------------------------
    async def converse(
        self,
        microphone: AsyncIterator[bytes],
        play: bool = True,
        verbose: bool = True,
        speech_end: Optional[float] = None,
    ) -> List[VoiceTurn]:
        """Send a microphone stream into the room; return every exchange in it.

        Reply audio is played on the speaker as soon as each chunk arrives.
        """
        if self.session is None:
            raise RuntimeError("Call await app.start() first")
        speaker = Speaker(self.output_format, enabled=play).start()
        turns: Dict[str, VoiceTurn] = {}
        heard_at: Dict[str, float] = {}
        start = time.perf_counter()
        subscription = self.session.subscribe()

        def log(text: str) -> None:
            if verbose:
                print(f"[{time.perf_counter() - start:6.2f}s] {text}", flush=True)

        def since_transcript(turn: VoiceTurn, key: str, now: float) -> None:
            if turn.turn_id in heard_at and key not in turn.latency:
                turn.latency[key] = now - heard_at[turn.turn_id]

        async def record() -> None:
            async for event in subscription:
                now = time.perf_counter()
                if event.type == T.SPEECH_STARTED:
                    speaker.flush()  # barge-in: stop speaking
                    log("(speech detected)")
                    continue
                if event.turn_id is None:
                    if event.type == T.ERROR:
                        log(f"ERROR: {event.content}")
                    continue
                turn = turns.setdefault(
                    event.turn_id,
                    VoiceTurn(event.turn_id, output_format=self.output_format),
                )
                if event.type == T.TRANSCRIPT:
                    heard_at[turn.turn_id] = now
                    turn.transcript = event.content
                    if speech_end is not None:
                        turn.latency["speech_to_transcript"] = now - speech_end
                    log(f"User : {event.content}")
                elif event.type == T.TEXT_DELTA:
                    since_transcript(turn, "first_text", now)
                    log(f"Agent: {event.content}")
                elif event.type == T.TEXT_DONE:
                    since_transcript(turn, "text_done", now)
                    turn.reply = event.content
                elif event.type == T.AUDIO_DELTA:
                    if not turn.audio:
                        since_transcript(turn, "first_audio", now)
                        log("(audio playback started)")
                    turn.audio += event.content
                    speaker.play(event.content)
                elif event.type == T.TURN_CANCELLED:
                    turn.cancelled = True
                    log(f"(reply cancelled: {event.metadata.get('reason')})")
                elif event.type == T.ERROR:
                    log(f"ERROR: {event.content}")

        recorder = asyncio.create_task(record())
        try:
            await self.room.send(
                LiveEvent(
                    T.AUDIO_INPUT,
                    self.session.session_id,
                    self.user.participant_id,
                    content=microphone,
                )
            )
        finally:
            subscription.close()
            await recorder
            await asyncio.to_thread(speaker.stop)
        return [t for t in turns.values() if t.transcript is not None]

    # ------------------------------------------------------------------
    async def ask_pcm(self, pcm: bytes, **kwargs) -> List[VoiceTurn]:
        """Play 16 kHz PCM into the pipeline as if the user were speaking into the mic."""
        speech_end = time.perf_counter() + PCM16_MONO_16K.duration_ms(len(pcm)) / 1000
        return await self.converse(
            simulated_microphone(pcm), speech_end=speech_end, **kwargs
        )

    async def ask_wav(self, path, **kwargs) -> List[VoiceTurn]:
        """A question recorded in a WAV file."""
        return await self.ask_pcm(load_wav_16k(path), **kwargs)

    async def ask_text(self, text: str, **kwargs) -> List[VoiceTurn]:
        """No microphone needed: F5-TTS reads the question, then it is played into the pipeline."""
        return await self.ask_pcm(await self.synthesize_16k(text), **kwargs)

    async def listen(self, seconds: float, **kwargs) -> List[VoiceTurn]:
        """A real microphone for ``seconds`` seconds; several questions in a row are fine."""
        print(f"Listening for {seconds:.0f} seconds, speak now...")
        return await self.converse(live_microphone(seconds), **kwargs)

    async def synthesize_16k(self, text: str) -> bytes:
        pcm = b"".join([chunk async for chunk in self.tts.synthesize(text)])
        return to_pcm16_16k(pcm, self.tts.output_format)


# ----------------------------------------------------------------------
async def run(args: argparse.Namespace) -> None:
    cfg = VoiceAgentConfig(nfe_step=args.nfe_step, llm_device=args.llm_device)
    app = await VoiceApp(cfg).start()
    try:
        play = not args.no_play
        if args.mic:
            turns = await app.listen(args.mic, play=play)
        elif args.wav:
            turns = await app.ask_wav(args.wav, play=play)
        else:
            turns = await app.ask_text(args.text, play=play)
        for turn in turns:
            print("\n" + turn.report())
        if args.save and turns:
            Path(args.save).write_bytes(turns[-1].wav())
            print(f"\nSaved the reply to {args.save}")
    finally:
        await app.close()


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Local Vietnamese voice agent")
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--text",
        default="Thủ đô của Việt Nam là thành phố nào?",
        help="question read by F5-TTS and played into a simulated microphone",
    )
    source.add_argument("--wav", help="WAV file with the question")
    source.add_argument(
        "--mic", type=float, help="use the real microphone for N seconds"
    )
    parser.add_argument(
        "--no-play", action="store_true", help="do not play audio on the speaker"
    )
    parser.add_argument("--nfe-step", type=int, default=16)
    parser.add_argument(
        "--llm-device",
        default="auto",
        help='LLM device; "auto" = cuda if available, otherwise cpu',
    )
    parser.add_argument("--save", help="save the last reply as a WAV file")
    asyncio.run(run(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
