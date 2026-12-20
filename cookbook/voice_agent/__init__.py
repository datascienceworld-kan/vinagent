"""Local Vietnamese voice agent: Qwen3.5 (LLM) + Eliana-ASR (STT) + F5-TTS (TTS).

Layout:
    config.py    model/artifact paths and default parameters
    download.py  download models from Hugging Face into models/
    models.py    load the LLM, STT and TTS from models/
    agent.py     build the Agent and the VoiceAgent (AudioPipeline)
    audio_io.py  microphone (simulated or real) and speaker
    main.py      wires everything: open the mic, get a spoken reply

Submodules are imported on demand (``from voice_agent.main import VoiceApp``),
so ``python -m voice_agent.download`` does not need to load vinagent/torch.
"""
