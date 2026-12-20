"""Download models from Hugging Face into voice_agent/models/.

    python -m voice_agent.download            # download everything
    python -m voice_agent.download llm stt    # download only some models

Models are stored as plain files in models/<name>/ (not in the
~/.cache/huggingface cache), so the whole voice_agent/ folder can be copied to
another machine and run offline. Re-running only fetches what is missing.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from voice_agent.config import MODELS, ModelSpec


def is_downloaded(spec: ModelSpec) -> bool:
    if not spec.local_dir.is_dir():
        return False
    if spec.allow_patterns:
        return all((spec.local_dir / name).exists() for name in spec.allow_patterns)
    return (spec.local_dir / "config.json").exists()


def missing_models() -> List[str]:
    return [name for name, spec in MODELS.items() if not is_downloaded(spec)]


def download_model(name: str) -> Path:
    from huggingface_hub import snapshot_download

    spec = MODELS[name]
    spec.local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=spec.repo_id,
        local_dir=spec.local_dir,
        allow_patterns=list(spec.allow_patterns) if spec.allow_patterns else None,
    )
    return spec.local_dir


def download_all(names: Optional[Iterable[str]] = None) -> Dict[str, Path]:
    paths = {}
    for name in names or MODELS:
        spec = MODELS[name]
        print(f"[{name}] {spec.repo_id} ({spec.size}) -> {spec.local_dir}")
        paths[name] = download_model(name)
    return paths


if __name__ == "__main__":
    download_all(sys.argv[1:] or None)
