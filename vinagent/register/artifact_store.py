"""ArtifactStore — runtime registry for tool artifacts.

Responsibility
--------------
* Keep a short-lived, request-scoped in-memory map of ``tool_name → artifact``
  so that subsequent tool calls can receive the raw Python object without any
  type-coercion gymnastics.
* When the artifact is a *file-like* object (DataFrame, image, bytes, str,
  PPTX, …) **and** an ``artifacts_dir`` has been configured, persist the
  artifact to ``<artifacts_dir>/<tool_name>_<timestamp>.<ext>`` and replace
  the ``ToolMessage.artifact`` field with a structured dict:

      {
        "artifact": "<human-readable description>",
        "artifact_path": "<absolute path to saved file>"
      }

  The ``ToolMessage.content`` is also updated to include that description and
  path so the LLM can reference the path in the next tool call argument.
"""

from __future__ import annotations

import os
import logging
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Simple type predicates (no hard imports — safe at module level)
# ---------------------------------------------------------------------------


def _is_dataframe(obj: Any) -> bool:
    try:
        import pandas as pd

        return isinstance(obj, pd.DataFrame)
    except ImportError:
        return False


def _is_pil_image(obj: Any) -> bool:
    try:
        from PIL import Image

        return isinstance(obj, Image.Image)
    except ImportError:
        return False


def _is_pptx(obj: Any) -> bool:
    try:
        from pptx.presentation import Presentation

        return isinstance(obj, Presentation)
    except ImportError:
        return False


def _is_file_like(obj: Any) -> bool:
    """Return True when the artifact should be persisted to disk."""
    if obj is None:
        return False
    if isinstance(obj, (str, bytes)):
        return True
    if isinstance(obj, dict):
        return False  # plain dicts are not persisted
    if _is_dataframe(obj):
        return True
    if _is_pil_image(obj):
        return True
    if _is_pptx(obj):
        return True
    return False


# ---------------------------------------------------------------------------
# Type-matching helpers (for argument resolution)
# ---------------------------------------------------------------------------

_SIMPLE_TYPES = frozenset(
    {
        "str",
        "string",
        "int",
        "integer",
        "float",
        "double",
        "bool",
        "boolean",
        "none",
        "null",
        "any",
    }
)


def _annotation_is_complex(annotation: str) -> bool:
    if not annotation:
        return False
    low = annotation.lower().strip()
    return low not in _SIMPLE_TYPES


def _class_in_annotation(obj: Any, annotation: str) -> bool:
    class_name = type(obj).__name__.lower()
    return class_name in annotation.lower()


# ---------------------------------------------------------------------------
# Disk persistence helpers
# ---------------------------------------------------------------------------


def _timestamp_suffix() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]


def _save_dataframe(df: Any, path: Path) -> str:
    """Save a DataFrame to path (csv preferred, parquet as fallback)."""
    try:
        df.to_csv(path, index=False)
        return str(path)
    except Exception:
        parquet_path = path.with_suffix(".parquet")
        df.to_parquet(parquet_path, index=False)
        return str(parquet_path)


def _save_image(img: Any, path: Path) -> str:
    img.save(str(path))
    return str(path)


def _save_pptx(prs: Any, path: Path) -> str:
    prs.save(str(path))
    return str(path)


def _describe_dataframe(df: Any) -> str:
    try:
        cols = list(df.columns)
        preview_cols = cols[:6]
        more = f" ... +{len(cols) - 6} more" if len(cols) > 6 else ""
        return f"DataFrame with shape {df.shape}, " f"columns: {preview_cols}{more}"
    except Exception:
        return "pd.DataFrame"


def _describe_image(img: Any) -> str:
    try:
        return f"Image size={img.size} mode={img.mode}"
    except Exception:
        return "PIL Image"


def _describe_str(s: str) -> str:
    snippet = s[:120].replace("\n", " ")
    ellipsis = "..." if len(s) > 120 else ""
    return f'Text ({len(s)} chars): "{snippet}{ellipsis}"'


def _describe_bytes(b: bytes) -> str:
    return f"Binary data ({len(b)} bytes)"


def _describe_any(obj: Any) -> str:
    try:
        rep = repr(obj)
        return rep[:120] + ("..." if len(rep) > 120 else "")
    except Exception:
        return type(obj).__name__


def _persist_artifact(
    tool_name: str,
    artifact: Any,
    artifacts_dir: Path,
) -> Dict[str, str]:
    """Save *artifact* to *artifacts_dir* and return the structured dict."""

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    ts = _timestamp_suffix()

    if _is_dataframe(artifact):
        filename = f"{tool_name}_{ts}.csv"
        saved_path = _save_dataframe(artifact, artifacts_dir / filename)
        description = _describe_dataframe(artifact)
    elif _is_pil_image(artifact):
        filename = f"{tool_name}_{ts}.png"
        saved_path = _save_image(artifact, artifacts_dir / filename)
        description = _describe_image(artifact)
    elif _is_pptx(artifact):
        filename = f"{tool_name}_{ts}.pptx"
        saved_path = _save_pptx(artifact, artifacts_dir / filename)
        description = f"PowerPoint presentation saved to {filename}"
    elif isinstance(artifact, bytes):
        # try to detect extension from magic bytes
        ext = ".bin"
        if artifact[:8] == b"\x89PNG\r\n\x1a\n":
            ext = ".png"
        elif artifact[:3] == b"\xff\xd8\xff":
            ext = ".jpg"
        elif artifact[:4] == b"%PDF":
            ext = ".pdf"
        filename = f"{tool_name}_{ts}{ext}"
        full_path = artifacts_dir / filename
        full_path.write_bytes(artifact)
        saved_path = str(full_path)
        description = _describe_bytes(artifact)
    elif isinstance(artifact, str):
        filename = f"{tool_name}_{ts}.txt"
        full_path = artifacts_dir / filename
        full_path.write_text(artifact, encoding="utf-8")
        saved_path = str(full_path)
        description = _describe_str(artifact)
    else:
        # Generic fallback: pickle
        filename = f"{tool_name}_{ts}.pkl"
        import pickle

        full_path = artifacts_dir / filename
        with open(full_path, "wb") as fh:
            pickle.dump(artifact, fh)
        saved_path = str(full_path)
        description = _describe_any(artifact)

    logger.info(f"[ArtifactStore] Saved '{tool_name}' artifact → {saved_path}")
    return {
        "artifact": description,
        "artifact_path": saved_path,
    }


# ---------------------------------------------------------------------------
# ArtifactStore
# ---------------------------------------------------------------------------


class ArtifactStore:
    """Session-scoped registry for tool artifacts.

    Parameters
    ----------
    artifacts_dir:
        When provided (recommended), file-like artifacts are persisted to this
        directory and the ``ToolMessage.artifact`` is replaced with a
        ``{"artifact": ..., "artifact_path": ...}`` dict so the LLM can
        reference the saved file in subsequent tool calls.

    Lifecycle
    ---------
    A fresh instance is created at the **start of each ``agent.invoke()``**
    call and discarded when the call returns.  It is therefore
    **request-scoped** — no artifact leaks across conversation turns.
    """

    _REF_PREFIX = "__artifact__:"

    def __init__(self, artifacts_dir: Optional[str] = None) -> None:
        if not artifacts_dir:
            artifacts_dir = str(Path.cwd() / "artifacts")
        self._artifacts_dir = Path(artifacts_dir)
        # Ordered list so we can iterate in insertion order
        self._entries: List[Tuple[str, str, Any]] = []
        # Fast lookup: tool_name → raw Python object (for argument resolution)
        self._by_name: Dict[str, Any] = {}
        # Fast lookup: tool_call_id → raw Python object
        self._by_id: Dict[str, Any] = {}
        # Structured dicts for file-like artifacts (what the LLM sees)
        self._artifact_dicts: Dict[str, Dict[str, str]] = {}

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def put(
        self,
        tool_name: str,
        tool_call_id: str,
        artifact: Any,
        tool_message: Any = None,  # langchain_core ToolMessage
    ) -> Any:
        """Store an artifact and optionally persist it to disk.

        When ``artifacts_dir`` is set and the artifact is file-like:
        1. The file is saved to ``<artifacts_dir>/<tool_name>_<ts>.<ext>``.
        2. ``tool_message.artifact`` is replaced with
           ``{"artifact": description, "artifact_path": path}``.
        3. ``tool_message.content`` gains an appended section that tells the
           LLM where the file is and how to reference it.
        """
        # Always store the raw object for fast in-process argument resolution
        self._entries.append((tool_name, tool_call_id, artifact))
        self._by_name[tool_name] = artifact
        self._by_id[tool_call_id] = artifact

        artifact_dict = None
        # Persist to disk when configured (for all artifacts, to provide a valid path)
        if self._artifacts_dir is not None and artifact is not None:
            try:
                artifact_dict = _persist_artifact(
                    tool_name, artifact, self._artifacts_dir
                )
                self._artifact_dicts[tool_name] = artifact_dict
            except Exception as exc:
                logger.warning(
                    f"[ArtifactStore] Could not persist '{tool_name}' artifact: {exc}"
                )

        if artifact_dict is None:
            logger.debug(
                f"[ArtifactStore] Stored in-memory artifact from '{tool_name}' "
                f"(type={type(artifact).__name__})"
            )
            artifact_dict = {
                "artifact": _describe_any(artifact),
                "artifact_path": "in-memory",
            }

        if tool_message is not None:
            new_content = _build_tool_content(
                original_content=str(getattr(tool_message, "content", "")),
                artifact_dict=artifact_dict,
            )

            # Since some Pydantic versions/LangChain objects suppress direct mutation,
            # we recreate the object via `model_copy` or `copy` to ensure state updates.
            try:
                if hasattr(tool_message, "model_copy"):
                    tool_message = tool_message.model_copy(
                        update={"artifact": artifact_dict, "content": new_content}
                    )
                elif hasattr(tool_message, "copy"):
                    tool_message = tool_message.copy(
                        update={"artifact": artifact_dict, "content": new_content}
                    )
                else:
                    tool_message.artifact = artifact_dict
                    tool_message.content = new_content
            except Exception as update_exc:
                logger.warning(
                    f"[ArtifactStore] Could not recreate tool message: {update_exc}"
                )
                tool_message.artifact = artifact_dict
                tool_message.content = new_content

        return tool_message

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get(self, key: str) -> Optional[Any]:
        """Return the raw artifact by tool_name or tool_call_id."""
        if key in self._by_name:
            return self._by_name[key]
        return self._by_id.get(key)

    def __len__(self) -> int:
        return len(self._entries)

    def __bool__(self) -> bool:
        return bool(self._entries)

    # ------------------------------------------------------------------
    # Argument resolution
    # ------------------------------------------------------------------

    def resolve_arguments(
        self,
        arguments: Dict[str, Any],
        tool_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Substitute string placeholders with live Python objects where possible.

        Resolution order for each argument:
        1. Explicit ``"__artifact__:<key>"`` reference.
        2. Value matches a stored tool_name and annotation is complex.
        3. Annotation is complex and exactly one artifact's class name appears
           in the annotation string → auto-bind.
        4. Otherwise pass through unchanged.
        """
        if not self._entries:
            return arguments

        arg_types: Dict[str, str] = tool_schema.get("arguments", {})
        return {
            k: self._resolve_single(k, v, str(arg_types.get(k, "str")))
            for k, v in arguments.items()
        }

    def _resolve_single(self, arg_name: str, arg_value: Any, annotation: str) -> Any:
        # --- Strategy 1: explicit reference ---
        if isinstance(arg_value, str) and arg_value.startswith(self._REF_PREFIX):
            key = arg_value[len(self._REF_PREFIX) :]
            artifact = self.get(key)
            if artifact is not None:
                logger.info(
                    f"[ArtifactStore] '{arg_name}': explicit ref '{key}' "
                    f"→ {type(artifact).__name__}"
                )
                return artifact
            logger.warning(
                f"[ArtifactStore] '{arg_name}': explicit ref '{key}' not found; "
                "falling through."
            )
            return arg_value

        # Only continue for complex type annotations
        if not _annotation_is_complex(annotation):
            return arg_value

        # --- Strategy 2: value matches a stored tool name ---
        if isinstance(arg_value, str) and arg_value in self._by_name:
            artifact = self._by_name[arg_value]
            logger.info(
                f"[ArtifactStore] '{arg_name}': name-match '{arg_value}' "
                f"→ {type(artifact).__name__}"
            )
            return artifact

        # --- Strategy 3: type-based auto-bind ---
        matches = [
            art
            for (_, _, art) in self._entries
            if art is not None and _class_in_annotation(art, annotation)
        ]
        if len(matches) == 1:
            logger.info(
                f"[ArtifactStore] '{arg_name}': auto-bind "
                f"({type(matches[0]).__name__} matches annotation '{annotation}')"
            )
            return matches[0]
        if len(matches) > 1:
            logger.info(
                f"[ArtifactStore] '{arg_name}': multiple type matches "
                f"({len(matches)}); using most recent."
            )
            return matches[-1]

        # --- Strategy 4: pass-through ---
        return arg_value

    # ------------------------------------------------------------------
    # Prompt helper
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a table summarising stored artifacts for prompt injection."""
        if not self._entries:
            return ""

        rows = []
        for tool_name, _, artifact in self._entries:
            if artifact is None:
                rows.append((tool_name, "None", "—", "—"))
                continue
            type_name = type(artifact).__name__
            artifact_dict = self._artifact_dicts.get(tool_name, {})
            if artifact_dict:
                description = artifact_dict.get("artifact", _describe_any(artifact))
                path = artifact_dict.get("artifact_path", "in-memory")
            else:
                description = _describe_any(artifact)
                path = "in-memory"
            rows.append((tool_name, type_name, description[:60], path))

        col_w = [
            max(len("Key"), max(len(r[0]) for r in rows)),
            max(len("Type"), max(len(r[1]) for r in rows)),
            max(len("Description"), max(len(r[2]) for r in rows)),
            max(len("Path"), max(len(r[3]) for r in rows)),
        ]

        def fmt_row(cells):
            return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, col_w)) + " |"

        sep = "|-" + "-|-".join("-" * w for w in col_w) + "-|"
        lines = [
            fmt_row(["Key", "Type", "Description", "Path"]),
            sep,
        ] + [fmt_row(r) for r in rows]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Helper: build enriched ToolMessage content
# ---------------------------------------------------------------------------


def _build_tool_content(original_content: str, artifact_dict: Dict[str, str]) -> str:
    """Append artifact description and path hint to the tool message content."""
    description = artifact_dict.get("artifact", "")
    artifact_path = artifact_dict.get("artifact_path", "")

    hint = (
        "\n\n**Artifact produced:**\n"
        f"- Description: {description}\n"
        f"- Artifact path: `{artifact_path}`\n\n"
        "To use this artifact in the next tool call, reference it with:\n"
        f'  `"__artifact__:<tool_name>"` or pass the path `"{artifact_path}"` directly.'
    )
    return original_content.rstrip() + hint
