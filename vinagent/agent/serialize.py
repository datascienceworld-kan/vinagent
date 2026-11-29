"""
serialize.py — Serializer mixin for vinagent Agent.

Provides `save_config` / `load_config` / `from_config` so that any Agent
subclass can persist and restore its full initialisation configuration to/from
a JSON file **without** storing credentials (the LLM object is always injected
at load-time by the caller).

JSON schema overview
--------------------
{
  "name": "my_agent",
  "tools": ["path/to/tool_module.py"],
  "tools_path": "templates/tools.json",
  "is_reset_tools": false,
  "memory_path": null,
  "agent_folder": null,
  "is_reset_memory": false,
  "num_buffered_messages": 10,
  "description": "...",
  "instruction": "...",
  "skills": ["..."],
  "flow": [],
  "state_schema": null,          // fully-qualified class name or null
  "config_schema": null,         // fully-qualified class name or null
  "thread_id": "123",
  "mcp_client": null,            // {"connections": {...}} or null
  "mcp_server_name": null,
  "is_pii": false,
  "authen_card": null,           // {"token": "...", "api_url": "..."} or null
  "input_guardrail": null,       // {"guardrails": [{"class": "...", "module": "...", "params": {...}}]} or null
  "output_guardrail": null,      // same structure as input_guardrail
  "guardrail_manager": null,     // {"yaml_path": "..."} or null
  "seconds_limit": 30
}
"""

from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers for serialising complex types
# ---------------------------------------------------------------------------


def _fqname(cls: type) -> str:
    """Return 'module.qualname' for a class."""
    return f"{cls.__module__}.{cls.__qualname__}"


def _import_class(fqname: str) -> type:
    """Import a class from its fully-qualified name 'module.ClassName'."""
    module_name, _, class_name = fqname.rpartition(".")
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name)
    return cls


def _serialize_guardrail_list(guardrails: list) -> list[dict]:
    """
    Convert a list of GuardRailBase / OutputGuardRailBase instances to
    JSON-serialisable dicts.
    """
    result = []
    for g in guardrails:
        entry: dict[str, Any] = {
            "class": type(g).__name__,
            "module": type(g).__module__,
            "params": {},
        }
        # Capture pydantic fields (if any have non-default values)
        try:
            data = g.model_dump(exclude={"name"})
            entry["params"] = {k: v for k, v in data.items() if v is not None}
        except Exception:
            pass
        result.append(entry)
    return result


def _deserialize_guardrail_list(items: list[dict]) -> list:
    """Reconstruct guardrail instances from their JSON descriptors."""
    guardrails = []
    for item in items:
        fqname = f"{item['module']}.{item['class']}"
        cls = _import_class(fqname)
        params = item.get("params", {})
        guardrails.append(cls(**params))
    return guardrails


# ---------------------------------------------------------------------------
# Serializer mixin
# ---------------------------------------------------------------------------


class Serializer:
    """
    Mixin that adds ``save_config`` / ``load_config`` / ``from_config`` to any
    Agent subclass.

    The class that inherits this mixin must set the standard Agent attributes
    (``self.name``, ``self.llm``, etc.) in its ``__init__`` before calling
    ``save_config``.
    """

    # ------------------------------------------------------------------
    # save_config
    # ------------------------------------------------------------------

    def save_config(self, path: str | Path) -> None:
        """
        Serialise the agent's configuration to a JSON file.

        The ``llm`` object is **not** saved (credentials must not be written to
        disk).  When you restore the config with :meth:`from_config` /
        :meth:`load_config`, pass the ``llm`` separately.

        Args:
            path: Destination file path.  Parent directories are created
                  automatically.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        cfg: dict[str, Any] = {}

        # --- Scalar / primitive fields ---
        for field in (
            "name",
            "is_reset_tools",
            "is_reset_memory",
            "num_buffered_messages",
            "description",
            "instruction",
            "skills",
            "flow",
            "mcp_server_name",
            "is_pii",
            "seconds_limit",
        ):
            cfg[field] = getattr(self, field, None)

        # thread_id: Agent stores it as self._thread_id (private attr behind property)
        cfg["thread_id"] = getattr(self, "_thread_id", None) or getattr(
            self, "thread_id", None
        )

        # --- tools ---
        raw_tools = getattr(self, "tools", []) or []
        cfg["tools"] = [str(t) if not isinstance(t, str) else t for t in raw_tools]

        # --- tools_path ---
        tools_path = getattr(self, "tools_path", None)
        cfg["tools_path"] = str(tools_path) if tools_path is not None else None

        # --- memory_path ---
        memory_path = getattr(self, "memory_path", None)
        cfg["memory_path"] = str(memory_path) if memory_path is not None else None

        # --- agent_folder ---
        agent_folder = getattr(self, "agent_folder", None)
        cfg["agent_folder"] = str(agent_folder) if agent_folder is not None else None

        # --- state_schema / config_schema ---
        for attr in ("state_schema", "config_schema"):
            val = getattr(self, attr, None)
            cfg[attr] = (
                _fqname(val) if (val is not None and isinstance(val, type)) else None
            )

        # --- mcp_client ---
        mcp_client = getattr(self, "mcp_client", None)
        if mcp_client is not None:
            cfg["mcp_client"] = {"connections": mcp_client.connections}
        else:
            cfg["mcp_client"] = None

        # --- authen_card ---
        authen_card = getattr(self, "authen_card", None)
        if authen_card is not None:
            cfg["authen_card"] = {
                "token": authen_card.token,
                "api_url": authen_card.api_url,
            }
        else:
            cfg["authen_card"] = None

        # --- input_guardrail ---
        # input_guardrail is a dynamically-created Pydantic class (via create_model),
        # so type() returns ModelMetaclass — not the real base. Always use the known
        # fixed base class GuardrailDecision so load_config can reconstruct it.
        input_guardrail = getattr(self, "input_guardrail", None)
        if input_guardrail is not None:
            enabled = getattr(input_guardrail, "_enabled_guardrails", []) or []
            cfg["input_guardrail"] = {
                "class": "GuardrailDecision",
                "module": "vinagent.guardrail.core",
                "guardrails": _serialize_guardrail_list(enabled),
            }
        else:
            cfg["input_guardrail"] = None

        # --- output_guardrail ---
        # Same as input_guardrail: always use fixed base OutputGuardrailDecision.
        output_guardrail = getattr(self, "output_guardrail", None)
        if output_guardrail is not None:
            enabled = getattr(output_guardrail, "_enabled_guardrails", []) or []
            cfg["output_guardrail"] = {
                "class": "OutputGuardrailDecision",
                "module": "vinagent.guardrail.core",
                "guardrails": _serialize_guardrail_list(enabled),
            }
        else:
            cfg["output_guardrail"] = None

        # --- guardrail_manager ---
        guardrail_manager = getattr(self, "guardrail_manager", None)
        if guardrail_manager is not None:
            cfg["guardrail_manager"] = {"yaml_path": guardrail_manager.yaml_path}
        else:
            cfg["guardrail_manager"] = None

        with open(path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)

        logger.info(f"[{getattr(self, 'name', 'Agent')}] Config saved to {path}")

    # ------------------------------------------------------------------
    # load_config  (classmethod — returns raw kwargs dict)
    # ------------------------------------------------------------------

    @classmethod
    def load_config(cls, path: str | Path) -> dict[str, Any]:
        """
        Read a JSON config file produced by :meth:`save_config` and return a
        ``dict`` of keyword arguments ready to unpack directly into
        ``Agent(**kwargs, llm=llm)``.

        The caller is responsible for supplying the ``llm`` argument; it is
        intentionally absent from the returned dict.

        Args:
            path: Path to the agent config JSON file.

        Returns:
            dict of init kwargs (without ``llm``).
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Agent config not found at: {path}")

        with open(path, "r", encoding="utf-8") as f:
            cfg: dict[str, Any] = json.load(f)

        kwargs: dict[str, Any] = {}

        # --- Scalar / primitive fields ---
        for field in (
            "name",
            "is_reset_tools",
            "is_reset_memory",
            "num_buffered_messages",
            "description",
            "instruction",
            "skills",
            "flow",
            "thread_id",
            "mcp_server_name",
            "is_pii",
            "seconds_limit",
        ):
            if field in cfg:
                kwargs[field] = cfg[field]

        # --- tools ---
        kwargs["tools"] = cfg.get("tools", []) or []

        # --- tools_path ---
        raw = cfg.get("tools_path")
        kwargs["tools_path"] = Path(raw) if raw else Path("templates/tools.json")

        # --- memory_path ---
        raw = cfg.get("memory_path")
        kwargs["memory_path"] = Path(raw) if raw else None

        # --- agent_folder ---
        raw = cfg.get("agent_folder")
        kwargs["agent_folder"] = Path(raw) if raw else None

        # --- state_schema / config_schema ---
        for attr in ("state_schema", "config_schema"):
            raw = cfg.get(attr)
            kwargs[attr] = _import_class(raw) if raw else None

        # --- mcp_client ---
        mcp_cfg = cfg.get("mcp_client")
        if mcp_cfg is not None:
            from vinagent.mcp.client import DistributedMCPClient

            kwargs["mcp_client"] = DistributedMCPClient(
                connections=mcp_cfg.get("connections", {})
            )
        else:
            kwargs["mcp_client"] = None

        # --- authen_card ---
        ac_cfg = cfg.get("authen_card")
        if ac_cfg is not None:
            from vinagent.oauth2.client import AuthenCard

            kwargs["authen_card"] = AuthenCard(
                token=ac_cfg["token"],
                api_url=ac_cfg["api_url"],
            )
        else:
            kwargs["authen_card"] = None

        # --- input_guardrail ---
        ig_cfg = cfg.get("input_guardrail")
        if ig_cfg is not None:
            guardrails = _deserialize_guardrail_list(ig_cfg.get("guardrails", []))
            base_fqname = f"{ig_cfg['module']}.{ig_cfg['class']}"
            BaseCls = _import_class(base_fqname)
            kwargs["input_guardrail"] = BaseCls.add_guardrails(guardrails)
        else:
            kwargs["input_guardrail"] = None

        # --- output_guardrail ---
        og_cfg = cfg.get("output_guardrail")
        if og_cfg is not None:
            guardrails = _deserialize_guardrail_list(og_cfg.get("guardrails", []))
            base_fqname = f"{og_cfg['module']}.{og_cfg['class']}"
            BaseCls = _import_class(base_fqname)
            kwargs["output_guardrail"] = BaseCls.add_guardrails(guardrails)
        else:
            kwargs["output_guardrail"] = None

        # --- guardrail_manager ---
        gm_cfg = cfg.get("guardrail_manager")
        if gm_cfg is not None:
            from vinagent.guardrail import GuardrailManager

            kwargs["guardrail_manager"] = GuardrailManager(
                yaml_path=gm_cfg["yaml_path"]
            )
        else:
            kwargs["guardrail_manager"] = None

        logger.info(f"[Serializer] Config loaded from {path}")
        return kwargs

    # ------------------------------------------------------------------
    # from_config  (classmethod — convenience: load + instantiate)
    # ------------------------------------------------------------------

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        llm,
        **override_kwargs,
    ) -> "Serializer":
        """
        Load config from ``path`` and immediately instantiate the class.

        ``llm`` is **always required** (never persisted to disk).
        Any extra keyword arguments in ``override_kwargs`` take precedence over
        the values stored in the config file.

        Args:
            path: Path to the agent config JSON file.
            llm:  Language-model instance (e.g. ``ChatOpenAI(...)``).
            **override_kwargs: Optional overrides applied after loading.

        Returns:
            A fully-initialised agent instance.

        Example::

            agent = Agent.from_config(
                "templates/my_agent.json",
                llm=ChatOpenAI(model="gpt-4o-mini"),
                thread_id="456",   # override stored value
            )
        """
        kwargs = cls.load_config(path)
        kwargs.update(override_kwargs)
        return cls(llm=llm, **kwargs)
