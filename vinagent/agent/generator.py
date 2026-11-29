"""
generator.py — AgentGenerator wizard for vinagent.

Guides a new user through a 6-step process to build a working Agent from
simple metadata (description, inputs, outputs), without requiring knowledge
of the vinagent API.

Steps
-----
1. clarify_requirements   — analyse metadata, flag ambiguities.
2. define_agent_template  — suggest name, description, instruction, skills.
3. define_tools           — suggest & validate tool code via LLM + subprocess.
                            Uses error-aware retries (fix_tool_code) and
                            eliminates tools that cannot be fixed.
4. generate_test_cases    — produce representative test queries.
5. test_agent             — run test cases against a real Agent instance.
6. generate_agent_template — instantiate Agent and save JSON config via save_config().
"""

from __future__ import annotations

import json
import logging
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from langchain_core.language_models.base import BaseLanguageModel

from vinagent.register.suggest_tool import suggest_tool, fix_tool_code

if TYPE_CHECKING:
    from vinagent.agent.agent import Agent

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_json_from_llm(response_text: str) -> Any:
    """
    Robustly parse a JSON value from LLM output.

    Strips markdown fences, then tries direct parse; falls back to locating
    the outermost ``{`` / ``[`` … ``}`` / ``]`` bracket pair.
    """
    text = response_text.strip()

    # Strip markdown fences
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    for start_ch, end_ch in [("{", "}"), ("[", "]")]:
        start = text.find(start_ch)
        end = text.rfind(end_ch)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue

    raise ValueError(
        f"Could not extract JSON from LLM response:\n{response_text[:500]}"
    )


# ---------------------------------------------------------------------------
# AgentGenerator
# ---------------------------------------------------------------------------


class AgentGenerator:
    """
    Wizard that turns simple task metadata into a ready-to-run vinagent Agent.

    Parameters
    ----------
    llm : BaseLanguageModel
        Any LangChain-compatible chat model (e.g. ``ChatOpenAI``).

    Example
    -------
    >>> from langchain_openai import ChatOpenAI
    >>> gen = AgentGenerator(llm=ChatOpenAI(model="gpt-4o-mini"))
    >>> result = gen.run(
    ...     description="Build an excel agent that summarises data.",
    ...     task_input="Path to the excel file; user request.",
    ...     task_output="A markdown report summarising the file.",
    ... )
    >>> print(result["agent_config_path"])
    """

    def __init__(self, llm: BaseLanguageModel) -> None:
        self.llm = llm

        # ── Step inputs ──
        self.task_description: str = ""
        self.task_input: str = ""
        self.task_output: str = ""

        # ── Step outputs ──
        self.clarification_summary: str = ""
        self.agent_template: Dict[str, Any] = {}
        self.suggested_tools: List[Dict[str, Any]] = (
            []
        )  # only successfully validated tools
        self.eliminated_tools: List[str] = []  # tool names that failed all retries
        self.test_cases: List[Dict[str, Any]] = []
        self.test_results: List[Dict[str, Any]] = []
        self.agent_config_path: str = ""  # path to the saved JSON config
        self.generated_agent: Optional["Agent"] = (
            None  # the live Agent object from step 6
        )

    # ------------------------------------------------------------------
    # Step 1 — Requirement clarification
    # ------------------------------------------------------------------

    def clarify_requirements(
        self,
        description: str,
        task_input: str,
        task_output: str,
    ) -> str:
        """
        Analyse the user's task metadata and flag any ambiguities.

        Parameters
        ----------
        description : str   What the agent should do.
        task_input : str    Inputs the agent receives.
        task_output : str   Outputs the agent produces.

        Returns
        -------
        str
            Markdown clarification / confirmation text.
        """
        self.task_description = description
        self.task_input = task_input
        self.task_output = task_output

        prompt = textwrap.dedent(
            f"""
            You are an expert AI agent architect reviewing a user's task specification.

            ## Task metadata
            - **Description**: {description}
            - **Input**: {task_input}
            - **Output**: {task_output}

            ## Your job
            1. Identify any ambiguities, missing details, or conflicting requirements.
            2. If everything is clear, confirm with a concise one-paragraph summary.
            3. Format your response as plain markdown (no JSON).
        """
        ).strip()

        logger.info("[AgentGenerator] Step 1 — clarifying requirements …")
        response = self.llm.invoke(prompt)
        self.clarification_summary = (
            response.content.strip()
            if hasattr(response, "content")
            else str(response).strip()
        )

        print("\n" + "=" * 60)
        print("Step 1 — Requirement Clarification")
        print("=" * 60)
        print(self.clarification_summary)

        return self.clarification_summary

    # ------------------------------------------------------------------
    # Step 2 — Define agent template
    # ------------------------------------------------------------------

    def define_agent_template(self) -> Dict[str, Any]:
        """
        Ask the LLM to suggest the core Agent metadata.

        Must be called after :meth:`clarify_requirements`.

        Returns
        -------
        dict
            Keys: ``name``, ``description``, ``instruction``, ``skills``.
        """
        if not self.task_description:
            raise RuntimeError(
                "Call clarify_requirements() before define_agent_template()."
            )

        prompt = textwrap.dedent(
            f"""
            You are an expert AI agent architect.

            Based on the following task specification, suggest metadata for a vinagent Agent.

            ## Task specification
            - Description: {self.task_description}
            - Input: {self.task_input}
            - Output: {self.task_output}

            ## Required output (strict JSON, no markdown fences, no extra text)
            {{
                "name": "<snake_case agent name, e.g. excel_summary_agent>",
                "description": "<One sentence describing the agent's purpose>",
                "instruction": "<Detailed step-by-step instruction the agent follows>",
                "skills": [
                    "<skill 1>",
                    "<skill 2>",
                    "<skill 3>"
                ]
            }}
        """
        ).strip()

        logger.info("[AgentGenerator] Step 2 — defining agent template …")
        response = self.llm.invoke(prompt)
        raw = (
            response.content.strip()
            if hasattr(response, "content")
            else str(response).strip()
        )

        self.agent_template = _parse_json_from_llm(raw)

        print("\n" + "=" * 60)
        print("Step 2 — Agent Template")
        print("=" * 60)
        print(json.dumps(self.agent_template, indent=2, ensure_ascii=False))

        return self.agent_template

    # ------------------------------------------------------------------
    # Step 3 — Define tools (with error-aware retry + elimination)
    # ------------------------------------------------------------------

    def define_tools(
        self,
        max_retries: int = 3,
        agent_folder: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Suggest tools for the agent and validate each one end-to-end.

        **Retry strategy**:
        - Attempt 1: call :func:`~vinagent.register.suggest_tool.suggest_tool` from scratch.
        - Attempts 2–N: call :func:`~vinagent.register.suggest_tool.fix_tool_code`, passing
          the previous broken code **and the full error/traceback** so the LLM can address
          the root cause directly.
        - If a tool still fails after ``max_retries`` attempts it is **eliminated** (not added
          to :attr:`suggested_tools`).

        Must be called after :meth:`define_agent_template`.

        Parameters
        ----------
        max_retries : int
            Maximum generation+test attempts per tool (default 3).
        agent_folder : str, optional
            Root folder of the agent.  When provided, an ``assets/`` subfolder
            is created and used as the working directory for tool tests, so that
            any fixture files (e.g. ``test.xlsx``) are written there.

        Returns
        -------
        list[dict]
            Only the **successfully validated** tools.  Failed tools are recorded in
            :attr:`eliminated_tools`.
        """
        if not self.agent_template:
            raise RuntimeError("Call define_agent_template() before define_tools().")

        # Create assets/ dir so test fixtures have a clean home.
        agent_name = self.agent_template.get("name", "my_agent")
        if agent_folder:
            agent_dir = Path(agent_folder) / agent_name
        else:
            agent_dir = Path(agent_name)

        assets_path = agent_dir / "assets"
        assets_path.mkdir(parents=True, exist_ok=True)
        assets_dir = str(assets_path)

        # ── 3a. Ask the LLM for tool specs ──
        tool_spec_prompt = textwrap.dedent(
            f"""
            You are an expert Python developer designing tools for an AI agent.

            ## Agent purpose
            {self.agent_template.get("description", self.task_description)}

            ## Task specification
            - Input: {self.task_input}
            - Output: {self.task_output}

            Suggest a minimal but complete list of Python tools the agent needs.
            For each tool provide:

            Return STRICT JSON list (no markdown):
            [
              {{
                "name": "function_name",
                "description": "What this function does",
                "input_desc": "param_name (type): description, ...",
                "output_desc": "return type: description"
              }}
            ]
        """
        ).strip()

        logger.info("[AgentGenerator] Step 3 — generating tool specifications …")
        response = self.llm.invoke(tool_spec_prompt)
        raw = (
            response.content.strip()
            if hasattr(response, "content")
            else str(response).strip()
        )
        tool_specs: List[Dict[str, Any]] = _parse_json_from_llm(raw)
        if isinstance(tool_specs, dict):
            tool_specs = [tool_specs]

        print("\n" + "=" * 60)
        print(f"Step 3 — Tool Definition ({len(tool_specs)} tool(s) suggested)")
        print("=" * 60)

        self.suggested_tools = []
        self.eliminated_tools = []

        for spec in tool_specs:
            tool_name = spec.get("name", "unknown_tool")
            print(f"\n  ▶ Generating & testing tool: {tool_name}")

            prev_code: str = ""
            prev_error: str = ""
            final_result: Dict[str, Any] = {
                "name": tool_name,
                "description": spec.get("description", ""),
                "input_desc": spec.get("input_desc", ""),
                "output_desc": spec.get("output_desc", ""),
                "success": False,
            }

            for attempt in range(1, max_retries + 1):
                logger.info(
                    f"[AgentGenerator] Tool '{tool_name}' — attempt {attempt}/{max_retries}"
                )
                print(f"Tool Specification: {spec}")
                if attempt == 1:
                    tool_result = suggest_tool(
                        llm=self.llm,
                        description=spec.get("description", ""),
                        input_desc=spec.get("input_desc", ""),
                        output_desc=spec.get("output_desc", ""),
                        assets_dir=assets_dir,
                    )
                else:
                    print(f"    🔧 Fixing with error feedback (attempt {attempt}) …")
                    print(f"       Error: {prev_error[:200]}")
                    tool_result = fix_tool_code(
                        llm=self.llm,
                        description=spec.get("description", ""),
                        input_desc=spec.get("input_desc", ""),
                        output_desc=spec.get("output_desc", ""),
                        previous_code=prev_code,
                        error_log=prev_error,
                        assets_dir=assets_dir,
                    )
                print(f"tool_result: {tool_result}")
                final_result.update(
                    {
                        "code": tool_result.get("code", ""),
                        "dependencies": tool_result.get("dependencies", []),
                        "test_code": tool_result.get("test_code", ""),
                        "success": tool_result.get("success", False),
                        "error": tool_result.get("error"),
                    }
                )

                if final_result["success"]:
                    print(
                        f"    ✅ Tool '{tool_name}' passed tests on attempt {attempt}."
                    )
                    break

                # Preserve error for next retry
                prev_code = tool_result.get("code", prev_code)
                prev_error = tool_result.get("error", "") or ""

            if final_result["success"]:
                self.suggested_tools.append(final_result)
            else:
                print(
                    f"    ❌ Tool '{tool_name}' failed all {max_retries} attempts — eliminated."
                )
                self.eliminated_tools.append(tool_name)

        print(
            f"\n  Summary: {len(self.suggested_tools)} tool(s) validated, "
            f"{len(self.eliminated_tools)} eliminated."
        )
        if self.eliminated_tools:
            print(f"  Eliminated: {self.eliminated_tools}")

        return self.suggested_tools

    # ------------------------------------------------------------------
    # Step 4 — Generate test cases
    # ------------------------------------------------------------------

    def generate_test_cases(self, n: int = 3) -> List[Dict[str, Any]]:
        """
        Ask the LLM to produce ``n`` representative test queries for the agent.

        Must be called after :meth:`define_agent_template`.

        Parameters
        ----------
        n : int   Number of test cases.

        Returns
        -------
        list[dict]
            Each entry: ``{"query": str, "expected_keywords": list[str]}``.
        """
        if not self.agent_template:
            raise RuntimeError(
                "Call define_agent_template() before generate_test_cases()."
            )

        prompt = textwrap.dedent(
            f"""
            You are an expert QA engineer designing test cases for an AI agent.

            ## Agent
            - Name: {self.agent_template.get("name", "")}
            - Description: {self.agent_template.get("description", "")}
            - Instruction: {self.agent_template.get("instruction", "")}

            ## Task specification
            - Input: {self.task_input}
            - Output: {self.task_output}

            Generate exactly {n} diverse, realistic test cases covering different aspects.

            Return STRICT JSON list (no markdown):
            [
              {{
                "query": "<full user query>",
                "expected_keywords": ["<word or phrase that must appear in a good response>"]
              }}
            ]
        """
        ).strip()

        logger.info(f"[AgentGenerator] Step 4 — generating {n} test cases …")
        response = self.llm.invoke(prompt)
        raw = (
            response.content.strip()
            if hasattr(response, "content")
            else str(response).strip()
        )

        self.test_cases = _parse_json_from_llm(raw)
        if isinstance(self.test_cases, dict):
            self.test_cases = [self.test_cases]

        print("\n" + "=" * 60)
        print(f"Step 4 — Test Cases ({len(self.test_cases)} generated)")
        print("=" * 60)
        for i, tc in enumerate(self.test_cases, 1):
            print(f"  [{i}] {tc.get('query', '')[:80]}")

        return self.test_cases

    # ------------------------------------------------------------------
    # Step 5 — Test agent
    # ------------------------------------------------------------------

    def test_agent(self, agent: "Agent") -> List[Dict[str, Any]]:
        """
        Run the generated test cases against a live Agent instance.

        Must be called after :meth:`generate_test_cases`.

        Parameters
        ----------
        agent : Agent   A fully initialised :class:`~vinagent.agent.agent.Agent`.

        Returns
        -------
        list[dict]
            Each entry: ``{"query", "passed", "response", "expected_keywords"}``.
        """
        if not self.test_cases:
            raise RuntimeError("Call generate_test_cases() before test_agent().")

        print("\n" + "=" * 60)
        print(f"Step 5 — Agent Testing ({len(self.test_cases)} test case(s))")
        print("=" * 60)

        self.test_results = []
        for i, tc in enumerate(self.test_cases, 1):
            query = tc.get("query", "")
            expected_keywords = tc.get("expected_keywords", [])

            logger.info(
                f"[AgentGenerator] Running test {i}/{len(self.test_cases)}: {query[:60]}"
            )

            try:
                response_msg = agent.invoke(query)
                response_text: str = (
                    response_msg.content
                    if hasattr(response_msg, "content")
                    else str(response_msg)
                )
            except Exception as exc:
                logger.error(f"[AgentGenerator] Test {i} raised: {exc}")
                response_text = f"ERROR: {exc}"

            passed = (
                any(kw.lower() in response_text.lower() for kw in expected_keywords)
                if expected_keywords
                else True
            )

            status = "✅ PASS" if passed else "❌ FAIL"
            print(f"  [{i}] {status} — {query[:60]}")
            if not passed:
                print(f"       Expected keywords: {expected_keywords}")
                print(f"       Response snippet:  {response_text[:120]}")

            self.test_results.append(
                {
                    "query": query,
                    "passed": passed,
                    "response": response_text,
                    "expected_keywords": expected_keywords,
                }
            )

        passed_count = sum(1 for r in self.test_results if r["passed"])
        print(f"\n  Result: {passed_count}/{len(self.test_results)} tests passed.")
        return self.test_results

    # ------------------------------------------------------------------
    # Step 6 — Generate agent template (full folder structure)
    # ------------------------------------------------------------------

    def generate_agent_template(
        self,
        agent_folder: Optional[str] = None,
    ) -> str:
        """
        Scaffold a complete agent folder and persist all configuration.

        **Folder layout**::

            <agent_folder>/
            ├── scripts/                  ← Python tool files (one per tool)
            ├── assets/                   ← test fixtures created during tool validation
            ├── metadata/
            │   ├── memory.json           ← empty conversation memory store
            │   ├── tools.json            ← registered tool definitions
            │   ├── guardrail.yaml        ← editable guardrail template
            │   └── metadata.json         ← full agent config (save_config output)
            ├── SKILL.md                  ← Anthropic AgentSkill description
            └── requirements.txt          ← versioned pip dependencies

        Must be called after :meth:`define_agent_template` and :meth:`define_tools`.

        Parameters
        ----------
        agent_folder : str, optional
            Root folder for the agent (e.g. ``"my_project/excel_agent"``).
            ``scripts/``, ``assets/``, and ``metadata/`` are created inside it.
            Defaults to ``<agent_name>/`` in the current directory.

        Returns
        -------
        str
            Absolute path to the saved ``metadata.json`` config file.
        """
        if not self.agent_template:
            raise RuntimeError(
                "Call define_agent_template() before generate_agent_template()."
            )

        from vinagent.agent.agent import Agent  # local import — avoids circular deps

        tmpl = self.agent_template
        name: str = tmpl.get("name", "my_agent")
        description: str = tmpl.get("description", "")
        instruction: str = tmpl.get("instruction", "")
        skills: List[str] = tmpl.get("skills", [])

        # ── Derive folder paths ───────────────────────────────────────────────
        if agent_folder:
            agent_dir = Path(agent_folder) / name
        else:
            agent_dir = Path(name)

        scripts_dir = agent_dir / "scripts"
        assets_dir = agent_dir / "assets"
        metadata_dir = agent_dir / "metadata"

        scripts_dir.mkdir(parents=True, exist_ok=True)
        assets_dir.mkdir(parents=True, exist_ok=True)
        metadata_dir.mkdir(parents=True, exist_ok=True)

        # ── 1. Collect deps & write tool .py files ───────────────────────────
        tool_paths: List[str] = []
        all_deps: List[str] = []

        for tool in self.suggested_tools:
            if not tool.get("code"):
                continue
            tool_file = scripts_dir / f"{tool['name']}.py"
            tool_file.write_text(tool["code"], encoding="utf-8")
            tool_paths.append(str(tool_file))
            all_deps.extend(tool.get("dependencies", []))
            logger.info(f"[AgentGenerator] Wrote tool file: {tool_file}")

        # Deduplicate deps (keep first occurrence, preserve version)
        seen_deps: set = set()
        unique_deps: List[str] = []
        for dep in all_deps:
            base = dep.split(">=")[0].split("==")[0].split("<=")[0].strip().lower()
            if base not in seen_deps:
                seen_deps.add(base)
                unique_deps.append(dep)

        # ── 2. requirements.txt ──────────────────────────────────────────────
        req_path = agent_dir / "requirements.txt"
        req_path.write_text(
            "\n".join(unique_deps) + "\n" if unique_deps else "", encoding="utf-8"
        )

        # ── 3. metadata/memory.json ──────────────────────────────────────────
        memory_path = metadata_dir / "memory.json"
        if not memory_path.exists():
            memory_path.write_text(json.dumps({}, indent=2), encoding="utf-8")

        # ── 4. metadata/guardrail.yaml ───────────────────────────────────────
        guardrail_path = metadata_dir / "guardrail.yaml"
        if not guardrail_path.exists():
            guardrail_yaml = textwrap.dedent(
                f"""\
                # Guardrail configuration for {name}
                # Uncomment and configure rules as needed.

                guardrails:
                  input:
                    # - name: PIIGuardrail
                    # - name: ToxicityGuardrail
                    # - name: PromptInjectionGuardrail
                    # - name: ScopeGuardrail
                    #   params:
                    #     agent_scope: {json.dumps(skills)}

                  output:
                    # - name: HallucinationGuardrail
            """
            )
            guardrail_path.write_text(guardrail_yaml, encoding="utf-8")

        # ── 5. Instantiate Agent with metadata paths ─────────────────────────
        tools_json_path = metadata_dir / "tools.json"
        logging.info(f"agent_folder: {agent_folder}")
        agent = Agent(
            llm=self.llm,
            name=name,
            description=description,
            instruction=instruction,
            skills=skills,
            tools=tool_paths,
            agent_folder=agent_folder,
            tools_path=tools_json_path,
            memory_path=memory_path,
            is_reset_tools=True,
        )
        self.generated_agent = agent

        # ── 6. metadata/metadata.json — save_config ──────────────────────────
        metadata_json_path = metadata_dir / "metadata.json"

        agent.save_config(metadata_json_path)
        self.agent_config_path = str(metadata_json_path.resolve())

        # ── 7. SKILL.md ──────────────────────────────────────────────────────
        skill_md_path = agent_dir / "SKILL.md"
        tools_summary = "\n".join(
            f"- **{t['name']}**: {t.get('description', '')}"
            for t in self.suggested_tools
        )
        eliminated_note = (
            "\n## Eliminated tools (failed validation)\n"
            + "\n".join(f"- {n}" for n in self.eliminated_tools)
            if self.eliminated_tools
            else ""
        )
        skills_list = "\n".join(f"- {s}" for s in skills)
        skill_md_content = f"""---
name: {name}
description: "{description}"
---

# {name.replace('_', ' ').title()}

## Description
{description}

## Instruction
{instruction}

## Skills
{skills_list}

## Tools
{tools_summary if tools_summary else '(no validated tools)'}
{eliminated_note}

## Usage
Load this agent with:
```python
from vinagent.agent.agent import Agent
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
agent = Agent.from_config(
    "{metadata_json_path}",
    llm=llm,
)
response = agent.invoke("Your query here")
print(response.content)
```

## Dependencies
```
{chr(10).join(unique_deps) if unique_deps else '(none)'}
```
"""
        skill_md_path.write_text(skill_md_content, encoding="utf-8")

        # ── 8. Print summary ─────────────────────────────────────────────────
        print("\n" + "=" * 60)
        print("Step 6 — Agent Folder Created")
        print("=" * 60)
        print(f"  Agent folder  : {agent_dir.resolve()}")
        print(f"  scripts/      : {len(tool_paths)} tool file(s)")
        print(f"  assets/       : test fixtures (created during tool validation)")
        print(f"  metadata/")
        print(f"    memory.json   : {memory_path}")
        print(f"    tools.json    : {tools_json_path}")
        print(f"    guardrail.yaml: {guardrail_path}")
        print(f"    metadata.json : {self.agent_config_path}")
        print(f"  SKILL.md      : {skill_md_path}")
        print(f"  requirements  : {req_path}")
        if unique_deps:
            print(f"\n  Install dependencies:")
            print(f"    pip install -r {req_path}")
        print(
            f"\n  To reload:\n"
            f"    from vinagent.agent.agent import Agent\n"
            f"    agent = Agent.from_config(\n"
            f"        {json.dumps(str(metadata_json_path))},\n"
            f"        llm=your_llm,\n"
            f"    )"
        )

        return self.agent_config_path

    # ------------------------------------------------------------------
    # Convenience: run all steps
    # ------------------------------------------------------------------

    def run(
        self,
        description: str,
        task_input: str,
        task_output: str,
        n_test_cases: int = 3,
        max_tool_retries: int = 3,
        agent_folder: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute Steps 1–4 and 6 in sequence.

        Step 5 (:meth:`test_agent`) is skipped because it requires a live Agent
        with real tools already installed.  Call it manually after running this.

        Parameters
        ----------
        description, task_input, task_output : str
            Task metadata.
        n_test_cases : int
            Number of test cases to generate (Step 4).
        max_tool_retries : int
            Max attempts per tool, using error-aware fixing (Step 3).
        agent_folder : str, optional
            Root folder for the generated agent (e.g. ``"my_project/excel_agent"``).
            ``scripts/``, ``assets/``, and ``metadata/`` are created inside it.
            Defaults to ``<agent_name>/`` in the current directory.

        Returns
        -------
        dict
            ``{"clarification", "agent_template", "suggested_tools",
               "eliminated_tools", "test_cases", "agent_config_path"}``.
        """
        self.clarify_requirements(description, task_input, task_output)
        self.define_agent_template()
        self.define_tools(max_retries=max_tool_retries, agent_folder=agent_folder)
        self.generate_test_cases(n=n_test_cases)
        self.generate_agent_template(agent_folder=agent_folder)

        return {
            "clarification": self.clarification_summary,
            "agent_template": self.agent_template,
            "suggested_tools": self.suggested_tools,
            "eliminated_tools": self.eliminated_tools,
            "test_cases": self.test_cases,
            "agent_config_path": self.agent_config_path,
        }
